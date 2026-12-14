#!/usr/bin/env python3
"""Attach the verified G1 prosody sidecar to byte-preserved train/dev rows.

The exact historical join and boundary-state classification live in
``build_g1_sidecar.py``. This step never guesses from a neighbouring
``train_ipa_stress.jsonl`` and never regenerates IPA: it only joins the already
verified sidecar by pool order and emits matched A0/A1 manifests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Keep the documented ``python3 path/to/build_manifest.py`` invocation
# self-contained when called from a worker directory rather than the checkout
# root.  This changes import resolution only; it does not touch the parent pool.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from upbn import phonetics_v2 as v2
from upbn import schema_v3 as v3

SCHEMA = "upb-prosody-manifest-receipt/3"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: row is not an object")
        rows.append(value)
    return rows


def _has_phonetic_token(word: str) -> bool:
    cfg = v2.SegmenterConfig(stress="attach", feature_version=2, keep_punctuation=True)
    for segment in v2.segment_word(word, cfg):
        parsed = v3.parse(segment)
        if parsed.bases or parsed.unknown:
            return True
        if not (parsed.punct or parsed.flags or parsed.tones or parsed.tone_marks):
            return True
    return False


def _validate_metadata(row: dict[str, Any], meta: dict[str, Any], index: int) -> None:
    if meta.get("schema") != "upb-g1-recovered-sidecar/1":
        raise ValueError(f"row {index}: unexpected sidecar schema")
    if meta.get("pool_row_index") != index:
        raise ValueError(f"row {index}: sidecar pool_row_index mismatch")
    for field in ("filename", "language"):
        if row.get(field) != meta.get(field):
            raise ValueError(f"row {index}: sidecar {field} mismatch")
    target_words = str(row.get("ipa", "")).split()
    if not target_words:
        raise ValueError(f"row {index}: empty IPA")
    normalized_words = v2.normalize_ipa(str(row.get("ipa", "")), v2.SegmenterConfig(stress="attach", feature_version=2,
                                                                                         keep_punctuation=True)).split()
    if len(normalized_words) != len(target_words):
        raise ValueError(f"row {index}: normalized IPA word count differs")
    events = meta.get("boundary_events")
    known = meta.get("boundary_known")
    if not isinstance(events, list) or not isinstance(known, list):
        raise ValueError(f"row {index}: sidecar lacks boundary events/known state")
    if len(events) != len(target_words) or len(known) != len(target_words):
        raise ValueError(f"row {index}: sidecar word count mismatch")
    if any(not isinstance(value, bool) for value in known):
        raise ValueError(f"row {index}: boundary_known must be boolean")
    allowed = {None, "minor", "major", "question", "exclamation"}
    if any(event not in allowed for event in events):
        raise ValueError(f"row {index}: invalid boundary event")
    if meta.get("boundary_state") not in ("annotated", "unannotated"):
        raise ValueError(f"row {index}: invalid boundary_state")
    if meta["boundary_state"] == "unannotated":
        if any(known) or any(event is not None for event in events):
            raise ValueError(f"row {index}: unannotated sidecar carries known boundary data")
        if not meta.get("unannotated_reason"):
            raise ValueError(f"row {index}: unannotated sidecar lacks reason")
    else:
        if not any(known):
            raise ValueError(f"row {index}: annotated sidecar has no known boundary positions")
        if any(event is not None and not value for event, value in zip(events, known)):
            raise ValueError(f"row {index}: boundary event is not marked known")
        for event, is_known, word in zip(events, known, normalized_words):
            if is_known and not _has_phonetic_token(word):
                raise ValueError(f"row {index}: known boundary has no phonetic word-final token")


def verify_sidecar_receipt(pool_path: Path, sidecar_path: Path, receipt_path: Path) -> dict[str, Any]:
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid sidecar receipt {receipt_path}: {exc}") from exc
    if not isinstance(receipt, dict) or receipt.get("schema") != "upb-g1-recovered-sidecar/1/receipt":
        raise ValueError(f"invalid sidecar receipt schema: {receipt_path}")
    pool_info, sidecar_info = receipt.get("pool"), receipt.get("sidecar")
    if not isinstance(pool_info, dict) or pool_info.get("sha256") != sha256(pool_path):
        raise ValueError(f"sidecar receipt pool hash mismatch: {receipt_path}")
    if not isinstance(sidecar_info, dict) or sidecar_info.get("sha256") != sha256(sidecar_path):
        raise ValueError(f"sidecar receipt sidecar hash mismatch: {receipt_path}")
    if receipt.get("rows") != len(read_jsonl(sidecar_path)):
        raise ValueError(f"sidecar receipt row count mismatch: {receipt_path}")
    return receipt


def attach(pool_path: Path, sidecar_path: Path, sidecar_receipt_path: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    pool, sidecar = read_jsonl(pool_path), read_jsonl(sidecar_path)
    if sidecar_receipt_path is not None:
        verify_sidecar_receipt(pool_path, sidecar_path, sidecar_receipt_path)
    if len(pool) != len(sidecar):
        raise ValueError(f"row count mismatch: pool={len(pool)} sidecar={len(sidecar)}")
    output, state_counts = [], {"annotated": 0, "unannotated": 0}
    for index, (row, meta) in enumerate(zip(pool, sidecar)):
        _validate_metadata(row, meta, index)
        copied = dict(row)
        for key in ("boundary_state", "unannotated_reason", "boundary_known", "boundary_events", "boundary_contract"):
            copied[key] = meta.get(key)
        output.append(copied)
        state_counts[str(meta["boundary_state"])] += 1
    return output, state_counts


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--train-sidecar", type=Path, required=True)
    ap.add_argument("--dev-sidecar", type=Path, required=True)
    ap.add_argument("--train-sidecar-receipt", type=Path, required=True)
    ap.add_argument("--dev-sidecar-receipt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output directory: {a.out}")
    train_receipt = verify_sidecar_receipt(a.train, a.train_sidecar, a.train_sidecar_receipt)
    dev_receipt = verify_sidecar_receipt(a.dev, a.dev_sidecar, a.dev_sidecar_receipt)
    train, train_states = attach(a.train, a.train_sidecar)
    dev, dev_states = attach(a.dev, a.dev_sidecar)
    if not train or not dev:
        raise SystemExit("empty train or dev manifest")
    for arm in ("a0", "a1"):
        write_jsonl(a.out / arm / "train.jsonl", train)
        write_jsonl(a.out / arm / "dev.jsonl", dev)
    hashes = {name: sha256(a.out / arm / f"{split}.jsonl")
              for name, arm, split in (
                  ("train_a0_sha256", "a0", "train"), ("train_a1_sha256", "a1", "train"),
                  ("dev_a0_sha256", "a0", "dev"), ("dev_a1_sha256", "a1", "dev"))}
    if hashes["train_a0_sha256"] != hashes["train_a1_sha256"] or hashes["dev_a0_sha256"] != hashes["dev_a1_sha256"]:
        raise SystemExit("A0/A1 manifests are not byte-identical")
    receipt = {
        "schema": SCHEMA,
        "builder": "experiments/prosody/build_manifest.py",
        "parent_pool": {"train_sha256": sha256(a.train), "dev_sha256": sha256(a.dev)},
        "sidecar": {"train_sha256": sha256(a.train_sidecar), "dev_sha256": sha256(a.dev_sidecar)},
        "sidecar_receipts": {"train_sha256": sha256(a.train_sidecar_receipt), "dev_sha256": sha256(a.dev_sidecar_receipt),
                             "train_builder_sha256": train_receipt.get("builder_sha256"),
                             "dev_builder_sha256": dev_receipt.get("builder_sha256")},
        "rows": {"train": len(train), "dev": len(dev), "excluded": 0},
        "boundary_states": {"train": train_states, "dev": dev_states},
        "objective": "attach verified boundary metadata without changing audio, speaker, split, stress, tone, IPA or order",
        "matched": True,
        "ordering": "parent JSONL order preserved",
        "licence": "inherited from parent pool and sidecar; no audio or dataset bytes copied",
        **hashes,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "train_rows": len(train), "dev_rows": len(dev), "boundary_states": receipt["boundary_states"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

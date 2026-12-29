#!/usr/bin/env python3
"""Build deterministic, matched typed-boundary counterfactual panels.

The source panel is never edited. Variant JSONL rows contain only the fields
already accepted by the evaluator: boundary metadata is changed, while audio,
IPA, prompts, split metadata and row order remain unchanged. A separate
sidecar records strata and exclusions, so evaluator schema permissiveness is
not an experimental assumption.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

EVENTS = {"minor", "major"}
VARIANTS = ("shifted_position", "type_swap", "unknown_boundary", "null_known_true")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_row(row: dict[str, Any], index: int) -> None:
    ipa = row.get("ipa")
    if not isinstance(ipa, str) or not ipa.strip():
        raise ValueError(f"row {index} IPA must be a non-empty string")
    words = ipa.split()
    events = row.get("boundary_events")
    known = row.get("boundary_known")
    if not isinstance(events, list) or not isinstance(known, list):
        raise ValueError(f"row {index} has no typed boundary lists")
    if len(events) != len(words) or len(known) != len(words):
        raise ValueError(f"row {index} boundary lengths do not match IPA words")
    if any(event is not None and event not in EVENTS for event in events):
        raise ValueError(f"row {index} has an unknown boundary event")
    if any(not isinstance(value, bool) for value in known):
        raise ValueError(f"row {index} boundary_known is not boolean")
    if any(event is not None and not value for event, value in zip(events, known)):
        raise ValueError(f"row {index} has an event marked unknown")


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("source panel is empty")
    filenames = [row.get("filename") for row in rows]
    if any(not isinstance(name, str) or not name for name in filenames):
        raise ValueError("every row needs a non-empty filename")
    if len(set(filenames)) != len(filenames):
        raise ValueError("source panel filenames must be unique")
    for i, row in enumerate(rows):
        validate_row(row, i)
    if not any(any(event is not None for event in row["boundary_events"]) for row in rows):
        raise ValueError("typed source panel has no event-bearing row")
    return rows


def row_stratum(row: dict[str, Any]) -> str:
    events = row["boundary_events"]
    positions = [i for i, event in enumerate(events) if event is not None]
    if not positions:
        return "no_event"
    if positions == [len(events) - 1]:
        return "final_only"
    if len(events) > 1 and len(events) - 1 not in positions:
        return "internal_only"
    return "internal_and_final"


def event_types(row: dict[str, Any]) -> list[str]:
    return sorted({event for event in row["boundary_events"] if event is not None})


def transform(row: dict[str, Any], variant: str, *, source_index: int, sentinel: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    out = copy.deepcopy(row)
    events = list(row["boundary_events"])
    known = list(row["boundary_known"])
    mixed_known = len(set(known)) > 1
    meta = {
        "source_row_index": source_index,
        "filename": row.get("filename"),
        "language": row.get("language"),
        "source_stratum": row_stratum(row),
        "event_types_before": event_types(row),
        "events_before": events,
        "known_before": known,
        "event_count_before": sum(event is not None for event in events),
        "mixed_known": mixed_known,
        "sentinel_excluded": False,
        "shift_applied": False,
        "shift_noop": False,
        "shift_final_held": False,
        "shift_mixed_known_held": False,
    }
    if variant == "shifted_position":
        # Position is tested only among internal words. Final boundaries are
        # held fixed so this arm cannot masquerade as an EOS or trailing-silence
        # intervention. Mixed known-state rows are held unchanged rather than
        # silently moving knownness to a different word.
        internal_count = max(0, len(events) - 1)
        if mixed_known:
            meta["shift_mixed_known_held"] = True
        elif internal_count >= 2:
            internal = events[:internal_count]
            moved = [internal[-1], *internal[:-1], events[-1]]
            if Counter(moved) != Counter(events):
                raise AssertionError("internal position shift changed the event multiset")
            out["boundary_events"] = moved
            meta["shift_applied"] = moved != events
            meta["shift_noop"] = moved == events
        else:
            meta["shift_noop"] = True
        meta["shift_final_held"] = True
    elif variant == "type_swap":
        out["boundary_events"] = [{"minor": "major", "major": "minor"}.get(event, event)
                                   for event in events]
    elif variant in {"unknown_boundary", "null_known_true"}:
        out["boundary_events"] = [None] * len(events)
        out["boundary_known"] = ([False] * len(events) if variant == "unknown_boundary" else known)
        # The typed evaluator requires one event-bearing row to exercise the
        # typed path. Keep it unchanged and remove it from paired estimates.
        if sentinel:
            out["boundary_events"] = events
            out["boundary_known"] = known
            meta["sentinel_excluded"] = True
    else:
        raise ValueError(variant)
    validate_row(out, source_index)
    meta["event_types_after"] = event_types(out)
    meta["events_after"] = out["boundary_events"]
    meta["known_after"] = out["boundary_known"]
    meta["event_count_after"] = sum(event is not None for event in out["boundary_events"])
    meta["target_stratum"] = row_stratum(out)
    return out, meta


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    return sha256(path)


def build(source: Path, out_dir: Path) -> dict[str, Any]:
    rows = load_rows(source)
    final_only = [i for i, row in enumerate(rows) if row_stratum(row) == "final_only"]
    sentinel = (final_only[0] if final_only else
                next(i for i, row in enumerate(rows) if any(x is not None for x in row["boundary_events"])))
    receipt: dict[str, Any] = {
        "schema": "upb-prosody-causal-variants/2",
        "source": {"name": source.name, "sha256": sha256(source), "rows": len(rows)},
        "sentinel": {"source_row_index": sentinel, "policy": "typed_panel_sentinel_excluded_from_unknown_boundary_and_null_known_true_effect_pairs"},
        "transformations": {
            "shifted_position": "internal word positions 0..N-2 rotate by one; final boundary and mixed-known rows are held fixed",
            "type_swap": "minor <-> major at the same word positions; event count and known flags preserved",
            "unknown_boundary": "null events and boundary_known=false for every row except the unchanged typed sentinel",
            "null_known_true": "null events with boundary_known preserved for every row except the unchanged typed sentinel; EMA control for the earlier raw null-event probe",
        },
        "invariants": ["audio", "prompt_audio", "ipa", "language", "speaker", "split", "duration", "row order", "decoder settings are external and unchanged"],
        "outputs": {},
    }
    for variant in VARIANTS:
        transformed, metadata = [], []
        for i, row in enumerate(rows):
            new_row, meta = transform(row, variant, source_index=i, sentinel=(i == sentinel))
            transformed.append(new_row)
            metadata.append(meta)
        row_path = out_dir / f"{variant}.jsonl"
        sidecar_path = out_dir / f"{variant}.metadata.jsonl"
        receipt["outputs"][variant] = {
            "path": row_path.name,
            "sha256": write_jsonl(row_path, transformed),
            "metadata_path": sidecar_path.name,
            "metadata_sha256": write_jsonl(sidecar_path, metadata),
            "rows": len(transformed),
            "strata": dict(Counter(x["source_stratum"] for x in metadata)),
            "shift_applied": sum(bool(x["shift_applied"]) for x in metadata),
            "shift_noop": sum(bool(x["shift_noop"]) for x in metadata),
            "shift_mixed_known_held": sum(bool(x["shift_mixed_known_held"]) for x in metadata),
            "sentinel_excluded": sum(bool(x["sentinel_excluded"]) for x in metadata),
        }
    receipt_path = out_dir / "receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    result = build(args.source, args.out_dir)
    print(json.dumps({"status": "PASS", "schema": result["schema"], "source_sha256": result["source"]["sha256"],
                      "rows": result["source"]["rows"], "sentinel": result["sentinel"],
                      "outputs": result["outputs"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

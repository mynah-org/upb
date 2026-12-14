#!/usr/bin/env python3
"""Build the immutable G1 metadata/prosody sidecar.

The historical G1 pool is an input, never an output.  This builder joins each
row by the complete source path recorded by the pool to the exact ``data_N``
revision used in the G1 genealogy.  It emits one deterministic metadata row in
pool order and a receipt; it never regenerates or rewrites IPA or audio.

``boundary_state`` is intentionally separate from ``boundary_events``:
``unannotated`` means that the stored orthography cannot safely provide a
boundary label, not that the utterance has no prosodic boundary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "upb-g1-recovered-sidecar/1"
BOUNDARY = {
    ",": "minor",
    ";": "minor",
    ":": "minor",
    ".": "major",
    "…": "major",
    "।": "major",
    "॥": "major",
    "?": "question",
    "!": "exclamation",
}
CLOSERS = set("'\"’”»«‹›)]}⟩")
OPENERS = set("([{“‘¿¡«‹")
DASHES = set("-‐‑‒–—―")
ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "etc", "vs", "no", "st", "jr",
    "sr", "fig", "i.e", "e.g",
}
ALLOWED_NON_BOUNDARY_PUNCT = {"'", "’", "ʼ"}


class ContractError(ValueError):
    """Raised when a source/pool contract cannot be proven."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def row_hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ContractError(f"non-object row at {path}:{line_number}")
            yield value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def canonical_path(value: str | Path) -> str:
    """Use the manifest's exact path spelling; do not resolve symlinks."""
    return str(Path(str(value)).expanduser())


def locator(value: str | Path, root: Path | None) -> str:
    path = Path(str(value))
    if root is None:
        return str(path)
    try:
        return path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ContractError(f"path is outside the declared source root: {path}") from exc


def logical_locator(value: str | Path, root: Path | None) -> str:
    path = Path(str(value))
    if root is not None:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            pass
    parts = [part for part in path.parts if part not in (path.anchor, "")]
    for home_marker in ("home", "Users"):
        if home_marker in parts:
            marker = parts.index(home_marker)
            return "/".join(parts[marker + 2:])
    return "/".join(parts[-3:])


def row_split(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("split")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ContractError(f"{row.get('filename')}: split must be an object")
    if raw and not raw.get("source_audio"):
        raise ContractError(f"{row.get('filename')}: non-empty split lacks source_audio")
    return raw


def positive_duration(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ContractError(f"{label}: duration must be numeric, not bool")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{label}: duration is unavailable") from exc
    if not math.isfinite(result) or result <= 0:
        raise ContractError(f"{label}: duration must be finite and positive")
    return result


def boundary_of_token(token: str) -> str | None:
    value = str(token).strip()
    if not value or any(ch.isspace() for ch in value):
        return "__AMBIGUOUS__"
    while value and value[-1] in CLOSERS:
        value = value[:-1]
    while value and value[0] in OPENERS:
        value = value[1:]
    if not value or (len(value) == 1 and (value in BOUNDARY or value in DASHES)):
        return "__AMBIGUOUS__"
    if any(
        unicodedata.category(ch).startswith("P")
        and ch not in BOUNDARY
        and ch not in ALLOWED_NON_BOUNDARY_PUNCT
        for ch in value
    ):
        return "__AMBIGUOUS__"
    if any(ch in value[:-1] for ch in BOUNDARY) or any(ch in value for ch in DASHES):
        return "__AMBIGUOUS__"
    if value[-1] in BOUNDARY:
        if value[-1] == ".":
            core = value[:-1]
            if (
                core.lower() in ABBREVIATIONS
                or len(core) == 1
                or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]?", core)
                or any(ch.isdigit() for ch in core)
            ):
                return "__AMBIGUOUS__"
        return BOUNDARY[value[-1]]
    return None


def _source_index(path: Path, needed_keys: set[str]) -> tuple[dict[str, dict[str, Any]], Counter[str], list[str], int]:
    index: dict[str, dict[str, Any]] = {}
    duplicate_counts: Counter[str] = Counter()
    conflicts: list[str] = []
    total_lines = 0
    for source_row in iter_jsonl(path):
        total_lines += 1
        raw_path = source_row.get("path")
        if not raw_path:
            continue
        key = canonical_path(str(raw_path))
        if key not in needed_keys:
            continue
        if key in index:
            duplicate_counts[key] += 1
            if canonical_json(index[key]) != canonical_json(source_row):
                conflicts.append(key)
            continue
        index[key] = source_row
        duplicate_counts[key] = 1
    return index, duplicate_counts, sorted(set(conflicts)), total_lines


def _split_contract(row: dict[str, Any], source: dict[str, Any]) -> tuple[str, list[str], int, list[str]]:
    split = row_split(row)
    positive_duration(row.get("duration"), f"{row.get('filename')}: pool")
    source_ipa = str(source.get("transcript", "")).split()
    if not source_ipa:
        raise ContractError(f"{row.get('filename')}: source IPA is empty")
    if split:
        full_ipa = str(split.get("ipa_full", "")).split()
        if full_ipa != source_ipa:
            raise ContractError(f"{row.get('filename')}: split.ipa_full differs from source transcript")
        prompt_words = split.get("words_prompt")
        if isinstance(prompt_words, bool) or not isinstance(prompt_words, int) or prompt_words < 0:
            raise ContractError(f"{row.get('filename')}: invalid words_prompt")
        target_ipa = str(row.get("ipa", "")).split()
        if full_ipa[prompt_words:] != target_ipa:
            raise ContractError(f"{row.get('filename')}: target IPA is not the source suffix")
        source_words = source.get("words")
        if not isinstance(source_words, list) or not all(isinstance(word, dict) for word in source_words):
            raise ContractError(f"{row.get('filename')}: source words must be a list of objects")
        if len(source_words) != len(source_ipa):
            raise ContractError(f"{row.get('filename')}: source word timing count differs from source IPA")
        if [str(word.get("word", "")) for word in source_words] != source_ipa:
            raise ContractError(f"{row.get('filename')}: source word timing IPA differs from transcript")
        split_duration = positive_duration(split.get("source_duration"), f"{row.get('filename')}: split")
        source_duration = positive_duration(source.get("duration"), f"{row.get('filename')}: source")
        if not math.isclose(split_duration, source_duration, abs_tol=0.05, rel_tol=0.0):
            raise ContractError(f"{row.get('filename')}: source duration mismatch")
        if prompt_words >= len(full_ipa) or not target_ipa:
            raise ContractError(f"{row.get('filename')}: empty or out-of-range target")
        words_target = split.get("words_target")
        if words_target is not None and (isinstance(words_target, bool) or not isinstance(words_target, int) or words_target != len(target_ipa)):
            raise ContractError(f"{row.get('filename')}: words_target mismatch")
        if split.get("prompt_ipa") is not None and str(split["prompt_ipa"]).split() != full_ipa[:prompt_words]:
            raise ContractError(f"{row.get('filename')}: prompt IPA prefix mismatch")
        return "split_source_audio", full_ipa, prompt_words, [str(x) for x in target_ipa]

    target_ipa = str(row.get("ipa", "")).split()
    if target_ipa != source_ipa:
        raise ContractError(f"{row.get('filename')}: no-split IPA differs from source transcript")
    source_words = source.get("words")
    if not isinstance(source_words, list) or not all(isinstance(word, dict) for word in source_words):
        raise ContractError(f"{row.get('filename')}: source words must be a list of objects")
    if len(source_words) != len(source_ipa):
        raise ContractError(f"{row.get('filename')}: no-split source word timing count differs from IPA")
    if [str(word.get("word", "")) for word in source_words] != source_ipa:
        raise ContractError(f"{row.get('filename')}: no-split source word timing IPA differs from transcript")
    pool_duration = positive_duration(row.get("duration"), f"{row.get('filename')}: pool")
    source_duration = positive_duration(source.get("duration"), f"{row.get('filename')}: source")
    if not math.isclose(pool_duration, source_duration, abs_tol=0.05, rel_tol=0.0):
        raise ContractError(f"{row.get('filename')}: no-split duration mismatch")
    return "base_audio_path", source_ipa, 0, [str(x) for x in target_ipa]


def _boundary_metadata(
    source: dict[str, Any],
    prompt_words: int,
    target_words: list[str],
) -> tuple[str, str, list[str | None], list[bool], int, bool]:
    transcript = source.get("transcript_orig")
    if not isinstance(transcript, str) or not transcript.strip():
        return "unannotated", "transcript_orig_missing", [None] * len(target_words), [False] * len(target_words), 0, False
    tokens = transcript.split()
    ipa_words = source.get("words") or []
    if len(tokens) != len(ipa_words):
        return "unannotated", "token_count_mismatch", [None] * len(target_words), [False] * len(target_words), len(tokens), any(ch in BOUNDARY for ch in transcript)
    labels = [boundary_of_token(token) for token in tokens]
    if any(label == "__AMBIGUOUS__" for label in labels):
        return "unannotated", "ambiguous_orthographic_token", [None] * len(target_words), [False] * len(target_words), len(tokens), any(ch in BOUNDARY for ch in transcript)
    if not any(label is not None for label in labels):
        return "unannotated", "no_punctuation_in_orthography", [None] * len(target_words), [False] * len(target_words), len(tokens), False
    return "annotated", "positionally_aligned_transcript_orig", labels[prompt_words:], [True] * len(target_words), len(tokens), True


def build_sidecar(
    pool_path: Path,
    source_path: Path,
    *,
    pool_audit: Path | None = None,
    lineage_manifests: Iterable[Path] = (),
    source_root: Path | None = None,
    check_audio: bool = True,
    expected_pool_sha256: str | None = None,
    expected_source_sha256: str | None = None,
    pool_role: str = "G1-original train.jsonl",
    source_role: str = "pilot_xhsn/data_N/train_ipa.jsonl",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pool_hash = sha256(pool_path)
    source_hash = sha256(source_path)
    if expected_pool_sha256 is not None and pool_hash != expected_pool_sha256:
        raise ContractError(f"pool hash mismatch: {pool_hash}")
    if expected_source_sha256 is not None and source_hash != expected_source_sha256:
        raise ContractError(f"source hash mismatch: {source_hash}")
    pool = read_jsonl(pool_path)
    if not pool:
        raise ContractError("pool is empty")
    needed_keys: set[str] = set()
    seen_sources: set[str] = set()
    seen_audio: set[str] = set()
    seen_filenames: set[tuple[str, str]] = set()
    for row in pool:
        filename = row.get("filename")
        language = row.get("language")
        if not isinstance(filename, str) or not filename or not isinstance(language, str) or not language:
            raise ContractError("pool rows require non-empty string filename and language")
        split = row_split(row)
        source_raw = split.get("source_audio") if split else row.get("audio")
        if not isinstance(source_raw, str) or not source_raw:
            raise ContractError(f"{filename}: source path is missing")
        source_key = canonical_path(source_raw)
        if source_key in seen_sources:
            raise ContractError(f"duplicate pool source path: {source_key}")
        seen_sources.add(source_key)
        needed_keys.add(source_key)
        audio = row.get("audio")
        if not isinstance(audio, str) or not audio:
            raise ContractError(f"{filename}: target audio is missing")
        audio_key = canonical_path(audio)
        if audio_key in seen_audio:
            raise ContractError(f"duplicate pool target audio: {audio_key}")
        seen_audio.add(audio_key)
        identity = (language, filename)
        if identity in seen_filenames:
            raise ContractError(f"duplicate pool filename identity: {identity}")
        seen_filenames.add(identity)
    source_index, duplicate_counts, conflicts, source_lines = _source_index(source_path, needed_keys)
    if conflicts:
        raise ContractError(f"conflicting duplicate source paths: {conflicts[:3]}")

    output: list[dict[str, Any]] = []
    joined_keys: set[str] = set()
    states: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    for index, row in enumerate(pool):
        split = row_split(row)
        source_raw = split.get("source_audio") if split else row.get("audio")
        if not source_raw:
            raise ContractError(f"{row.get('filename')}: source path is missing")
        source_key = canonical_path(str(source_raw))
        source = source_index.get(source_key)
        if source is None:
            raise ContractError(f"{row.get('filename')}: exact source path is absent from data_N")
        if check_audio:
            if split and not isinstance(row.get("prompt_audio"), str):
                raise ContractError(f"{row.get('filename')}: prompt audio is missing")
            for label, path in (
                ("source", source_key),
                ("target", row.get("audio")),
                ("prompt", row.get("prompt_audio") if split else None),
            ):
                if path is not None and not Path(str(path)).expanduser().is_file():
                    raise ContractError(f"{row.get('filename')}: {label} audio is missing: {path}")

        join_mode, full_ipa, prompt_words, target_words = _split_contract(row, source)
        state, reason, events, known, orthographic_token_count, orthographic_has_punctuation = _boundary_metadata(source, prompt_words, target_words)
        joined_keys.add(source_key)
        languages[str(row.get("language"))] += 1
        states[state] += 1
        reasons[reason] += 1
        output.append(
            {
                "schema": SCHEMA,
                "pool_row_index": index,
                "filename": row.get("filename"),
                "language": row.get("language"),
                "source_path": locator(source_key, source_root),
                "join_mode": join_mode,
                "source_row_sha256": row_hash(source),
                "source_occurrence_count": duplicate_counts[source_key],
                "transcript_orig_sha256": hashlib.sha256(str(source.get("transcript_orig", "")).encode("utf-8")).hexdigest(),
                "orthographic_token_count": orthographic_token_count,
                "orthographic_has_punctuation": orthographic_has_punctuation,
                "source_ipa_word_count": len(full_ipa),
                "words_prompt": prompt_words,
                "target_ipa_word_count": len(target_words),
                "boundary_state": state,
                "unannotated_reason": reason if state == "unannotated" else None,
                "boundary_known": known,
                "boundary_events": events,
                "boundary_contract": "data_N_orthographic_sidecar_v1",
            }
        )

    receipt: dict[str, Any] = {
        "schema": SCHEMA + "/receipt",
        "builder": "experiments/prosody/build_g1_sidecar.py",
        "builder_sha256": sha256(Path(__file__)),
        "pool": {"role": pool_role, "sha256": pool_hash, "rows": len(pool)},
        "source": {
            "role": source_role,
            "sha256": source_hash,
            "lines": source_lines,
            "matched_unique_paths": len(source_index),
            "indexed_needed_paths": len(joined_keys),
        },
        "pool_audit": None if pool_audit is None else {"role": "data/r9pool7/pool_audit.json", "sha256": sha256(pool_audit)},
        "lineage_manifests": sorted(
            ({"role": logical_locator(p, source_root), "sha256": sha256(p)} for p in lineage_manifests),
            key=lambda item: (item["role"], item["sha256"]),
        ),
        "join": {
            "key": "split.source_audio, else pool.audio; exact path spelling only",
            "conflicting_duplicate_paths": 0,
            "duplicate_source_records_for_joined_keys": sum(duplicate_counts[key] - 1 for key in joined_keys),
            "ipa_regenerated": False,
            "pool_modified": False,
        },
        "rows": len(output),
        "languages": dict(sorted(languages.items())),
        "boundary_states": dict(sorted(states.items())),
        "boundary_reasons": dict(sorted(reasons.items())),
        "contract": {
            "original_pool": "immutable byte-for-byte input",
            "unannotated": "unknown/unsafe orthographic boundary state, not a no-boundary claim",
            "boundary_events": "target-word aligned; null means no safely assigned label within the stated state",
            "audio_and_ipa": "referenced and checked, never copied into the sidecar",
            "check_audio": check_audio,
        },
        "command_template": [
            "python3", "experiments/prosody/build_g1_sidecar.py", "--pool", "<G1_TRAIN_JSONL>",
            "--source", "<DATA_N_TRAIN_IPA_JSONL>", "--source-root", "<PHON_ROOT>",
            "--sidecar", "<SIDECAR_JSONL>", "--receipt", "<RECEIPT_JSON>",
        ],
    }
    return output, receipt


def _write_new(path: Path, payload: str) -> None:
    if path.exists():
        raise ContractError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--pool-audit", type=Path)
    parser.add_argument("--lineage-manifest", type=Path, action="append", default=[])
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--expected-pool-sha256")
    parser.add_argument("--expected-source-sha256")
    parser.add_argument("--no-audio-check", action="store_true")
    parser.add_argument("--pool-role", default="G1-original train.jsonl")
    parser.add_argument("--source-role", default="pilot_xhsn/data_N/train_ipa.jsonl")
    args = parser.parse_args(argv)
    if args.source_root is not None:
        args.source_root = args.source_root.expanduser()
    if args.sidecar == args.receipt:
        raise SystemExit("sidecar and receipt must be different files")
    if args.sidecar.exists() or args.receipt.exists():
        raise SystemExit("refusing to overwrite an existing sidecar or receipt")
    if args.source_root is None:
        raise SystemExit("--source-root is required for path-independent sidecars")
    if args.pool_audit and not args.pool_audit.is_file():
        raise SystemExit(f"pool audit is not readable: {args.pool_audit}")
    for path in args.lineage_manifest:
        if not path.is_file():
            raise SystemExit(f"lineage manifest is not readable: {path}")
    try:
        sidecar, receipt = build_sidecar(
            args.pool,
            args.source,
            pool_audit=args.pool_audit,
            lineage_manifests=args.lineage_manifest,
            source_root=args.source_root,
            check_audio=not args.no_audio_check,
            expected_pool_sha256=args.expected_pool_sha256,
            expected_source_sha256=args.expected_source_sha256,
            pool_role=args.pool_role,
            source_role=args.source_role,
        )
        sidecar_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in sidecar)
        receipt["sidecar"] = {"role": "metadata sidecar JSONL", "sha256": hashlib.sha256(sidecar_text.encode("utf-8")).hexdigest()}
        _write_new(args.sidecar, sidecar_text)
        _write_new(args.receipt, json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    except (ContractError, OSError, ValueError) as exc:
        raise SystemExit(json.dumps({"status": "FAILED", "reason": str(exc)}, ensure_ascii=False)) from exc
    print(json.dumps({"status": "COMPLETE", "rows": len(sidecar), "boundary_states": receipt["boundary_states"], "sidecar": str(args.sidecar), "receipt": str(args.receipt)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

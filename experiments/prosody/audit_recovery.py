#!/usr/bin/env python3
"""Classify G1 pool/source joins without changing the pool.

This is a read-only audit tool.  It deliberately requires the caller to choose
the source manifests and rejects conflicting records instead of selecting the
last duplicate encountered.  It prints a JSON report; it does not write audio,
manifests, checkpoints or receipts.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

BOUNDARY = {",": "minor", ";": "minor", ":": "minor", ".": "major", "…": "major",
            "।": "major", "॥": "major", "?": "question", "!": "exclamation"}
CLOSERS = set("'\"’”»«‹›)]}⟩")
OPENERS = set("([{“‘¿¡«‹")
DASHES = set("-‐‑‒–—―")
ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "etc", "vs", "no", "st", "jr", "sr", "fig", "i.e", "e.g"}
ALLOWED_NON_BOUNDARY_PUNCT = {"'", "’", "ʼ"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical(path: str | Path) -> str:
    return str(Path(str(path)).expanduser().resolve())


def source_kind(path: Path) -> str:
    name = path.name.lower()
    if "aligned" in name:
        return "aligned"
    if name == "train.jsonl":
        return "orthographic"
    return "ipa"


def token_boundary(word: str) -> str | None:
    value = str(word).strip()
    if any(ch.isspace() for ch in value):
        return "__AMBIGUOUS__"
    while value and value[-1] in CLOSERS:
        value = value[:-1]
    while value and value[0] in OPENERS:
        value = value[1:]
    if not value or (len(value) == 1 and (value in BOUNDARY or value in DASHES)):
        return "__AMBIGUOUS__"
    if any(unicodedata.category(ch).startswith("P") and ch not in BOUNDARY
           and ch not in CLOSERS and ch not in ALLOWED_NON_BOUNDARY_PUNCT for ch in value):
        return "__AMBIGUOUS__"
    if any(ch in value[:-1] for ch in BOUNDARY) or any(ch in value for ch in DASHES):
        return "__AMBIGUOUS__"
    if value[-1] in BOUNDARY:
        if value[-1] == ".":
            core = value[:-1]
            if (core.lower() in ABBREVIATIONS or len(core) == 1 or
                    re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]?", core) or
                    any(ch.isdigit() for ch in core)):
                return "__AMBIGUOUS__"
        return BOUNDARY[value[-1]]
    return None


def punctuation_state(tokens: list[str]) -> str:
    """Return annotated, unannotated or missing for an orthographic token list."""
    if not tokens:
        return "missing"
    if not any(ch in BOUNDARY for token in tokens for ch in token):
        return "unannotated"
    return "annotated"


def load_sources(paths: list[Path]) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str]]:
    """Index one explicit source revision; fail closed on same-kind conflicts."""
    index: dict[str, dict[str, dict[str, Any]]] = {}
    conflicts: list[str] = []
    for path in paths:
        kind = source_kind(path)
        bucket = index.setdefault(kind, {})
        for row in load_rows(path):
            raw = row.get("path")
            if not raw:
                continue
            key = canonical(str(raw))
            prior = bucket.get(key)
            if prior is not None and prior != row:
                conflicts.append(f"{kind}:{key}")
            elif prior is None:
                bucket[key] = row
    return index, conflicts


def source_for(index: dict[str, dict[str, dict[str, Any]]], path: str) -> dict[str, Any] | None:
    key = canonical(path)
    for kind in ("ipa", "orthographic"):
        if key in index.get(kind, {}):
            return index[kind][key]
    return None


def aligned_for(index: dict[str, dict[str, dict[str, Any]]], path: str) -> dict[str, Any] | None:
    key = canonical(path)
    return index.get("aligned", {}).get(key)


def classify(row: dict[str, Any], index: dict[str, dict[str, dict[str, Any]]], check_audio: bool) -> dict[str, Any]:
    split = row.get("split") or {}
    audio = split.get("source_audio") or row.get("audio")
    result: dict[str, Any] = {
        "filename": row.get("filename"),
        "language": row.get("language"),
        "primary": "other",
        "secondary": [],
        "boundary_state": "unannotated",
        "boundary_events": 0,
    }
    if not audio:
        result["primary"] = "audio_missing"
        return result
    if check_audio and not Path(str(audio)).expanduser().is_file():
        result["primary"] = "audio_missing"
        return result
    src = source_for(index, str(audio))
    if src is None:
        result["primary"] = "source_metadata_missing"
        return result
    if not str(row.get("ipa", "")).strip() or not str(split.get("ipa_full", "")).strip():
        result["primary"] = "ipa_missing"
        return result
    if not str(src.get("transcript", "")).strip():
        result["primary"] = "ipa_missing"
        return result
    full_ipa = str(split.get("ipa_full", "")).split()
    target_ipa = str(row.get("ipa", "")).split()
    source_ipa = str(src.get("transcript", "")).split()
    source_words = src.get("words") or []
    prompt_words = split.get("words_prompt")
    if isinstance(prompt_words, bool) or not isinstance(prompt_words, int) or prompt_words < 0:
        result["primary"] = "alignment_mismatch"
        result["secondary"].append("invalid_words_prompt")
        return result
    if len(full_ipa) != len(source_ipa) or len(full_ipa) != len(source_words):
        result["primary"] = "alignment_mismatch"
        result["secondary"].append("ipa_word_count")
        return result
    if prompt_words + len(target_ipa) != len(full_ipa) or full_ipa[prompt_words:] != target_ipa:
        result["primary"] = "alignment_mismatch"
        result["secondary"].append("target_suffix")
        return result
    prompt_ipa = row.get("prompt_ipa", split.get("prompt_ipa"))
    if prompt_ipa is not None and str(prompt_ipa).split() != full_ipa[:prompt_words]:
        result["primary"] = "alignment_mismatch"
        result["secondary"].append("prompt_prefix")
        return result

    try:
        source_duration = float(src["duration"])
        expected_duration = float(split.get("source_duration", row.get("duration")))
        if abs(source_duration - expected_duration) > 0.05:
            result["primary"] = "other"
            result["secondary"].append("duration_mismatch")
    except (KeyError, TypeError, ValueError):
        result["secondary"].append("duration_unavailable")

    aligned = aligned_for(index, str(audio))
    words = (aligned or {}).get("words") if aligned else None
    method = "aligned_word_records" if words else "transcript_orig_tokens"
    if not words:
        transcript_orig = str(src.get("transcript_orig", "")).split()
        if len(transcript_orig) != len(source_words):
            result["primary"] = "orthographic_text_missing"
            result["boundary_state"] = "unannotated"
            return result
        words = [{"word": token} for token in transcript_orig]
    if len(words) != len(source_words):
        result["primary"] = "orthographic_text_missing"
        result["boundary_state"] = "unannotated"
        return result

    labels: list[str | None] = []
    for i, word in enumerate(words):
        label = token_boundary(word.get("word", ""))
        if label == "__AMBIGUOUS__" and i >= prompt_words:
            result["primary"] = "ambiguous_correspondence"
            result["secondary"].append(f"ambiguous_word_{i}")
            return result
        labels.append(label)
    result["boundary_state"] = punctuation_state([str(w.get("word", "")) for w in words])
    result["boundary_method"] = method
    result["boundary_events"] = sum(1 for label in labels[prompt_words:] if label is not None)
    if result["primary"] == "other" and "duration_mismatch" in result["secondary"]:
        return result
    result["primary"] = "recoverable"
    if full_ipa != source_ipa:
        result["secondary"].append("source_ipa_mismatch")
    if result["boundary_state"] == "unannotated":
        result["secondary"].append("boundary_unannotated")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--source-manifest", type=Path, action="append", required=True)
    ap.add_argument("--language", action="append", dest="languages")
    ap.add_argument("--check-audio", action="store_true")
    ap.add_argument("--excluded-only", action="store_true")
    args = ap.parse_args(argv)
    index, conflicts = load_sources(args.source_manifest)
    wanted = set(args.languages or [])
    rows = [r for r in load_rows(args.pool) if not wanted or r.get("language") in wanted]
    records = [classify(r, index, args.check_audio) for r in rows]
    counts = collections.Counter(r["primary"] for r in records)
    by_lang: dict[str, collections.Counter[str]] = {}
    for record in records:
        by_lang.setdefault(str(record["language"]), collections.Counter())[record["primary"]] += 1
    print(json.dumps({
        "schema": "upb-g1-recovery-audit/1",
        "pool": str(args.pool),
        "pool_sha256": sha256(args.pool),
        "source_manifests": {str(p): sha256(p) for p in args.source_manifest},
        "source_conflicts": conflicts,
        "rows": len(records),
        "counts": dict(sorted(counts.items())),
        "by_language": {k: dict(sorted(v.items())) for k, v in sorted(by_lang.items())},
        "records": [r for r in records if r["primary"] != "recoverable"] if args.excluded_only else records,
        "licence_exclusions": 0,
        "licence_note": "Licences are a receipt/release gate; no row was excluded by this audit for licence status.",
    }, ensure_ascii=False, sort_keys=True))
    return 0 if not conflicts else 4


if __name__ == "__main__":
    raise SystemExit(main())

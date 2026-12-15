#!/usr/bin/env python3
"""Read-only stratification of the candidate MIT frontend sidecar.

This reports row counts and event counts separately.  It never repairs,
filters, rewrites, or promotes a sidecar.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

COUNTER_FIELDS = ("fallback_counts", "cleanup_counts", "control_cleanup_counts")
SPARSE_COUNTER_FIELD = "input_mutation_counts"
KNOWN_PREFIXES = (
    ("combining_mark_dropped", "combining_mark_dropped"),
    ("diacritic_base_fallback", "diacritic_base_fallback"),
    ("unmapped_passthrough", "unmapped_passthrough"),
    ("punctuation_passthrough_cleaned", "punctuation_passthrough_cleaned"),
    ("schema_unknown", "schema_unknown"),
    ("orthography_edge_unexpected_stripped", "unexpected_edge_punctuation"),
    ("orthography_word_count_changed", "word_count_changed"),
    ("input_pre_rewrite", "input_pre_rewrite"),
    ("input_hyphen_removed", "input_hyphen_removed"),
    ("norm_word_changed", "norm_word_changed"),
    ("input_apostrophe_normalized", "apostrophe_normalized"),
    ("orthography_edge_punctuation_stripped", "edge_punctuation_stripped"),
    ("non_ascii_whitespace", "non_ascii_whitespace"),
)


def iter_counter(row: dict[str, Any], field: str):
    if field not in row:
        raise ValueError(f"missing required counter field {field}")
    value = row[field]
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    for key, amount in value.items():
        if not isinstance(key, str) or not key.strip() or key != key.strip():
            raise ValueError(f"{field} has a non-string/empty key")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ValueError(f"{field}.{key} must be a non-negative integer")
        if amount:
            yield key, amount


def iter_events(row: dict[str, Any]):
    for field in COUNTER_FIELDS:
        for key, amount in iter_counter(row, field):
            yield field, key, amount
    if SPARSE_COUNTER_FIELD in row:
        for key, amount in iter_counter(row, SPARSE_COUNTER_FIELD):
            yield SPARSE_COUNTER_FIELD, key, amount
    elif row.get("route_status") != "NO_MIT_TABLE":
        raise ValueError(f"missing required counter field {SPARSE_COUNTER_FIELD} for routed row")

def counter_from(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    for row in rows:
        for key, amount in iter_counter(row, field):
            counts[key] += amount
    return dict(sorted(counts.items()))


def row_reasons(row: dict[str, Any]) -> tuple[str, ...]:
    reasons: set[str] = set()
    for field, key, _ in iter_events(row):
        for prefix, reason in KNOWN_PREFIXES:
            if key == prefix or key.startswith(prefix + ":"):
                reasons.add(reason)
                break
        else:
            reasons.add(f"unknown:{field}:{key}")
    return tuple(sorted(reasons))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sidecar", type=Path, required=True)
    args = parser.parse_args()
    raw = args.sidecar.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"sidecar is not UTF-8: {exc}") from exc
    def reject_duplicates(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key}")
            out[key] = value
        return out

    def reject_constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=reject_duplicates, parse_constant=reject_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {line_no}: row is not an object")
        for field in ("language", "route_status", "filename"):
            if not isinstance(row.get(field), str) or not row[field].strip() or row[field] != row[field].strip():
                raise ValueError(f"line {line_no}: {field} must be a non-empty string")
        # Validate all counters, including rows that are nominally clean. The
        # historical sidecar intentionally omits input mutations on NO_MIT_TABLE
        # rows because those rows never enter a candidate route; this sparse
        # absence is explicit in the output rather than treated as zero.
        try:
            tuple(iter_events(row))
        except ValueError as exc:
            raise ValueError(f"line {line_no}: {exc}") from exc
        rows.append(row)
    if not rows:
        raise ValueError("sidecar contains no rows")
    statuses = collections.Counter(str(row.get("route_status")) for row in rows)
    by_language: dict[str, dict[str, int]] = {}
    for row in rows:
        language = str(row.get("language"))
        by_language.setdefault(language, {})
        status = str(row.get("route_status"))
        by_language[language][status] = by_language[language].get(status, 0) + 1

    unsafe = [row for row in rows if row.get("route_status") == "UNSAFE_TRANSFORM"]
    alignment = [row for row in rows if row.get("route_status") == "WORD_ALIGNMENT_MISMATCH"]
    reason_counts = collections.Counter(row_reasons(row) for row in unsafe)
    reason_by_language: dict[str, collections.Counter[str]] = {}
    for row in unsafe:
        bucket = reason_by_language.setdefault(str(row.get("language")), collections.Counter())
        reasons = row_reasons(row) or ("NO_RECORDED_REASON",)
        for reason in reasons:
            bucket[reason] += 1
    events_by_status: dict[str, dict[str, dict[str, int]]] = {}
    event_rows_by_status: collections.Counter[str] = collections.Counter()
    for row in rows:
        events = list(iter_events(row))
        if not events:
            continue
        status = row["route_status"]
        event_rows_by_status[status] += 1
        status_counts = events_by_status.setdefault(status, {})
        for field, key, amount in events:
            status_counts.setdefault(field, {})[key] = status_counts.setdefault(field, {}).get(key, 0) + amount
    for row in alignment:
        if not isinstance(row.get("word_alignment"), dict) or not row["word_alignment"]:
            raise ValueError(f"alignment row {row['filename']} has no word_alignment object")
    alignment_records = [{"filename": row["filename"], "language": row["language"],
                          "word_alignment": row["word_alignment"]} for row in alignment]
    print(json.dumps({
        "schema": "upb-g1-mit-unsafe-audit/1",
        "provisional": True,
        "authoritative": False,
        "diagnostic_only": True,
        "sidecar_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": len(rows),
        "route_status_counts": dict(sorted(statuses.items())),
        "by_language": {k: dict(sorted(v.items())) for k, v in sorted(by_language.items())},
        "unsafe_rows": len(unsafe),
        "alignment_rows": len(alignment),
        "unsafe_row_reason_buckets": [
            {"reasons": list(reasons) if reasons else ["NO_RECORDED_REASON"], "rows": count}
            for reasons, count in sorted(reason_counts.items())
        ],
        "unsafe_row_reason_counts_by_language": {
            language: dict(sorted(counter.items()))
            for language, counter in sorted(reason_by_language.items())
        },
        "row_reason_counts_are_non_disjoint": True,
        "sparse_counter_field_policy": {
            "field": SPARSE_COUNTER_FIELD,
            "absent_only_allowed_for_route_status": "NO_MIT_TABLE",
            "absent_rows_by_status": {
                status: sum(SPARSE_COUNTER_FIELD not in row for row in rows if row["route_status"] == status)
                for status in sorted(statuses)
            },
        },
        "nonzero_event_rows_by_status": dict(sorted(event_rows_by_status.items())),
        "event_counts_by_status": {status: fields for status, fields in sorted(events_by_status.items())},
        "unsafe_fallback_event_counts": counter_from(unsafe, "fallback_counts"),
        "unsafe_cleanup_event_counts": counter_from(unsafe, "cleanup_counts"),
        "unsafe_input_mutation_event_counts": counter_from(unsafe, "input_mutation_counts"),
        "alignment_records": alignment_records,
    }, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

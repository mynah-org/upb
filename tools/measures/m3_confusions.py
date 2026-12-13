#!/usr/bin/env python3
"""Split Swahili recognition loss by symbols exposed in the Kabyle donor."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def align(expected: list[str], observed: list[str]) -> list[tuple[int | None, str | None, str | None]]:
    n, m = len(expected), len(observed)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): d[i][0] = i
    for j in range(1, m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, out = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]):
            out.append((i - 1, expected[i - 1], observed[j - 1])); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((i - 1, expected[i - 1], None)); i -= 1
        else:
            out.append((None, None, observed[j - 1])); j -= 1
    return list(reversed(out))


def paired_reading(pairs: list[tuple[str, float, float]], compare=None) -> dict:
    """Use STIT's paired interval when supplied; stdlib fallback is testable."""
    if compare is not None:
        return compare(pairs, kind="numeric", interval="t", min_units=2, min_items=2)
    values = [c - b for _, c, b in pairs]
    if len(values) < 2:
        return {"units": len(values), "mean_change": None, "interval95": None}
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    half = 1.96 * (var / len(values)) ** 0.5
    return {"units": len(values), "mean_change": mean, "interval95": [mean - half, mean + half]}


def donor_type_counts(rows: list[dict], segmenter) -> dict[str, int]:
    counts = defaultdict(int)
    for row in rows:
        for word in str(row.get("ipa", "")).split():
            for segment in segmenter(word):
                if segment:
                    counts[segment] += 1
    return dict(counts)


def _items(path: str | os.PathLike[str]) -> tuple[dict[tuple[str, str], dict], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for row in data.get("items", []):
        if row.get("language") != "sw":
            continue
        key = (str(row["filename"]), str(row.get("seed")))
        if key in out:
            raise ValueError(f"duplicate Swahili item {key} in {path}")
        out[key] = row
    return out, data


def token_errors(row: dict) -> dict[tuple[str, int], int]:
    out = {}
    for index, expected, observed in align(list(row.get("ref") or []), list(row.get("hyp") or [])):
        if index is not None:
            out[(str(expected), index)] = int(observed != expected)
    return out


def compare_arm(base: dict, candidate: dict, shared: set[str], compare=None) -> dict:
    paired = defaultdict(list)
    missing = {"candidate": 0, "baseline": 0}
    common_keys = set(base) & set(candidate)
    missing_items = {"candidate": sorted(set(base) - set(candidate)),
                     "baseline": sorted(set(candidate) - set(base))}
    type_rows = defaultdict(list)
    invalid_items = []
    for key in common_keys:
        if list(base[key].get("ref") or []) != list(candidate[key].get("ref") or []):
            invalid_items.append({"item": key, "reason": "baseline and candidate reference phone sequences differ"})
        for label, row in (("baseline", base[key]), ("candidate", candidate[key])):
            if row.get("status") is not None and row.get("status") not in {"MEASURED", "COMPLETE", "ok"}:
                invalid_items.append({"item": key, "reason": f"{label} item status is {row.get('status')}"})
        b, c = token_errors(base[key]), token_errors(candidate[key])
        for token_key in set(b) | set(c):
            typ = token_key[0]
            if token_key in b and token_key in c:
                group = "shared" if typ in shared else "other"
                token_id = f"{key[0]}|s{key[1]}|{token_key[1]}"
                paired[group].append((token_id, float(c[token_key]), float(b[token_key])))
                type_rows[typ].append((token_id, float(c[token_key]), float(b[token_key])))
            elif token_key in c:
                missing["baseline"] += 1
            else:
                missing["candidate"] += 1
    readings = {group: paired_reading(rows, compare) for group, rows in paired.items()}
    shared_r, other_r = readings.get("shared"), readings.get("other")
    usable = bool(shared_r and other_r and shared_r.get("interval95") and other_r.get("interval95"))
    if usable:
        shared_delta = shared_r["mean_change"]
        other_delta = other_r["mean_change"]
        qualifies = shared_delta >= 2 * other_delta and shared_r["interval95"][0] > 0
        branch = "SYMBOL INTERFERENCE" if qualifies else "DIFFUSE LOSS"
        reason = "shared error increase is at least twice the other-type increase and its paired interval excludes zero" if qualifies else "the frozen interference inequality is not met"
    else:
        branch = "UNSUPPORTED"
        reason = "a paired interval is unavailable for shared or other types"
    per_type = {}
    for typ, rows in sorted(type_rows.items()):
        baseline_rate = sum(row[2] for row in rows) / len(rows)
        candidate_rate = sum(row[1] for row in rows) / len(rows)
        per_type[typ] = {"tokens": len(rows), "baseline_error_rate": baseline_rate,
                         "candidate_error_rate": candidate_rate, "error_change": candidate_rate - baseline_rate,
                         "paired": paired_reading(rows, compare)}
    if any(missing_items.values()) or invalid_items:
        branch = "UNSUPPORTED"
        reason = "baseline and candidate items do not have identical valid references"
    return {"branch": branch, "reason": reason, "shared_types": len(shared), "paired": {k: len(v) for k, v in paired.items()},
            "readings": readings, "per_phone_type": per_type, "missing_token_sides": missing,
            "missing_items": missing_items, "invalid_items": invalid_items, "common_items": len(common_keys)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--donor", type=Path, required=True)
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=RECOGNITION_JSON")
    ap.add_argument("--threshold", type=int, default=50)
    args = ap.parse_args(argv)
    audit_root = Path.home() / "upb-runtime" / "audit" / "measures_20261213"
    if audit_root.resolve() not in args.out.expanduser().resolve().parents:
        raise SystemExit("output must remain under ~/upb-runtime/audit/measures_20261213/")
    base, base_meta = _items(args.baseline)
    arm_data = {name: _items(path) for name, path in (x.split("=", 1) for x in args.arm)}
    arms = {name: value[0] for name, value in arm_data.items()}
    try:
        from stit.recognition import ref_segments
        segmenter = lambda word: ref_segments(word)
        from stit.paired import compare
    except Exception as exc:
        raise SystemExit(f"STIT is required for M3: {exc}")
    donor_rows = [json.loads(line) for line in args.donor.read_text(encoding="utf-8").splitlines() if line.strip()]
    donor_cardinality_valid = len(donor_rows) == 2999
    counts = donor_type_counts(donor_rows, segmenter)
    shared = {k for k, value in counts.items() if value >= args.threshold}
    validation = {}
    for name, meta in [("baseline", base_meta)] + [(name, value[1]) for name, value in arm_data.items()]:
        valid = meta.get("valid_languages", {}).get("sw") is True
        status_ok = meta.get("status") in {"COMPLETE", "PARTIAL"}
        invalid_max = sum(bool(row.get("hit_max_frames")) for row in meta.get("items", []) if row.get("language") == "sw")
        validation[name] = {"valid_sw": valid, "status_ok": status_ok, "report_status": meta.get("status"),
                            "sw_hit_max_frames": invalid_max}
    results = {name: compare_arm(base, rows, shared, compare) for name, rows in arms.items()}
    for name, reading in results.items():
        if (not validation["baseline"]["valid_sw"] or not validation[name]["valid_sw"] or
                not validation["baseline"]["status_ok"] or not validation[name]["status_ok"] or
                validation["baseline"]["sw_hit_max_frames"] or validation[name]["sw_hit_max_frames"]):
            reading["branch"] = "UNSUPPORTED"
            reading["reason"] = "Swahili recognition validity or max-frame coverage is not valid"
    branches = {r["branch"] for r in results.values()}
    if not donor_cardinality_valid:
        branch, reason = "UNSUPPORTED", "the frozen 2,999-row Kabyle donor selection is not the supplied input"
    elif any(r["branch"] == "UNSUPPORTED" for r in results.values()):
        branch, reason = "UNSUPPORTED", "the frozen rule cannot be applied to every requested arm"
    elif branches == {"SYMBOL INTERFERENCE"}:
        branch, reason = "SYMBOL INTERFERENCE", "both requested arms select the interference branch"
    else:
        branch, reason = "DIFFUSE LOSS", "at least one requested arm does not meet the interference rule; JT1 decides"
    out = {"schema": "upb-measures-m3/1", "status": "MEASURED" if donor_cardinality_valid and results and all(r["branch"] != "UNSUPPORTED" for r in results.values()) else "UNSUPPORTED",
           "branch": branch, "reason": reason, "threshold_tokens_per_donor_type": args.threshold,
           "donor_rows": len(donor_rows), "donor_cardinality_valid": donor_cardinality_valid,
           "donor_type_counts": counts, "shared_types": sorted(shared),
           "input_validation": validation, "arms": results}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"status": out["status"], "branch": branch, "arms": {k: v["branch"] for k, v in results.items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


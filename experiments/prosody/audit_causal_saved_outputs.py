#!/usr/bin/env python3
"""Read-only CPU audit of saved causal-generation records.

This deliberately does not regenerate audio or write a report.  It checks the
seed-11 identity inside a multi-seed run against the existing matched baseline
and enumerates frame-cap rows for every saved seed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_records(run: Path) -> dict[tuple[str, int], dict[str, Any]]:
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for line_no, line in enumerate((run / "records.partial.jsonl").read_text().splitlines(), 1):
        if not line.strip():
            continue
        payload = json.loads(line)
        record = payload.get("record")
        if not isinstance(record, dict):
            continue
        record = dict(record)
        record["_trace"] = payload.get("trace") or {}
        key = (str(record["filename"]), int(record["seed"]))
        if key in records:
            raise ValueError(f"duplicate record key at line {line_no}: {key}")
        records[key] = record
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi-seed", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    multi = load_records(args.multi_seed)
    baseline = load_records(args.baseline)

    multi_seed11 = {name: row for (name, seed), row in multi.items() if seed == 11}
    baseline_seed11 = {name: row for (name, seed), row in baseline.items() if seed == 11}
    common = sorted(set(multi_seed11) & set(baseline_seed11))
    differences = []
    for name in common:
        left, right = multi_seed11[name], baseline_seed11[name]
        for field in ("wav_sha256", "frames", "duration_s", "hit_max_frames", "wav_file"):
            if left.get(field) != right.get(field):
                differences.append({"filename": name, "field": field,
                                    "multi_seed11": left.get(field),
                                    "baseline_seed11": right.get(field)})

    by_seed = {}
    for seed in sorted({seed for _, seed in multi}):
        rows = [row for (_, row_seed), row in multi.items() if row_seed == seed]
        caps = sorted(str(row["filename"]) for row in rows if row.get("hit_max_frames"))
        cap_details = []
        for row in rows:
            if not row.get("hit_max_frames"):
                continue
            eos = [float(value) for value in (row.get("_trace") or {}).get("eos", [])]
            cap_details.append({
                "filename": str(row["filename"]),
                "seed": seed,
                "frames": row.get("frames"),
                "segments": row.get("segments"),
                "duration_s": row.get("duration_s"),
                "eos_frames": len(eos),
                "eos_last": eos[-1] if eos else None,
                "eos_max": max(eos) if eos else None,
                "eos_above_minus_one": sum(value > -1.0 for value in eos),
            })
        by_seed[str(seed)] = {
            "rows": len(rows),
            "cap_rows": caps,
            "cap_details": cap_details,
            "cap_count": len(caps),
            "mean_duration_s": (sum(float(row["duration_s"]) for row in rows) / len(rows)
                                 if rows else None),
        }

    print(json.dumps({
        "schema": "upb-prosody-saved-output-audit/1",
        "multi_seed_rows": len(multi),
        "baseline_rows": len(baseline),
        "common_seed11_rows": len(common),
        "seed11_differences": differences,
        "seed11_identity_pass": bool(common) and not differences,
        "by_seed": by_seed,
    }, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

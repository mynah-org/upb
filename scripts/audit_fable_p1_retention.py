#!/usr/bin/env python3
"""Audit matched Fable P1 free-running retention artifacts without promoting them.

The generated phone recognizer is deliberately treated as a diagnostic.  This
auditor first checks provenance/completeness and reports paired duration/EOS
drift for base, initialized compact, trained compact and trained original
conditions.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


EXPECTED = ("base_original", "init_compact", "student_compact", "student_original")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def median_or_none(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def summarize(run: dict, per_path: Path | None) -> dict:
    records = run.get("records", [])
    conditions = list(run.get("conditions", []))
    seeds = tuple(run.get("seeds", []))
    rows = int(run.get("rows", 0))
    keys = [(r.get("condition"), r.get("filename"), r.get("seed")) for r in records]
    unique = len(set(keys))
    by_condition: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_condition[str(record.get("condition"))].append(record)

    condition_checks = {}
    durations = {}
    cap_rates = {}
    for condition in EXPECTED:
        items = by_condition.get(condition, [])
        expected = rows * len(seeds)
        condition_checks[condition] = {
            "records": len(items),
            "expected": expected,
            "complete": len(items) == expected and len({(i.get("filename"), i.get("seed")) for i in items}) == expected,
        }
        durations[condition] = median_or_none([float(i["duration_s"]) for i in items if "duration_s" in i])
        cap_rates[condition] = (
            sum(bool(i.get("hit_max_frames")) for i in items) / len(items) if items else None
        )

    indexed = {
        (r.get("condition"), r.get("filename"), r.get("seed")): r for r in records
    }
    paired = {}
    baseline = "base_original"
    for condition in EXPECTED[1:]:
        deltas = []
        for key, candidate in indexed.items():
            if key[0] != condition:
                continue
            ref = indexed.get((baseline, key[1], key[2]))
            if ref is not None:
                deltas.append(float(candidate["duration_s"]) - float(ref["duration_s"]))
        paired[condition] = {
            "n": len(deltas),
            "median_duration_delta_s": median_or_none(deltas),
            "mean_duration_delta_s": float(statistics.fmean(deltas)) if deltas else None,
        }

    recognition = None
    if per_path is not None and per_path.exists():
        per = load(per_path)
        recognition = {
            "status": per.get("status"),
            "valid_languages": per.get("valid_languages"),
            "paired_per_delta": per.get("paired_per_delta"),
            "real_speech_floor": per.get("real_speech_floor"),
        }

    checks = {
        "run_status": run.get("status") == "COMPLETE",
        "expected_conditions": conditions == list(EXPECTED),
        "unique_record_keys": unique == len(records),
        "condition_completeness": all(v["complete"] for v in condition_checks.values()),
        "serving_defaults_match": bool(run.get("matches_serving_defaults")),
        "dropped_no_prompt": run.get("dropped_no_prompt", 0) == 0,
        "model_hash_present": bool(run.get("base_model_sha256")),
        "contract_hash_present": bool(run.get("contract_sha256")),
    }
    return {
        "schema": "upb-p1-retention-audit/1",
        "status": "COMPLETE" if all(checks.values()) else "INCONCLUSIVE",
        "checks": checks,
        "rows": rows,
        "seeds": list(seeds),
        "records": len(records),
        "condition_checks": condition_checks,
        "median_duration_s": durations,
        "hit_max_frames_rate": cap_rates,
        "paired_duration_delta_vs_base": paired,
        "recognition_diagnostic": recognition,
        "provenance": {
            "base_model_sha256": run.get("base_model_sha256"),
            "contract_sha256": run.get("contract_sha256"),
            "effective_config": run.get("effective_config"),
        },
        "interpretation": (
            "Retention/EOS audit only. Recognition remains a diagnostic; no phonetic, "
            "naturalness, speaker-cloning or neighboring-phone claim follows without "
            "independent calibrated acoustic/listening and preservation evidence."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result_path = args.run_dir / "summary.json"
    summary = load(result_path) if result_path.exists() else None
    # The worker summary is an index; arm results contain the authoritative records.
    arms = {}
    failures = []
    for arm in ("control", "mixed", "compact"):
        result = args.run_dir / arm / "results.json"
        per = args.run_dir / arm / "per.json"
        if not result.exists():
            failures.append(f"missing {result}")
            continue
        arms[arm] = summarize(load(result), per)
    output = {
        "schema": "upb-p1-retention-audit-batch/1",
        "status": "COMPLETE" if not failures and all(v["status"] == "COMPLETE" for v in arms.values()) else "INCONCLUSIVE",
        "summary_artifact": str(result_path) if summary is not None else None,
        "failures": failures,
        "arms": arms,
        "interpretation": "The three-arm batch must pass artifact checks before scientific comparison; this tool does not promote phonetic capability.",
    }
    out = args.out or (args.run_dir / "retention_audit.json")
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "arms": list(arms), "failures": failures}, indent=2))
    return 0 if output["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())

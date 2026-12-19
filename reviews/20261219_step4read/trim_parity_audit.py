#!/usr/bin/env python3
"""Trimming-parity audit (Neon #13 Q2 Stage 0, CPU on dgx).
Trailing-silence distributions (STIT speech_bounds trail_s_est) for
deterministic stride samples of the AR donor pool vs the trimmed replay
pool used by step-4 TRAIN. If donor trails are systematically longer,
the pool itself teaches longer EOS tails (contradictory boundaries).
usage: trim_parity_audit.py DONOR_JSONL REPLAY_JSONL STIT_SRC N OUT.json"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[3])
from stit import speech_bounds as sb  # noqa: E402

N = int(sys.argv[4])


def sample(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    stride = max(1, len(rows) // N)
    return rows[::stride][:N]


def audit(rows):
    trails, missing = [], 0
    for r in rows:
        p = r.get("audio")
        if not p or not Path(p).exists():
            missing += 1
            continue
        m = sb.measure_file(p)
        if m.get("speech_found"):
            trails.append(m["trail_s_est"])
    trails.sort()
    q = lambda f: trails[min(len(trails) - 1, int(f * len(trails)))] if trails else None
    return {"n": len(trails), "missing": missing,
            "trail_median_s": statistics.median(trails) if trails else None,
            "trail_p90_s": q(0.90), "trail_p99_s": q(0.99), "trail_max_s": trails[-1] if trails else None,
            "frac_trail_gt_0p5s": sum(t > 0.5 for t in trails) / len(trails) if trails else None,
            "frac_trail_gt_1s": sum(t > 1.0 for t in trails) / len(trails) if trails else None}


res = {"stit_schema": sb.SCHEMA, "config_sha256": sb.config_sha256(),
       "donor": audit(sample(sys.argv[1])), "replay_trim": audit(sample(sys.argv[2]))}
print(json.dumps(res, indent=1))
Path(sys.argv[5]).write_text(json.dumps(res, indent=1) + "\n")

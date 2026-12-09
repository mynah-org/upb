#!/usr/bin/env python3
"""Sentinel readouts at intermediate donor-admission checkpoints (after the final readouts of every arm): the
full host-reuse panel and preservation panel, a lighter in-donor panel (60 rows instead of 200). They show
whether a treatment's effect appears early or decays, with the same controls as the final readout.
usage: queue_acq_sentinels.py SHORT(HYBRID|FLAT)"""
import json
import os
import sys

P = sys.argv[1]
TAG = os.environ.get("IDTAG", "")
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
out = []
for arm, step in (("A2", 500), ("A2K", 500), ("A3", 250), ("A3", 500), ("A0", 500)):
    name = f"ACQ-{P}-{arm}"
    out.append({
        "id": f"R9{TAG}-{name}-SENT-{step}", "status": "PENDING",
        "command": f"bash {R9}/acq/run_acq_eval.sh {R9}/runs/{name}/sentinel_{step:06d} {R9}/runs/{name}/train/checkpoint_{step:06d}.pt {P}-{arm}@{step} 60",
        "depends": [f"R9{TAG}-{name}-EVAL", f"R9{TAG}-ACQ-{P}-A4-EVAL"],
        "allow_dependency_status": ["PASS", "FAIL", "FAILED", "INCONCLUSIVE"], "pass_statuses": ["COMPLETE"],
        "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"], "timeout_s": 10800,
        "result_file": f"{R9}/runs/{name}/sentinel_{step:06d}/results.json",
        "hypothesis": "Trajectory of acquisition, twin specificity, host reuse and preservation before the final step.",
        "package": "run_acq_eval.sh", "scientific_gate": "Sentinel: descriptive; 60 in-donor rows.",
    })
print(json.dumps(out))

#!/usr/bin/env python3
"""Fallbacks that keep a machine productive when a gate fails (each runs ONLY if its primary failed):
  W2 no-holdout arm failed (pool not admitted, selection missing, trainer error) -> the same arm on the base
  corpus (2,528 rows, 32K exposures) so the representation comparison and the donor-admission parent still exist.
usage: queue_fallback.py MACHINE(1|2)   (IDTAG as in queue_wave2.py)"""
import json
import os
import sys

TAG = os.environ.get("IDTAG", "")
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
V2, RUNS = f"{R9}/v2", f"{R9}/runs"
ARMS = {"1": [("HYBRID", "hybrid_v3"), ("ATOMIC", "atomic_fixed")], "2": [("FLAT", "flat_v2"), ("SHUF", "hybrid_v3_shuffled")]}[sys.argv[1]]
out = []
for short, arm in ARMS:
    name = f"W2FB-{short}"
    out.append({
        "id": f"R9{TAG}-{name}-TRAIN", "status": "PENDING",
        "command": f"POOL_OVERRIDE=/home/gabriele/fable-upb-staging/data/mls23clean bash {V2}/run_wave2_train.sh {name} {arm} 32000",
        "depends": [f"R9{TAG}-W2-{short}-TRAIN"], "allow_dependency_status": ["FAILED", "FAIL", "BLOCKED", "INCONCLUSIVE"],
        "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 14400,
        "result_file": f"{RUNS}/{name}/train/results.json",
        "preflight": f"test ! -e {RUNS}/{name}/train/results.json; bash {V2}/ensure_selection.sh",
        "hypothesis": "Fallback: representation arm on the base corpus when the pool arm could not run.",
        "package": "upbn/train.py", "scientific_gate": "Not comparable with pool arms; keeps a valid parent available.",
    })
    out.append({
        "id": f"R9{TAG}-{name}-EVAL-FINAL-RAW", "status": "PENDING",
        "command": f"bash {V2}/run_wave2_eval.sh {name} final raw --lang-mode true --lang-mode null",
        "depends": [f"R9{TAG}-{name}-TRAIN"], "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"],
        "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"], "timeout_s": 7200,
        "result_file": f"{RUNS}/{name}/eval_final_raw/results.json", "hypothesis": "Fallback readout.",
        "package": "eval_upb_native.py", "scientific_gate": "Calibrated languages only.",
    })
print(json.dumps(out))

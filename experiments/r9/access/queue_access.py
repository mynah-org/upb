#!/usr/bin/env python3
"""Encoder-only holdout arms on this machine's wave-2 parent backbone (frozen), fresh encoders, 16K row exposures.
Arms on one machine share one backbone, so differences between them are differences of representation only.
usage: queue_access.py MACHINE(1|2)   (IDTAG as elsewhere)"""
import json
import os
import sys

TAG = os.environ.get("IDTAG", "")
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
PARENT, ARMS = {"1": ("W2-HYBRID", [("HYBRID", "hybrid_v3"), ("ATOMIC", "atomic_fixed")]),
                "2": ("W2-FLAT", [("FLAT", "flat_v2"), ("SHUF", "hybrid_v3_shuffled")])}[sys.argv[1]]
PCK = f"$(bash {R9}/acq/final_ckpt.sh {PARENT})"
smoke_arm = ARMS[0][1]
smoke = f"R9{TAG}-ACCESS-SMOKE"
out = [{
    "id": smoke, "status": "PENDING",
    "command": f"bash {R9}/access/run_access_smoke.sh {R9}/runs/ACCESS-SMOKE {smoke_arm} {R9}/runs/{PARENT}/train/checkpoint_000250.pt",
    "depends": [f"R9{TAG}-{PARENT}-TRAIN"], "allow_dependency_status": ["PASS"], "pass_statuses": ["SMOKE_OK"],
    "fail_statuses": ["SMOKE_FAILED"], "timeout_s": 5400, "result_file": f"{R9}/runs/ACCESS-SMOKE/results.json",
    "preflight": f"test ! -e {R9}/runs/ACCESS-SMOKE/results.json",
    "hypothesis": "train_access.py keeps the backbone bit-identical to the parent and resumes onto the straight trajectory.",
    "package": "upbn/train_access.py", "scientific_gate": "Operational gate.",
}]
for phone, ptag in (("ɲ", "N"), ("ɡ", "G")):
    for short, arm in ARMS:
        name = f"W3A{ptag}-{short}"
        hyp = (f"Encoder-only holdout of {phone}: the frozen {PARENT} backbone has heard it, the fresh {arm} encoder never. "
               "Realisation above the atomic / shuffled control = access through feature composition (acoustics constant).")
        out.append({
            "id": f"R9{TAG}-{name}-TRAIN", "status": "PENDING",
            "command": f"bash {R9}/access/run_access.sh {name} {arm} {phone} {PCK} --steps 2000 --save-every 250,500,1000,2000",
            "depends": [smoke], "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"],
            "timeout_s": 10800, "result_file": f"{R9}/runs/{name}/train/results.json", "hypothesis": hyp,
            "package": "upbn/train_access.py", "scientific_gate": "Read from the free-running evaluation.",
        })
        out.append({
            "id": f"R9{TAG}-{name}-EVAL", "status": "PENDING",
            "command": (f"FOCUS={phone} bash {R9}/v2/run_eval.sh {R9}/runs/{name}/eval_final_raw {R9}/runs/{name}/train/checkpoint_002000.pt "
                        f"{R9}/panels/panel_test8.jsonl --seed 11 --seed 29 --cfg 1.0 --cfg 2.0 --unknown-language null --expect-step 2000"),
            "depends": [f"R9{TAG}-{name}-TRAIN"], "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"],
            "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"], "timeout_s": 7200,
            "result_file": f"{R9}/runs/{name}/eval_final_raw/results.json", "hypothesis": hyp,
            "package": "eval_upb_native.py + score_recognition.py",
            "scientific_gate": "Held-out phone recall only where the recogniser's real-speech target rate passes.",
        })
print(json.dumps(out))

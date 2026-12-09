#!/usr/bin/env python3
"""Wave 1: isolate the training-contract variables on one representation (flat_v2), same 2,528 rows as the
historical runs. One variable changes per arm. usage: queue_wave1.py MACHINE(1|2) [SMOKE_ID]"""
import json
import os
import sys

TAG = os.environ.get("IDTAG", "")   # suffix for a re-queue after a failed gate; run directories are unchanged

machine = sys.argv[1]
smoke = sys.argv[2:3]
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
V2, RUNS, PANEL = f"{R9}/v2", f"{R9}/runs", f"{R9}/panels/panel_test8.jsonl"
OLD = ("--batch-size 8 --flow-batch-multiplier 1 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1 "
       "--weight-decay 0 --steps 4000 --save-every 250,500,1000,2000,3000,4000 --seed 20261205")
ARMS = {
    "W1-REPRO": (OLD + " --text-dropout 0 --voice-dropout 0 --recipe old_nodrop", [2000, 4000],
                 "The revision-2 trainer with the historical recipe and no conditional dropout reproduces the "
                 "historical C trajectory (dev minimum near 2-3K, guided inference worse than unguided)."),
    "W1-DROP": (OLD + " --recipe old_drop", [2000, 4000],
                "Restoring conditional dropout alone (0.2 / 0.2) repairs guided inference: cfg 2 beats cfg 1."),
    "W1-DROPFBM": (OLD.replace("--flow-batch-multiplier 1", "--flow-batch-multiplier 4") + " --recipe old_drop_fbm4",
                   [2000, 4000], "Four flow draws per position lower gradient variance at equal exposure."),
    "W1-R9": ("--batch-size 16 --flow-batch-multiplier 4 --lr-backbone 5e-5 --lr-encoder 5e-4 --lr-min-ratio 0.1 "
              "--weight-decay 0.01 --steps 2000 --save-every 250,500,1000,1500,2000 --seed 20261205 --recipe r9",
              [1000, 2000], "Higher backbone rate with cosine decay, weight decay and larger batches at the same "
                            "row exposure (32K) as the 4K-step arms."),
}
mine = {"1": ["W1-REPRO", "W1-DROPFBM"], "2": ["W1-DROP", "W1-R9"]}[machine]
out = []
for name in mine:
    recipe, steps, hyp = ARMS[name]
    out.append({
        "id": f"R9{TAG}-{name}-TRAIN", "status": "PENDING",
        "command": f"bash {V2}/run_train.sh {RUNS}/{name} flat_v2 {recipe}",
        "depends": smoke, "allow_dependency_status": ["PASS"],
        "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 14400,
        "result_file": f"{RUNS}/{name}/train/results.json",
        "preflight": f"set -e; test ! -e {RUNS}/{name}/train/results.json; bash -c 'cd {V2} && sha256sum -c {V2}/SOURCES.sha256 --quiet'",
        "hypothesis": hyp, "package": "upbn/train.py (contract revision 2)",
        "scientific_gate": "Teacher-forced loss is descriptive; the arm is read from its free-running evaluations.",
    })
    for step in steps:
        for w in ("raw", "ema"):
            out.append({
                "id": f"R9{TAG}-{name}-EVAL-{step}-{w.upper()}", "status": "PENDING",
                "command": (f"bash {V2}/run_eval.sh {RUNS}/{name}/eval_{step:06d}_{w} {RUNS}/{name}/train/checkpoint_{step:06d}.pt "
                            f"{PANEL} --per-language 12 --seed 11 --seed 29 --cfg 1.0 --cfg 2.0 --unknown-language null "
                            f"--weights {w} --expect-step {step}"),
                "depends": [f"R9{TAG}-{name}-TRAIN"], "allow_dependency_status": ["PASS"],
                "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"],
                "timeout_s": 7200, "result_file": f"{RUNS}/{name}/eval_{step:06d}_{w}/results.json",
                "hypothesis": hyp, "package": "eval_upb_native.py (v2) + score_recognition.py",
                "scientific_gate": "Calibrated languages only (real-speech floor); 12 rows x 2 seeds per language.",
            })
print(json.dumps(out))

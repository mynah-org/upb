#!/usr/bin/env python3
"""Queue entries: corrected full-checkpoint readout of the historical B / C checkpoints (cfg 1 vs 2, true vs null
language, all admissible test rows, 2 seeds). usage: queue_recovery.py LANE ARM EVAL_SHA16"""
import json
import sys

lane, arm, sha = sys.argv[1:4]
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
RUNS = f"/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/{lane}/runs"
ORIG = {"B": "UPB-NATIVE-B-OVERNIGHT-R1-20261205T220345Z", "C": "UPB-NATIVE-C-OVERNIGHT-R1-20261205T220341Z"}[arm]
FORK = {"B": "UPB-NATIVE-B-LR-FORK-2K-R1-20261206T040631Z", "C": "UPB-NATIVE-C-LR-FORK-2K-R1-20261206T040555Z"}[arm]
jobs = [("ORIG-2K", ORIG, 2000), ("ORIG-4K", ORIG, 4000), ("ORIG-8K", ORIG, 8000), ("LRFORK-CUM4K", FORK, 2000),
        ("LRFORK-CUM6K", FORK, 4000), ("ORIG-1K", ORIG, 1000), ("ORIG-6K", ORIG, 6000)]
out = []
for i, (name, run, step) in enumerate(jobs):
    extra = " --base-text-control" if i == 0 else ""
    out.append({
        "id": f"R9-RECOVER-{arm}-{name}", "status": "PENDING",
        "command": (f"bash {R9}/run_eval.sh {{run_dir}} {RUNS}/{run}/train/checkpoint_{step:06d}.pt "
                    f"{R9}/panels/panel_test8.jsonl --seed 11 --seed 29 --cfg 1.0 --cfg 2.0 --lang-mode true "
                    f"--lang-mode null --unknown-language null --expect-step {step}{extra}"),
        "depends": [], "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"],
        "timeout_s": 7200, "result_file": "{run_dir}/results.json",
        "preflight": f"set -e; test \"$(sha256sum {R9}/eval_upb_native.py | cut -c1-16)\" = {sha}",
        "hypothesis": "With the jointly trained backbone actually loaded and independent prompts, the historical "
                      "checkpoints are intelligible on calibrated languages; cfg 1 vs 2 measures the cost of training "
                      "without conditional dropout.",
        "package": "eval_upb_native.py (upb-native-eval/2) + score_recognition.py",
        "scientific_gate": "PER only where the real-speech floor validates the language; B vs C is not a fair "
                           "representation comparison (boundary / unknown asymmetry) and is reported as descriptive.",
    })
print(json.dumps(out))

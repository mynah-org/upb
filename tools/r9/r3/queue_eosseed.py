#!/usr/bin/env python3
"""Seed variance of the stopping failures of the wave-2 parents (EOS investigation, 2026-12-09).

Found on the parent readouts: the evaluator seeds every generation with the same integer, so all items of one seed
share one noise stream, and the Yoruba caps sit almost entirely in ONE of the two streams (seed 29: 16 / 30 items in
both parents; seed 11: 1 - 3 / 30). A cap rate from two streams is two samples, not 404. This measures 8 streams on
the two languages that carry the failures (yo: both parents; en: hybrid raw weights) at the selection setting
(EMA, cfg 2), for both parents and the wave-1 baseline (which showed no caps on its 12 Yoruba rows).
Reading: cap rate per stream and its spread; items that cap in most streams (text-bound) vs in few (noise-bound).
No model selection rests on this. usage: queue_eosseed.py NAME CHECKPOINT STEP"""
import json
import sys

name, ckpt, step = sys.argv[1:4]
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
seeds = " ".join(f"--seed {s}" for s in (11, 29, 3, 5, 7, 13, 17, 23))
print(json.dumps([{
    "id": f"R9b-EOSSEED-{name}", "status": "PENDING",
    "command": (f"bash {R9}/r3/run_eval.sh {{run_dir}} {ckpt} {R9}/panels/panel_test8.jsonl --languages yo,en {seeds} "
                f"--cfg 2.0 --lang-mode true --unknown-language null --weights ema --expect-step {step}"),
    "depends": [], "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"],
    "timeout_s": 14400, "result_file": "{run_dir}/results.json",
    "preflight": f"set -e; test -s {ckpt}; test \"$(sha256sum {R9}/r3/eval_upb_native.py | cut -c1-16)\" = 7b0f8a0815913ff5",
    "hypothesis": __doc__.split("usage:")[0].strip(), "package": "r3/eval_upb_native.py (journalled, yields to dependency-critical readouts)",
    "scientific_gate": "Descriptive: per-stream cap rate with its spread. Not a selection criterion.",
}]))

#!/usr/bin/env python3
"""Matched screen of the training-only SSL alignment term (recovered proposal; smoke R9-REPA-SMOKE passed).

Recipe, data, seed, steps and readout are those of the wave-1 winner W1-DROP (flat_v2, 2,528 rows, 4K steps,
32K exposures), so three runs differ in one thing each:
  W1-DROP      plain trainer (already run; reference only, it used the unwrapped trainer)
  W3R-REPA     + alignment term, weight 0.2, teacher layer 12 -> backbone layer 12
  W3R-SHUF     + the same term on time-shuffled targets (same parameters, same gradient scale, no alignment)
The effect of alignment is REPA minus SHUF. Reading rule, fixed here: score = mean PER over the calibrated
languages, EMA weights, cfg 2 (the wave-1 selection setting), at 2K (speed) and 4K (level).
  REPA better than SHUF by >= .02 at either step -> continue: second seed, admitted pool, donor probes;
  within .02 at both -> no measurable effect at this size, parked (not rejected: one seed, 2,528 rows);
  REPA worse by >= .02, or cap + empty above .05 -> harmful at weight 0.2.
One arm per machine. usage: queue_repa.py ARM(REPA|SHUF)"""
import json
import sys

arm = sys.argv[1]
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
V2, RUNS, PANEL = f"{R9}/v2", f"{R9}/runs", f"{R9}/panels/panel_test8.jsonl"
OPTS = ("--batch-size 8 --flow-batch-multiplier 1 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1 "
        "--weight-decay 0 --steps 4000 --save-every 250,500,1000,2000,3000,4000 --seed 20261205 --recipe old_drop_repa")
name = f"W3R-{arm}"
doc = __doc__.split("usage:")[0].strip()
out = [{
    "id": f"R9b-{name}-TRAIN", "status": "PENDING",
    "command": f"bash {V2}/run_train_repa.sh {RUNS}/{name} flat_v2 {OPTS}" + (" --repa-shuffle" if arm == "SHUF" else ""),
    "depends": [], "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED", "ALIGNMENT_FAILED"], "timeout_s": 21600,
    "result_file": f"{RUNS}/{name}/train/results.json",
    "preflight": f"set -e; test ! -e {RUNS}/{name}/train/results.json; bash -c 'cd {V2} && sha256sum -c {V2}/SOURCES.sha256 --quiet'",
    "hypothesis": doc, "package": "upbn/train_repa.py (wraps the locked upbn/train.py)",
    "scientific_gate": "Read from the free-running evaluations; REPA minus SHUF, rule in queue_repa.py.",
}]
for step in (2000, 4000):
    for w in ("raw", "ema"):
        out.append({
            "id": f"R9b-{name}-EVAL-{step}-{w.upper()}", "status": "PENDING",
            "command": (f"bash {V2}/run_eval.sh {RUNS}/{name}/eval_{step:06d}_{w} {RUNS}/{name}/train/checkpoint_{step:06d}.pt "
                        f"{PANEL} --per-language 12 --seed 11 --seed 29 --cfg 1.0 --cfg 2.0 --unknown-language null "
                        f"--weights {w} --expect-step {step}"),
            "depends": [f"R9b-{name}-TRAIN"], "allow_dependency_status": ["PASS"],
            "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"],
            "timeout_s": 14400, "result_file": f"{RUNS}/{name}/eval_{step:06d}_{w}/results.json",
            "hypothesis": doc, "package": "eval_upb_native.py (v2) + score_recognition.py",
            "scientific_gate": "Calibrated languages only (real-speech floor); 12 rows x 2 seeds per language, as wave 1.",
        })
print(json.dumps(out))

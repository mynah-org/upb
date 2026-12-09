#!/usr/bin/env python3
"""No-SSL baseline and secondary outcomes of the SSL-alignment screen (owner refinement, 2026-12-09).

REPA better than SHUF does not show a benefit over ordinary training: shuffled supervision may itself hurt. The
screen therefore reads three arms, REPA / SHUF / no-SSL. The no-SSL arm is W1-DROP (same recipe, data, seed, steps,
readout panel and seeds) IF the wrapped trainer at weight 0 reproduces it; that is measured on 250 steps
(ZEROCHECK). EQUIVALENT -> W1-DROP is the baseline and the wrapped weight-0 arm is skipped; DIFFERENT -> the
wrapped weight-0 arm W3R-ZERO runs in full and is the baseline, W1-DROP stays a matched-recipe reference.
The primary rule (queue_repa.py: REPA minus SHUF, EMA, cfg 2, >= .02 at 2K or 4K) is unchanged. Recorded next to
it, not replacing it: REPA minus no-SSL and SHUF minus no-SSL on the same score.
Secondary outcomes (secondary_outcomes.py; exploratory, follow-up hypotheses only): substitution / deletion /
insertion split, deletion position, duration and EOS pressure, unseen sentences, unseen diphone contexts,
recogniser-calibrated feature contrasts (STIT), per-phone recall.
usage: queue_repa_baseline.py ZERO | SECONDARY ARM"""
import json
import sys

mode = sys.argv[1]
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
V2, RUNS = f"{R9}/v2", f"{R9}/runs"
doc = __doc__.split("usage:")[0].strip()
lock = f"bash -c 'cd {V2} && sha256sum -c {V2}/SOURCES.sha256 --quiet'"
out = []
if mode == "ZERO":
    out.append({
        "id": "R9b-W3R-ZEROCHECK", "status": "PENDING",
        "command": f"bash {V2}/run_repa_zero.sh check {RUNS}/W3R-ZEROCHECK {RUNS}/W1-DROP/train/checkpoint_000250.pt",
        "depends": [], "pass_statuses": ["EQUIVALENT", "DIFFERENT"], "fail_statuses": ["FAILED"], "timeout_s": 5400,
        "result_file": f"{RUNS}/W3R-ZEROCHECK/results.json",
        "preflight": f"set -e; test ! -e {RUNS}/W3R-ZEROCHECK/results.json; test -s {RUNS}/W1-DROP/train/checkpoint_000250.pt; {lock}",
        "hypothesis": doc, "package": "upbn/train_repa.py --repa-weight 0 + zero_compare.py",
        "scientific_gate": "Operational: decides which run is the no-SSL baseline. No model conclusion."})
    out.append({
        "id": "R9b-W3R-ZERO-TRAIN", "status": "PENDING",
        "command": f"bash {V2}/run_repa_zero.sh train {RUNS}/W3R-ZEROCHECK/results.json {RUNS}/W3R-ZERO",
        "depends": ["R9b-W3R-ZEROCHECK"], "allow_dependency_status": ["PASS"],
        "pass_statuses": ["COMPLETE", "SKIPPED"], "fail_statuses": ["FAILED", "ALIGNMENT_FAILED"], "timeout_s": 21600,
        "result_file": f"{RUNS}/W3R-ZERO/train/results.json",
        "preflight": f"set -e; test ! -e {RUNS}/W3R-ZERO/train/results.json; {lock}",
        "hypothesis": doc, "package": "upbn/train_repa.py --repa-weight 0",
        "scientific_gate": "Runs only when ZEROCHECK is DIFFERENT; then it is the no-SSL arm of the screen."})
    for step in (2000, 4000):
        for w in ("raw", "ema"):
            out.append({
                "id": f"R9b-W3R-ZERO-EVAL-{step}-{w.upper()}", "status": "PENDING",
                "command": f"bash {V2}/run_repa_zero.sh eval {RUNS}/W3R-ZERO {step} {w}",
                "depends": ["R9b-W3R-ZERO-TRAIN"], "allow_dependency_status": ["PASS"],
                "pass_statuses": ["COMPLETE", "SKIPPED"], "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"],
                "timeout_s": 14400, "result_file": f"{RUNS}/W3R-ZERO/eval_{step:06d}_{w}/results.json",
                "hypothesis": doc, "package": "eval_upb_native.py (v2) + score_recognition.py",
                "scientific_gate": "Same panel, rows and seeds as W1-DROP, W3R-REPA and W3R-SHUF."})
else:
    arm = sys.argv[2]
    deps = [f"R9b-W3R-{arm}-EVAL-{s}-{w}" for s in (2000, 4000) for w in ("RAW", "EMA")]
    out.append({
        "id": f"R9b-W3R-{arm}-SECONDARY", "status": "PENDING",
        "command": f"bash {V2}/run_secondary.sh {RUNS}/W3R-SECONDARY-{arm} {arm}",
        "depends": deps, "allow_dependency_status": ["PASS"],
        "pass_statuses": ["COMPLETE"], "fail_statuses": ["NO_INPUT"], "timeout_s": 10800,
        "result_file": f"{RUNS}/W3R-SECONDARY-{arm}/results.json",
        "preflight": f"set -e; test ! -e {RUNS}/W3R-SECONDARY-{arm}/results.json; test -s {R9}/summaries/raw_real_panel_dev.jsonl",
        "hypothesis": doc, "package": "secondary_outcomes.py + stit.phonetics (pinned copy, commit recorded)",
        "scientific_gate": "Exploratory. Cells the recogniser did not keep on real speech are NOT_MEASURED."})
print(json.dumps(out))

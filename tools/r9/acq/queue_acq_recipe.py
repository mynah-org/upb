#!/usr/bin/env python3
"""Corrected acquisition recipe on the full-model (joint) scope, with the controls that keep each change
attributable (owner 2026-12-10, after the verified independent review and the A4K result).

Reference: A4K = joint scope, twin margin (fixed shared-noise handling), fork from the parent EMA, 1K steps,
replay = first 3,000 rows by file-name hash drawn uniformly, flow-batch multiplier 4. It gave the strongest
acquisition of the screen and the first non-zero host reuse, with a preservation cost on sw / xh. The joint scope
unlocks every backbone layer, the flow network and the heads at once: nothing here attributes the gain to a
particular group of layers.

Two recipe corrections, each also alone (2 x 2 with A4K), same seed, data, steps and parent:
  A4KS   A4K + replay stratified by language (equal quota per language, language-balanced draw)
  A4KF   A4K + flow-batch multiplier 1 (the parent's own recipe value)
  A4KC   A4K + both                                         = the corrected recipe
Matched replay-only controls (no donor rows, batch 4 = the 4 replay rows per step of the acquisition arms, joint
scope, EMA fork, no twin term):
  A0K    with A4K's replay recipe        A0C    with the corrected replay recipe
EMA readouts of the same checkpoints (decay .999 over 1K steps: the EMA still carries about a third of the
parent, so it is reported beside the raw readout, not instead of it): A4K, A4KC.
On the hybrid parent (other worker) the like-for-like pair is added first: PE (EMA parent floor) and A4K, then
A4KC and A0C.

Readings, fixed here. Acquisition: validated in-donor cells, marked / plain. Retention: calibrated PER per
language against the EMA parent (PE) and against the matched replay-only control of the same recipe; the
acquisition-attributable cost is arm minus its control, the drift is control minus PE. A correction "helps" if
it lowers the sw / xh loss by at least .02 mean PER without lowering q|k or the emphatics by more than .10;
single seed, so smaller differences are reported as not separable. No arm is promoted by this screen.

usage: queue_acq_recipe.py FLAT|HYBRID   (prints the entries as JSON for qadd.py)"""
import json
import sys

P = sys.argv[1]
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
ACQ, RUNS = f"{R9}/acq", f"{R9}/runs"
PCK = f"$(bash {ACQ}/final_ckpt.sh $(cat {RUNS}/ACQ_PARENT_{P}.txt))"
BASE = "--scope joint --steps 1000 --save-every 500,1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema"
TWIN, STRAT, F1, NODONOR = " --twin-weight 1.0", " --replay-stratified", " --flow-batch-multiplier 1", " --donor-share 0 --batch-size 4"
doc = __doc__.split("usage:")[0].strip()
SMOKE = f"R9c-ACQ-{P}-RECIPE-SMOKE"
out = [{
    "id": SMOKE, "status": "PENDING",
    "command": (f"bash {ACQ}/run_acq_train.sh ACQ-SMOKE-RECIPE-{P} {PCK} --scope joint --steps 12 --save-every 12 --max-donor-rows 200 "
                f"--max-replay-rows 140 --parent-weights ema{TWIN}{STRAT}{F1}"),
    "depends": [], "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 3600,
    "result_file": f"{RUNS}/ACQ-SMOKE-RECIPE-{P}/train/results.json",
    "hypothesis": "Operational gate of the new trainer options (stratified replay selection and draw, multiplier 1, joint scope, EMA fork): 12 steps must complete and write a checkpoint before any arm starts.",
    "package": "upbn/acquire.py (--replay-stratified added 2026-12-10; defaults unchanged)",
}]


def train(arm, opts):
    name = f"ACQ-{P}-{arm}"
    return {"id": f"R9c-{name}-TRAIN", "status": "PENDING", "command": f"bash {ACQ}/run_acq_train.sh {name} {PCK} {BASE}{opts}",
            "depends": [SMOKE], "allow_dependency_status": ["PASS"], "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"],
            "timeout_s": 14400, "result_file": f"{RUNS}/{name}/train/results.json", "hypothesis": doc,
            "package": "upbn/acquire.py via acq/run_acq_train.sh"}


def ev(arm, weights="raw", ckpt=None, dep=None, prefix="R9c"):
    name = f"ACQ-{P}-{arm}"
    d = f"{RUNS}/{name}/eval" + ("" if weights == "raw" else "_ema")
    ck = ckpt or f"{RUNS}/{name}/train/checkpoint_001000.pt"
    return {"id": f"R9c-{name}-EVAL" + ("" if weights == "raw" else "-EMA"), "status": "PENDING",
            "command": f"bash {ACQ}/run_acq_eval.sh {d} {ck} {P}-{arm}" + ("" if weights == "raw" else "E 200 --weights ema"),
            "depends": [dep] if dep else [f"R9c-{name}-TRAIN"], "allow_dependency_status": ["PASS"],
            "pass_statuses": ["COMPLETE"], "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"], "timeout_s": 18000,
            "result_file": f"{d}/results.json", "hypothesis": doc,
            "package": "acq/run_acq_eval.sh (unchanged readout)",
            "scientific_gate": "Probes decide only in validated cells; single seed; harm margins of the first screen unchanged."}


if P == "HYBRID":
    pe = ev("PE", "raw")
    pe.update(id=f"R9c-ACQ-{P}-PE-EVAL", command=f"bash {ACQ}/run_acq_eval.sh {RUNS}/ACQ-{P}-PE/eval {PCK} {P}-PE 200 --weights ema",
              depends=[], result_file=f"{RUNS}/ACQ-{P}-PE/eval/results.json")
    out += [pe, train("A4K", TWIN), ev("A4K"), train("A4KC", TWIN + STRAT + F1), ev("A4KC"), train("A0C", NODONOR + STRAT + F1), ev("A0C")]
else:
    out += [train("A4KC", TWIN + STRAT + F1), ev("A4KC"), train("A0C", NODONOR + STRAT + F1), ev("A0C"),
            ev("A4K", "ema", dep=SMOKE), ev("A4KC", "ema"),
            train("A4KS", TWIN + STRAT), ev("A4KS"), train("A4KF", TWIN + F1), ev("A4KF"), train("A0K", NODONOR), ev("A0K")]
print(json.dumps(out, ensure_ascii=False))

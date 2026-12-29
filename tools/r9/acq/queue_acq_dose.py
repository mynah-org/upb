#!/usr/bin/env python3
"""Dose extension of the Kabyle admission screen, added 2026-12-09 after the first 1,000-step readouts.

Evidence that prompted it (flat_v2 parent, A2 = selective scope, 1,000 steps, in-donor held-out speakers,
validated probes; rate judged marked on the marked phone / on its plain twin):
  q|k   parent .15/.03 -> A2 .07/.00 (real speech .97/.00): not acquired
  ʕ|ħ   parent .97/.51 -> A2 1.00/.13: the plain twin stopped being judged marked
  zˤ|z  parent .47/.24 -> A2 .53/.17, sˤ|s .44/.15 -> .44/.07 (9 and 19 marked tokens: wide intervals)
  donor dev flow loss .2706 -> .2414 and still falling at step 1,000; preservation unchanged (PER .315 -> .318)
So the 1,000-step screen is under-dosed for the contrast with the cleanest probe (q|k), and every later arm of
the screen is compared with an A2 that has not acquired it.

  A2L  the A2 recipe unchanged (selective scope, same seed, same donor / replay rows) for 4,000 steps,
       read at 2,000 and 4,000 with the unchanged readout.

Readings: dose curve of in-donor acquisition (A2 at 1K, A2L at 2K and 4K) against the parent floor and the
real-speech reference; preservation harm margins of queue_acq.py unchanged; host reuse in usable cells only.
Hybrid_v3 vs flat_v2 at equal dose is the comparison of interest (capability acquisition is a stated objective
of the hybrid schema); equal aggregate PER of the parents says nothing about it. No arm is promoted.

usage: queue_acq_dose.py SHORT(HYBRID|FLAT) [DEPEND_ID ...]"""
import json
import os
import sys

P, extra = sys.argv[1], sys.argv[2:]
TAG = os.environ.get("IDTAG", "")
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
ACQ, RUNS = f"{R9}/acq", f"{R9}/runs"
PCK = f"$(bash {ACQ}/final_ckpt.sh $(cat {RUNS}/ACQ_PARENT_{P}.txt))"
doc = __doc__.split("usage:")[0].strip()
name = f"ACQ-{P}-A2L"
common = {"status": "PENDING", "pass_statuses": ["COMPLETE"], "hypothesis": doc}
out = [{
    "id": f"R9{TAG}-{name}-TRAIN", **common,
    "command": (f"bash {ACQ}/run_acq_train.sh {name} {PCK} --scope selective --steps 4000 --save-every 2000,4000 "
                "--max-donor-rows 3000 --max-replay-rows 3000"),
    "depends": extra, "allow_dependency_status": ["PASS", "FAIL", "FAILED"], "fail_statuses": ["FAILED"], "timeout_s": 14400,
    "result_file": f"{RUNS}/{name}/train/results.json", "package": "upbn/acquire.py",
    "scientific_gate": "Dose extension; read from the evaluation jobs.",
}]
for step in (2000, 4000):
    out.append({
        "id": f"R9{TAG}-{name}-EVAL-{step}", **common,
        "command": f"bash {ACQ}/run_acq_eval.sh {RUNS}/{name}/eval_{step} {RUNS}/{name}/train/checkpoint_{step:06d}.pt {P}-A2L{step // 1000}K",
        "depends": [f"R9{TAG}-{name}-TRAIN"], "allow_dependency_status": ["PASS"],
        "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"], "timeout_s": 14400,
        "result_file": f"{RUNS}/{name}/eval_{step}/results.json",
        "package": "run_acq_eval.sh (kab_probe_score.py, h1_score.py, score_recognition.py)",
        "scientific_gate": "Probes decide only in validated / usable cells.",
    })
print(json.dumps(out, ensure_ascii=False))

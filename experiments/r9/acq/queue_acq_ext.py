#!/usr/bin/env python3
"""Extension of the Kabyle acquisition screen with hypotheses recovered from the earlier independent proposals
(2026-12-09), appended behind the existing arms; same parent, same panels, same readout as queue_acq.py.

  A5   A2K with voice-prompt dropout 0.5 instead of 0.2 (prompt dropout as the independence mechanism).
       Earlier test (VI-B "VD", LoRA on the previous backbone): +.071, inconclusive, under contaminated prompts
       and without a trained unconditional-voice branch. Control: A2K (same recipe, dropout 0.2). Compared with
       A3 (contrast-direction invariance) on the same host-voice metric; competing mechanisms, one change each.
  GC   gradient anatomy of the admission (donor vs replay gradients per layer, same-task noise reference).
  A6   A2K with the trainable layers chosen by GC, only if GC says the data scope differs from the a-priori one.

Readout: as in queue_acq.py. A5 / A6 count as an improvement of voice reuse only if the donor's own-voice
acquisition, twin false alarms, preservation and speaker similarity are not worse than A2K by the screen's
harm margins; a smaller donor-host gap from a weaker donor is a failure, not independence.

usage: queue_acq_ext.py SHORT(HYBRID|FLAT)"""
import json
import os
import sys

P = sys.argv[1]
TAG = os.environ.get("IDTAG", "")
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
ACQ, RUNS = f"{R9}/acq", f"{R9}/runs"
PCK = f"$(bash {ACQ}/final_ckpt.sh $(cat {RUNS}/ACQ_PARENT_{P}.txt))"
SMOKE = {"HYBRID": "R9-ACQ-SMOKE-HYBRID-V3", "FLAT": "R9-ACQ-SMOKE-FLAT-V2"}[P]
depends = [f"R9{TAG}-ACQ-{P}-WAIT", SMOKE]
SEL = "--scope selective --steps 1000 --save-every 250,500,1000 --max-donor-rows 3000 --max-replay-rows 3000 --twin-weight 1.0"
doc = __doc__.split("usage:")[0].strip()
common = {"pass_statuses": ["COMPLETE"], "allow_dependency_status": ["PASS"]}
gc = f"{RUNS}/ACQ-{P}-GC/results.json"


def train(name, command, deps):
    return {"id": f"R9{TAG}-{name}-TRAIN", "status": "PENDING", "command": command, "depends": deps, **common,
            "fail_statuses": ["FAILED"], "timeout_s": 10800, "result_file": f"{RUNS}/{name}/train/results.json",
            "hypothesis": doc, "package": "upbn/acquire.py", "scientific_gate": "Matched screen; read from the evaluation job."}


def evaluate(name, arm):
    return {"id": f"R9{TAG}-{name}-EVAL", "status": "PENDING",
            "command": f"bash {ACQ}/run_acq_eval.sh {RUNS}/{name}/eval {RUNS}/{name}/train/checkpoint_001000.pt {P}-{arm}",
            "depends": [f"R9{TAG}-{name}-TRAIN"], **common, "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"],
            "timeout_s": 10800, "result_file": f"{RUNS}/{name}/eval/results.json", "hypothesis": doc,
            "package": "run_acq_eval.sh (kab_probe_score.py, h1_score.py, score_recognition.py)",
            "scientific_gate": "Probes decide only in validated / usable cells; 94 host pairs: low power for ðˤ and ħ."}


a5, a6 = f"ACQ-{P}-A5", f"ACQ-{P}-A6"
out = [
    train(a5, f"bash {ACQ}/run_acq_train.sh {a5} {PCK} {SEL} --voice-dropout 0.5", depends), evaluate(a5, "A5"),
    {"id": f"R9{TAG}-ACQ-{P}-GC", "status": "PENDING", "command": f"bash {ACQ}/run_grad_conflict.sh ACQ-{P}-GC {PCK}",
     "depends": depends, **common, "fail_statuses": [], "timeout_s": 3600, "result_file": gc,
     "preflight": f"test ! -e {gc}", "hypothesis": doc, "package": "upbn/grad_conflict.py",
     "scientific_gate": "Diagnostic with a decision rule fixed in the module; donor-replay cosines are read against the same-task noise."},
    train(a6, f"bash {ACQ}/run_acq_train_scope.sh {a6} {PCK} {gc} {SEL}", [f"R9{TAG}-ACQ-{P}-GC"]), evaluate(a6, "A6"),
]
print(json.dumps(out))

#!/usr/bin/env python3
"""Donor admission screen (Kabyle, CC0 Common Voice) on this machine's feature-arm parent of wave 2.
Pre-registered 2026-12-09 before any wave-2 result. One thing changes per arm; 1,000 steps, batch 8 (4 donor +
4 replay rows), same seed, same donor / replay rows.

  P     the parent itself (no training): floor for every readout
  A0    selective scope, replay only                     -> what replay alone does (drift, EOS)
  A1    encoder only                                     -> access without acoustic change
  A2    selective scope                                  -> acquisition
  A2K   A2 + shared-noise twin margin                    -> twin specificity
  A3    A2K + cross-voice contrast invariance            -> voice-independent reuse (hypothesis)
  A2X   A2 with every donor row containing ðˤ removed    -> ðˤ from ð (other languages) + ˤ (zˤ, tˤ, sˤ, rˤ)
  A4    joint scope + twin + invariance                  -> does full plasticity add anything

Readings (the probes decide only in validated / usable cells; everything else is exploratory):
  acquisition    in-donor marked rate of q, ħ, ðˤ, zˤ on held-out speakers, A2 vs P and vs A0
  access         A1 vs A2
  specificity    plain-twin false alarms in donor and host readouts, A2K vs A2
  voice reuse    host-voice d (edited - control) per contrast, A3 vs A2K, with the Kabyle-voice d as ceiling
  composition    ðˤ in A2X vs A2 (ceiling) and vs P (floor); compared across the two machines' parents
                 (hybrid_v3 on one, flat_v2 on the other)
  preservation   calibrated PER of parent languages and cap / empty rates vs P
A material loss of preservation (mean calibrated PER +0.05 or cap + empty +0.05 vs P) marks the arm as harmful
whatever its acquisition. No arm is promoted by this screen.

The parent is the first of the candidate runs with a COMPLETE final readout (pool arm, else its base-corpus
fallback), chosen on the worker by wait_parent.sh; P, the floor of every comparison, is that same checkpoint.

usage: queue_acq.py SHORT(HYBRID|FLAT) [TIMEOUT_S]"""
import json
import os
import sys

P = sys.argv[1]
LIMIT = sys.argv[2] if len(sys.argv) > 2 else "43200"
TAG = os.environ.get("IDTAG", "")
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
ACQ, RUNS = f"{R9}/acq", f"{R9}/runs"
PFILE = f"{RUNS}/ACQ_PARENT_{P}.txt"
PCK = f"$(bash {ACQ}/final_ckpt.sh $(cat {PFILE}))"
SMOKE = {"HYBRID": "R9-ACQ-SMOKE-HYBRID-V3", "FLAT": "R9-ACQ-SMOKE-FLAT-V2"}[P]   # the chain's own operational gate
depends = [f"R9{TAG}-ACQ-{P}-WAIT", SMOKE]
SEL = "--scope selective --steps 1000 --save-every 250,500,1000 --max-donor-rows 3000 --max-replay-rows 3000"
ARMS = [
    ("A0", SEL + " --donor-share 0"),
    ("A1", SEL.replace("selective", "encoder")),
    ("A2", SEL),
    ("A2K", SEL + " --twin-weight 1.0"),
    ("A3", SEL + " --twin-weight 1.0 --dh-weight 1.0"),
    ("A2X", SEL + " --exclude-donor-segments ðˤ"),
    ("A4", SEL.replace("selective", "joint") + " --twin-weight 1.0 --dh-weight 1.0"),
]
doc = __doc__.split("usage:")[0].strip()
common = {"pass_statuses": ["COMPLETE"], "allow_dependency_status": ["PASS"]}
out = [{
    "id": f"R9{TAG}-ACQ-{P}-WAIT", "status": "PENDING",
    "command": f"bash {ACQ}/wait_parent.sh {PFILE} {LIMIT} W2-{P} W2FB-{P}",
    "depends": [], "pass_statuses": ["READY"], "fail_statuses": ["NO_PARENT"], "timeout_s": int(LIMIT) + 900,
    "result_file": f"{PFILE}.json", "hypothesis": "A wave-2 parent with a valid final readout exists.",
    "package": "wait_parent.sh", "scientific_gate": "Scheduling only.",
}, {
    "id": f"R9{TAG}-ACQ-{P}-P-EVAL", "status": "PENDING",
    "command": f"bash {ACQ}/run_acq_eval.sh {RUNS}/ACQ-{P}-P/eval {PCK} {P}-P",
    "depends": depends, **common, "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"], "timeout_s": 10800,
    "result_file": f"{RUNS}/ACQ-{P}-P/eval/results.json", "hypothesis": doc, "package": "run_acq_eval.sh",
    "scientific_gate": "Floor readout; probes decide only in validated cells.",
}]
for arm, opts in ARMS:
    name = f"ACQ-{P}-{arm}"
    out.append({
        "id": f"R9{TAG}-{name}-TRAIN", "status": "PENDING",
        "command": f"bash {ACQ}/run_acq_train.sh {name} {PCK} {opts}",
        "depends": depends, **common, "fail_statuses": ["FAILED"], "timeout_s": 10800,
        "result_file": f"{RUNS}/{name}/train/results.json", "hypothesis": doc,
        "package": "upbn/acquire.py", "scientific_gate": "Matched screen; read from the evaluation job.",
    })
    out.append({
        "id": f"R9{TAG}-{name}-EVAL", "status": "PENDING",
        "command": f"bash {ACQ}/run_acq_eval.sh {RUNS}/{name}/eval {RUNS}/{name}/train/checkpoint_001000.pt {P}-{arm}",
        "depends": [f"R9{TAG}-{name}-TRAIN"], **common, "fail_statuses": ["SCORING_FAILED", "CONTRACT_VIOLATION"],
        "timeout_s": 10800, "result_file": f"{RUNS}/{name}/eval/results.json", "hypothesis": doc,
        "package": "run_acq_eval.sh (kab_probe_score.py, h1_score.py, score_recognition.py)",
        "scientific_gate": "Probes decide only in validated / usable cells; 94 host pairs: low power for ðˤ and ħ.",
    })
print(json.dumps(out))

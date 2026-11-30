#!/usr/bin/env python3
"""Append the bounded Fable P3b job without resetting live queue state."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
job_id = "FABLE-P3B-MLS-GPU-guided-relabel-compact"
stage = "/home/gabriele/fable-upb-staging"
fx = stage + "/fable-experiments"
data = stage + "/data/mls4"
pocket = "/home/gabriele/mynah-s2s/third_party/xproj/pocket-tts"
command = (
    "{python} " + fx + "/bin/contrastive_guidance.py "
    "--model-dir {root}/hf_v3 --pocket-root " + pocket + " --phoneme-root {root} "
    "--manifest " + data + "/eval.jsonl --contrasts " + fx + "/examples/contrasts_mls.json "
    "--out {run_dir} --device cuda --max-items 4 --parity 2 --n-bins 4006 "
    "--max-frames 375 --temp 0.3 --cfg 1.0 --eos-threshold -4.0"
)
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id,
        "status": "PENDING",
        "command": command,
        "depends": ["FABLE-P3A-MLS-GPU-counterfactual"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 28800,
        "result_file": "{run_dir}/results.json",
        "hypothesis": "Bounded free-running contrastive guidance and relabel accessibility on real MLS carriers",
        "package": "fable-upb-staging/fable-experiments/bin/contrastive_guidance.py",
        "scientific_gate": (
            "Serving-sampler parity must pass before interpretation; Spanish trill/tap recognition is invalid, "
            "so use calibrated acoustic/listening and preservation controls."
        ),
    })
    tmp = queue_path.with_suffix(queue_path.suffix + ".tmp")
    tmp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, queue_path)
print("queued", job_id)

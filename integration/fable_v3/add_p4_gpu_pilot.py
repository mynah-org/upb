#!/usr/bin/env python3
"""Queue the bounded Fable P4 CUDA smoke test and two controlled learning arms."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
stage = "/home/gabriele/fable-upb-staging"
fx = stage + "/fable-experiments"
data = stage + "/data/mls4"
plan = stage + "/run/p4/plan.json"
pocket = "/home/gabriele/mynah-s2s/third_party/xproj/pocket-tts"
depends = ["FABLE-P1-MLS-GPU-dgx1-compact"]
common = (
    "{python} " + fx + "/p4_acquisition/train_acquisition.py "
    "--model-dir {root}/hf_v3 --pocket-root " + pocket + " --plan " + plan + " "
    "--train-manifest " + data + "/train.jsonl --train-table --train-layers 0,1,2,3 "
    "--device cuda --steps __STEPS__ --out {run_dir} --arm __ARM__"
)
queue = json.loads(queue_path.read_text())
ids = {entry["id"] for entry in queue}

jobs = [
    {
        "id": "FABLE-P4-MLS-GPU-es-trill-smoke",
        "command": common.replace("__STEPS__", "2").replace("__ARM__", "gpu_smoke")
        + " --acq-share 0.5 --alpha 8 --w-contrast 1 --contrast-against twin --dry-run",
        "result_file": "{run_dir}/dry_run.json",
        "hypothesis": "P4 real-audio acquisition contract and CUDA gradient paths",
        "scientific_gate": "Implementation gate only; no phonetic claim.",
        "timeout_s": 28800,
        "depends": depends,
    },
    {
        "id": "FABLE-P4-MLS-GPU-es-trill-replay",
        "command": common.replace("__STEPS__", "1500").replace("__ARM__", "replay_only")
        + " --acq-share 0 --alpha 0 --w-contrast 0",
        "result_file": "{run_dir}/results.json",
        "hypothesis": "P4 preservation/drift floor without target acquisition supervision",
        "scientific_gate": "Teacher-forced pilot control; no trill claim without free-running calibrated acoustics.",
        "timeout_s": 28800,
        "depends": ["FABLE-P4-MLS-GPU-es-trill-smoke"],
    },
    {
        "id": "FABLE-P4-MLS-GPU-es-trill-local-contrast",
        "command": common.replace("__STEPS__", "1500").replace("__ARM__", "local_contrast")
        + " --acq-share 0.5 --alpha 8 --w-contrast 1 --contrast-against twin",
        "result_file": "{run_dir}/results.json",
        "hypothesis": "Local shared-noise phonetic acquisition of Spanish trill with preservation",
        "scientific_gate": "Require replay control, free-running serving evaluation, calibrated acoustics and preservation/listening.",
        "timeout_s": 28800,
        "depends": ["FABLE-P4-MLS-GPU-es-trill-smoke"],
    },
]

for job in jobs:
    if job["id"] in ids:
        continue
    queue.append({
        "id": job["id"],
        "status": "PENDING",
        "command": job["command"],
        "depends": job["depends"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": job["timeout_s"],
        "result_file": job["result_file"],
        "hypothesis": job["hypothesis"],
        "package": "fable-upb-staging/fable-experiments/p4_acquisition/train_acquisition.py",
        "scientific_gate": job["scientific_gate"],
    })

tmp = queue_path.with_suffix(queue_path.suffix + ".tmp")
tmp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
os.replace(tmp, queue_path)
print("queued", [j["id"] for j in jobs if j["id"] not in ids])

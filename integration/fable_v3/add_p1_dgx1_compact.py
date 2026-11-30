#!/usr/bin/env python3
"""Queue a worker-A P1 smoke test and compact arm without resetting queue state."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
stage = "/home/gabriele/fable-upb-staging"
fx = stage + "/fable-experiments"
data = stage + "/data/mls4"
contract = stage + "/run/contract/interface_contract.json"
pocket = "/home/gabriele/mynah-s2s/third_party/xproj/pocket-tts"
dry_id = "FABLE-P1-MLS-GPU-dgx1-dry-run"
compact_id = "FABLE-P1-MLS-GPU-dgx1-compact"
dry_cmd = (
    "{python} " + fx + "/bin/train_interface.py --model-dir {root}/hf_v3 --pocket-root " + pocket + " "
    "--contract " + contract + " --train-manifest " + data + "/train.jsonl --dev-manifest " + data + "/dev.jsonl "
    "--out {run_dir} --arm A_dgx1_dry --embedding pretrained --p-compact 1.0 --steps 2 --dry-run --device cuda"
)
compact_cmd = (
    "{python} " + fx + "/bin/train_interface.py --model-dir {root}/hf_v3 --pocket-root " + pocket + " "
    "--contract " + contract + " --train-manifest " + data + "/train.jsonl --dev-manifest " + data + "/dev.jsonl "
    "--embedding pretrained --device cuda --steps 1000 --out {run_dir} --arm A_dgx1_compact --p-compact 1.0"
)
queue = json.loads(queue_path.read_text())
ids = {entry["id"] for entry in queue}
if dry_id not in ids:
    queue.append({
        "id": dry_id, "status": "PENDING", "command": dry_cmd,
        "depends": ["FABLE-P3A-MLS-GPU-counterfactual"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"], "timeout_s": 28800,
        "result_file": "{run_dir}/dry_run.json",
        "hypothesis": "Fable P1 contract and gradient checks on the worker-A Pocket checkout",
        "package": "fable-upb-staging/fable-experiments/bin/train_interface.py",
        "scientific_gate": "Actual-device implementation gate only; no learning claim.",
    })
if compact_id not in ids:
    queue.append({
        "id": compact_id, "status": "PENDING", "command": compact_cmd,
        "depends": [dry_id], "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 28800, "result_file": "{run_dir}/results.json",
        "hypothesis": "Fable P1 compact segment interface migration on worker A",
        "package": "fable-upb-staging/fable-experiments/bin/train_interface.py",
        "scientific_gate": "Teacher-forced training only until independent free-running retention and acoustic preservation evaluation.",
    })
tmp = queue_path.with_suffix(queue_path.suffix + ".tmp")
tmp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
os.replace(tmp, queue_path)
print("queued", dry_id, compact_id)

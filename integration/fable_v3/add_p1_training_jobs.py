#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
stage = "/home/gabriele/fable-upb-staging"
fx = stage + "/fable-experiments"
data = stage + "/data/mls4"
contract = stage + "/run/contract/interface_contract.json"
pocket = "/home/gabriele/tyger-lab/pocket-delta/src/pocket-tts"
common = (
    "{python} " + fx + "/bin/train_interface.py --model-dir {root}/hf_v3 --pocket-root " + pocket + " "
    "--contract " + contract + " --train-manifest " + data + "/train.jsonl --dev-manifest " + data + "/dev.jsonl "
    "--embedding pretrained --device cuda --steps 1000"
)
queue = json.loads(queue_path.read_text())
ids = {entry["id"] for entry in queue}
dry_id = "FABLE-P1-MLS-GPU-dry-run"
dry_cmd = (
    "{python} " + fx + "/bin/train_interface.py --model-dir {root}/hf_v3 --pocket-root " + pocket + " "
    "--contract " + contract + " --train-manifest " + data + "/train.jsonl --dev-manifest " + data + "/dev.jsonl "
    "--out {run_dir} --arm dry --embedding pretrained --p-compact 0.5 --steps 2 --dry-run --device cuda"
)
if dry_id not in ids:
    queue.append({
        "id": dry_id, "status": "PENDING", "command": dry_cmd,
        "depends": ["FABLE-P5A-MLS-GPU-layer-probe"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 28800, "result_file": "{run_dir}/dry_run.json",
        "hypothesis": "Fable P1 genuine segment interface passes actual-device parity and gradient contracts",
        "package": "fable-upb-staging/fable-experiments/bin/train_interface.py",
        "scientific_gate": "Implementation gate only; no phonetic or free-running claim.",
    })
arms = [("control", "A_control", "0.0"), ("mixed", "A_mixed", "0.5"), ("compact", "A_compact", "1.0")]
for label, arm, p_compact in arms:
    job_id = "FABLE-P1-MLS-GPU-" + label
    command = common + " --out {run_dir} --arm " + arm + " --p-compact " + p_compact
    if job_id not in ids:
        queue.append({
            "id": job_id, "status": "PENDING", "command": command,
            "depends": [dry_id], "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
            "timeout_s": 28800, "result_file": "{run_dir}/results.json",
            "hypothesis": "Matched Fable P1 " + label + " arm on real MLS multilingual data",
            "package": "fable-upb-staging/fable-experiments/bin/train_interface.py",
            "scientific_gate": "Teacher-forced interface migration only until free-running evaluation with real-speech floor and preservation controls.",
        })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued Fable P1 dry-run and arms")

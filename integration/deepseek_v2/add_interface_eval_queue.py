#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
pkg = remote + "/worker-runtime/shared/deepseek-experiments-v2"
data = remote + "/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/test_fit.jsonl"
helper = pkg + "/bin/evaluate_interface_arms.py"
job_id = "DSA4-deepseek-interface-free-running-retention"
command = (
    "{python} " + helper + " --runtime " + remote + "/worker-runtime/dgx2/runs "
    "--out {run_dir} --model-dir {root}/hf_v3 "
    "--pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--manifest " + data + " --pkg " + pkg
)
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id, "status": "PENDING", "command": command,
        "depends": ["DSA3-deepseek-interface-segseq-lower2-400"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 28800, "result_file": "{run_dir}/summary.json",
        "hypothesis": "Free-running retention and duration remain stable after segment-level migration and lower-layer adaptation",
        "package": "deepseek-experiments-v2/pkgA_interface/evaluate.py",
        "scientific_gate": "Independent prompts and paired seeds; no ASR means INCONCLUSIVE for intelligibility/phonetic promotion.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id)

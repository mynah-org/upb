#!/usr/bin/env python3
"""Append the matched P1 free-running evaluation without rewriting the live queue."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
job_id = "FABLE-P1-MLS-GPU-free-running-retention"
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id,
        "status": "PENDING",
        "command": "{python} /home/gabriele/upb-remote-evacuation-20261129/coordinator/run_p1_free_running_eval.py {run_dir}",
        "depends": ["FABLE-P1-MLS-GPU-compact"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 28800,
        "result_file": "{run_dir}/summary.json",
        "hypothesis": "Matched serving-decoder free-running retention after P1 interface migration",
        "package": "fable-upb-staging/fable-experiments/bin/generate_free_running.py",
        "scientific_gate": "Use independent prompts/seeds and calibrated duration/EOS/recognition/preservation; no phonetic promotion from recognition alone.",
    })
    tmp = queue_path.with_suffix(queue_path.suffix + ".tmp")
    tmp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, queue_path)
    print("queued", job_id)
else:
    print("already present", job_id)

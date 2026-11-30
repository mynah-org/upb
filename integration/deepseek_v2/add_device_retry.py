#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
pkg = remote + "/worker-runtime/shared/deepseek-experiments-v2"
command = (
    "{python} " + pkg + "/bin/device_check.py --model-dir {root}/hf_v3 "
    "--pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--device cuda --out {run_dir}/device_report.json"
)
queue = json.loads(queue_path.read_text())
job_id = "DS0R-deepseek-device-check-normalized-retry"
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id,
        "status": "PENDING",
        "command": command,
        "depends": ["E05-fable-p1-free-running-mixed-pilot"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 14400,
        "result_file": "{run_dir}/device_report.json",
        "hypothesis": "Corrected DeepSeek actual-device preflight with normalized CUDA device identity",
        "package": "deepseek-experiments-v2/bin/device_check.py",
        "scientific_gate": "Must report PASS; prior DS0 failure was a device-identity comparison defect, not a model/CUDA failure.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id)

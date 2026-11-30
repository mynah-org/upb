#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
exp1 = remote + "/worker-runtime/shared/neon-experiments-fixed-exp1"
pkg = remote + "/worker-runtime/shared/neon-experiments-v2"
command = (
    "PYTHONPATH=" + exp1 + ":$PYTHONPATH {python} " + pkg + "/bin/run_velocity_cfg_factorial.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/mynah-s2s/third_party/xproj/pocket-tts "
    "--phoneme-root {root} "
    "--voice alba_casual " + remote + "/upb-remote/voices/alba-mackenna/casual.wav "
    "--voice alba_announcer " + remote + "/upb-remote/voices/alba-mackenna/announcer.wav "
    "--contrasts es_rhotic,cs_r_caron,it_gemination,stop_voicing --max-cases 4 "
    "--seed 11 --seed 29 --contrastive-steps 2 --out {run_dir} --device cuda"
)
queue = json.loads(queue_path.read_text())
job_id = "G02-neon-exp3a-velocity-cfg-alba-pilot-retry"
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id,
        "status": "PENDING",
        "command": command,
        "depends": [],
        "allow_dependency_status": [],
        "timeout_s": 14400,
        "result_file": "{run_dir}/results.json",
        "hypothesis": "Velocity-space versus z-space guidance after restoring the exp1 package import path",
        "package": "neon-experiments-v2/exp3a_velocity_cfg",
        "scientific_gate": "Two Alba prompt variants are a mechanism diagnostic, not independent-speaker evidence.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id)

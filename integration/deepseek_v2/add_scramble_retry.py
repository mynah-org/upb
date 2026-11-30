#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
pkg = remote + "/worker-runtime/shared/deepseek-experiments-v2"
data = remote + "/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed"
job_id = "DSA2R-deepseek-interface-scramble-400-check-fix"
command = (
    "{python} " + pkg + "/pkgA_interface/train_interface.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--train-manifest " + data + "/train_fit.jsonl --dev-manifest " + data + "/test_fit.jsonl "
    "--test-manifest " + data + "/test_fit.jsonl --device cuda "
    "--path-map /root/upb-remote=" + remote + "/upb-remote --steps 400 --arm control_scramble --out {run_dir}"
)
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id, "status": "PENDING", "command": command,
        "depends": ["DSA1-deepseek-interface-segseq-all-400"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 14400, "result_file": "{run_dir}/results.json",
        "hypothesis": "Matched order-scramble control after correcting parity audit to include the declared scramble transform",
        "package": "deepseek-experiments-v2/pkgA_interface + narrow checks.py fix",
        "scientific_gate": "Interpret only as structural control against DSA1; two-language bounded data remains non-universal.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id)

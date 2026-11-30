#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
pkg = remote + "/worker-runtime/shared/deepseek-experiments-v2"
data = remote + "/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed"
job_id = "DSA3-deepseek-interface-segseq-lower2-400"
command = (
    "{python} " + pkg + "/pkgA_interface/train_interface.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--train-manifest " + data + "/train_fit.jsonl --dev-manifest " + data + "/test_fit.jsonl "
    "--test-manifest " + data + "/test_fit.jsonl --device cuda "
    "--path-map /root/upb-remote=" + remote + "/upb-remote --steps 400 --arm seg_seq_lower2 --out {run_dir}"
)
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id, "status": "PENDING", "command": command,
        "depends": ["DSA2R-deepseek-interface-scramble-400-check-fix"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 14400, "result_file": "{run_dir}/results.json",
        "hypothesis": "Selective lower-layer adaptation can read the segment-level sequence when table-only migration cannot",
        "package": "deepseek-experiments-v2/pkgA_interface",
        "scientific_gate": "Bounded two-language training; interpret gap closure and retention only, not universal phonetic success.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id)

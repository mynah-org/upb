#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
pkg = remote + "/worker-runtime/shared/deepseek-experiments-v2"
data = remote + "/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed"
contract = remote + "/worker-runtime/dgx2/runs/DSA0-deepseek-interface-segseq-dry-run-doreco-20261130T151628Z/interface_contract.json"
job_id = "DSB2-deepseek-feature-directions-doreco"
command = (
    "{python} " + pkg + "/pkgB_features/feature_directions.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--contract " + contract + " --manifest " + data + "/test_fit.jsonl "
    "--rows 8 --device cuda --out {run_dir} --path-map /root/upb-remote=" + remote + "/upb-remote"
)
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id, "status": "PENDING", "command": command,
        "depends": ["DSA0-deepseek-interface-segseq-dry-run-doreco"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 14400, "result_file": "{run_dir}/results.json",
        "hypothesis": "Frozen Mixed23 text-table directions for declared phonetic features transfer to held-out pairs",
        "package": "deepseek-experiments-v2/pkgB_features",
        "scientific_gate": "Representation-only diagnostic on two-language DoReCo; positive/negative is not generated-audio evidence.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id)

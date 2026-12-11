#!/usr/bin/env python3
"""Queue the one justified Package-A retry after corrected B1."""
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
pkg = remote + "/worker-runtime/shared/agentB_repr/deepseek-experiments"
data = remote + "/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed"
job_id = "DSA5-deepseek-interface-segseq-all-400-eos-fixed"
command = (
    "{python} " + pkg + "/pkgA_interface/train_interface.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--train-manifest " + data + "/train_fit.jsonl --dev-manifest " + data + "/test_fit.jsonl "
    "--test-manifest " + data + "/test_fit.jsonl --device cuda "
    "--path-map /root/upb-remote=" + remote + "/upb-remote "
    "--steps 400 --out {run_dir} --arm seg_seq_all"
)
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id,
        "status": "PENDING",
        "command": command,
        "depends": ["DS2R4-deepseek-b1-full-single-contract"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 14400,
        "result_file": "{run_dir}/results.json",
        "hypothesis": "Corrected Package-A segment interface migration after validated B1 re-key accessibility",
        "package": "agentB_repr/deepseek-experiments/pkgA_interface",
        "scientific_gate": "One bounded eng+bej arm with corrected EOS weighting; evaluate matched cfg=2 free-running retention before any interpretation.",
    })
eval_id = "DSA6-deepseek-interface-segseq-all-eos-fixed-free-running"
run = remote + "/worker-runtime/dgx2/runs/DSA5-deepseek-interface-segseq-all-400-eos-fixed-20261130T180149Z"
eval_command = (
    "{python} " + pkg + "/pkgA_interface/evaluate.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--manifest " + data + "/test_fit.jsonl "
    "--contract " + run + "/interface_contract.json "
    "--checkpoint " + run + "/seg_seq_all.safetensors "
    "--out {run_dir} --rows 16 --seeds 11,29 --max-frames 375 "
    "--prompt independent --device cuda --path-map /root/upb-remote=" + remote + "/upb-remote"
)
if eval_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": eval_id,
        "status": "PENDING",
        "command": eval_command,
        "depends": [job_id],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 28800,
        "result_file": "{run_dir}/results.json",
        "hypothesis": "Corrected Package-A segment migration preserves matched CFG=2 free-running behavior",
        "package": "agentB_repr/deepseek-experiments/pkgA_interface/evaluate.py",
        "scientific_gate": "Per-arm duration/EOS and preservation first; independent recognition is required and must be valid by language before any phonetic interpretation.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id, eval_id)

#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
pkg = remote + "/worker-runtime/shared/deepseek-experiments-v2"
data = remote + "/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed"
common = (
    "{python} " + pkg + "/pkgA_interface/train_interface.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--train-manifest " + data + "/train_fit.jsonl "
    "--dev-manifest " + data + "/test_fit.jsonl "
    "--test-manifest " + data + "/test_fit.jsonl "
    "--device cuda --path-map /root/upb-remote=" + remote + "/upb-remote "
    "--steps 400 --out {run_dir}"
)
queue = json.loads(queue_path.read_text())
ids = {entry["id"] for entry in queue}
entries = [
    ("DSA1-deepseek-interface-segseq-all-400", common + " --arm seg_seq_all",
     ["DSA0-deepseek-interface-segseq-dry-run-doreco"],
     "Primary true segment-level interface migration, table-only, 400-step bounded arm."),
    ("DSA2-deepseek-interface-scramble-400", common + " --arm control_scramble",
     ["DSA1-deepseek-interface-segseq-all-400"],
     "Matched same-length/order-scrambled control for the segment-level migration."),
]
for job_id, command, deps, hypothesis in entries:
    if job_id in ids:
        continue
    queue.append({
        "id": job_id, "status": "PENDING", "command": command,
        "depends": deps, "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 14400, "result_file": "{run_dir}/results.json",
        "hypothesis": hypothesis, "package": "deepseek-experiments-v2/pkgA_interface",
        "scientific_gate": "Two-language DoReCo bounded training: interpret only teacher-forced gap closure and retention; no universal or phonetic promotion.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", ", ".join(job_id for job_id, *_ in entries if job_id not in ids))

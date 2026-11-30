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
    "{python} " + pkg + "/pkgB_rekey/rekey_gap.py --model-dir {root}/hf_v3 "
    "--pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--vocab-manifest " + data + "/train_fit.jsonl --manifest " + data + "/test_fit.jsonl "
    "--device cuda --path-map /root/upb-remote=" + remote + "/upb-remote"
)
queue = json.loads(queue_path.read_text())
ids = {entry["id"] for entry in queue}
entries = [
    ("DS1R-deepseek-b1-smoke-v2", common + " --rows 4 --batch-size 4 --out {run_dir}",
     ["DS0R-deepseek-device-check-normalized-retry"], 4,
     "Corrected DeepSeek B1 four-row CUDA smoke after PASS device preflight."),
    ("DS2R-deepseek-b1-full-v2", common + " --rows 64 --batch-size 8 --out {run_dir}",
     ["DS1R-deepseek-b1-smoke-v2"], 14400,
     "DeepSeek B1 limited two-language DoReCo re-key gap after corrected CUDA smoke."),
]
for job_id, command, deps, timeout_s, hypothesis in entries:
    if job_id in ids:
        continue
    queue.append({
        "id": job_id, "status": "PENDING", "command": command,
        "depends": deps, "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": timeout_s, "result_file": "{run_dir}/results.json",
        "hypothesis": hypothesis, "package": "deepseek-experiments-v2/pkgB_rekey",
        "scientific_gate": "Implementation smoke must pass table-copy, token bounds and provenance checks before interpreting any gap.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", ", ".join(job_id for job_id, *_ in entries if job_id not in ids))

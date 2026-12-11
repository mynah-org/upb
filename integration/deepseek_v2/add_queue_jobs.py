#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

qp = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
pkg = remote + "/worker-runtime/shared/deepseek-experiments-v2"
data = remote + "/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed"
common = (
    "{python} " + pkg + "/pkgB_rekey/rekey_gap.py --model-dir {root}/hf_v3 "
    "--pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--vocab-manifest " + data + "/train_fit.jsonl --manifest " + data + "/test_fit.jsonl "
    "--device cuda --path-map /root/upb-remote=" + remote + "/upb-remote"
)
q = json.loads(qp.read_text())
ids = {j["id"] for j in q}
def add(i, command, deps, result, hypothesis, gate):
    if i not in ids:
        q.append({"id": i, "status": "PENDING", "command": command, "depends": deps,
                  "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"] if deps else [],
                  "timeout_s": 14400, "result_file": result, "hypothesis": hypothesis,
                  "package": "deepseek-experiments-v2", "scientific_gate": gate})
add("DS0-deepseek-device-check", (
    "{python} " + pkg + "/bin/device_check.py --model-dir {root}/hf_v3 "
    "--pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--device cuda --out {run_dir}/device_report.json"),
    ["E05-fable-p1-free-running-mixed-pilot"], "{run_dir}/device_report.json",
    "DeepSeek corrected package actual-device preflight", "Must exit 0 and report PASS before B1 retry.")
add("DS1-deepseek-b1-smoke-v2", common + " --rows 4 --batch-size 4 --out {run_dir}",
    ["DS0-deepseek-device-check"], "{run_dir}/results.json",
    "DeepSeek B1 corrected 4-row CUDA smoke", "Implementation gate only; no scientific interpretation.")
add("DS2-deepseek-b1-full-v2", common + " --rows 64 --batch-size 8 --out {run_dir}",
    ["DS1-deepseek-b1-smoke-v2"], "{run_dir}/results.json",
    "DeepSeek B1 limited two-language DoReCo re-key gap", "Only interpret after table-copy and token-contract checks pass.")
qp.write_text(json.dumps(q, indent=2, ensure_ascii=False) + "\n")
print("queued DS0/DS1/DS2")

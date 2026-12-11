#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

qp = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
run = remote + "/worker-runtime/dgx2/runs/E03-fable-p1-A-mixed-doreco-20261130T145335Z"
cmd = (
    "{python} " + remote + "/worker-runtime/shared/fable-experiments-v2/bin/generate_free_running.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--phoneme-root {root} --manifest " + remote + "/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/test_fit.jsonl "
    "--path-map /root/upb-remote=" + remote + "/upb-remote "
    "--contract " + remote + "/worker-runtime/shared/fable_v2_contract_doreco/interface_contract.json "
    "--init-checkpoint " + run + "/step_000000.safetensors --checkpoint " + run + "/step_001000.safetensors "
    "--out {run_dir} --limit 48 --seed 11 --seed 29"
)
q = json.loads(qp.read_text())
i = "E05-fable-p1-free-running-mixed-pilot"
if i not in {j["id"] for j in q}:
    q.append({"id": i, "status": "PENDING", "command": cmd,
              "depends": ["E04-fable-p1-A-compact-doreco"],
              "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
              "timeout_s": 14400, "result_file": "{run_dir}/results.json",
              "hypothesis": "P1 mixed interface free-running pilot with matched base/init/student retention conditions",
              "package": "fable-experiments-v2/generate_free_running",
              "scientific_gate": "Duration/EOS/voice stability only until independent acoustic recognition and listening pass."})
qp.write_text(json.dumps(q, indent=2, ensure_ascii=False) + "\n")
print("queued", i)

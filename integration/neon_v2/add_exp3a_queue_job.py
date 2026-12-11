#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

qp = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
cmd = (
    "{python} " + remote + "/worker-runtime/shared/neon-experiments-v2/bin/run_velocity_cfg_factorial.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/mynah-s2s/third_party/xproj/pocket-tts "
    "--phoneme-root {root} "
    "--voice alba_casual " + remote + "/upb-remote/voices/alba-mackenna/casual.wav "
    "--voice alba_announcer " + remote + "/upb-remote/voices/alba-mackenna/announcer.wav "
    "--contrasts es_rhotic,cs_r_caron,it_gemination,stop_voicing --max-cases 4 "
    "--seed 11 --seed 29 --contrastive-steps 2 --out {run_dir} --device cuda"
)
q = json.loads(qp.read_text())
i = "G01-neon-exp3a-velocity-cfg-alba-pilot"
if i not in {j["id"] for j in q}:
    q.append({"id": i, "status": "PENDING", "command": cmd, "depends": [],
              "allow_dependency_status": [], "timeout_s": 14400,
              "result_file": "{run_dir}/results.json",
              "hypothesis": "Exp3a separates velocity-space guidance and EOS conditioning from stock z-space CFG",
              "package": "neon-experiments-v2/exp3a_velocity_cfg",
              "scientific_gate": "Two Alba prompt variants are not independent speakers; interpret as mechanism diagnostic only."})
qp.write_text(json.dumps(q, indent=2, ensure_ascii=False) + "\n")
print("queued", i)

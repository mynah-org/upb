#!/usr/bin/env python3
"""Append the serialization-only Neon Exp1 retry after B43."""
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
q = json.loads(queue_path.read_text())
job_id = "C08-neon-exp1-contrastive-oracle-serialization-retry"
if job_id not in {x["id"] for x in q}:
    q.append({
        "id": job_id,
        "status": "PENDING",
        "command": (
            "{python} " + remote + "/worker-runtime/shared/neon-experiments/"
            "exp1_contrastive_cfg_and_onpolicy/bin/run_contrastive_cfg_oracle.py "
            "--model-dir {root}/hf_v3 "
            "--pocket-root /home/gabriele/mynah-s2s/third_party/xproj/pocket-tts "
            "--phoneme-root {root} "
            "--voice alba " + remote + "/upb-remote/voices/alba-mackenna/casual.wav "
            "--voice announcer " + remote + "/upb-remote/voices/alba-mackenna/announcer.wav "
            "--contrasts es_rhotic,cs_r_caron,it_gemination,stop_voicing "
            "--splits train,heldout --gammas=-0.75,0.0,0.5,1.0,1.5 "
            "--random-dir-gamma 1.0 --eos-source pos_cfg "
            "--seed 11 --seed 29 --max-frames 375 --device cuda --out {run_dir}"
        ),
        "depends": ["B43-fable-p1-stage-a-mixed"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 14400,
        "result_file": "{run_dir}/results.json",
        "hypothesis": "Neon Exp1A serialization retry; same controls as C01",
        "package": "neon-experiments/exp1_contrastive_cfg_and_onpolicy",
        "scientific_gate": "C01 had no scientific result; interpret only after results.json and independent checks.",
    })
queue_path.write_text(json.dumps(q, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id)

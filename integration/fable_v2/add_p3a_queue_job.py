#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

qp = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
cmd = (
    "{python} " + remote + "/worker-runtime/shared/fable-experiments-v2/bin/tf_counterfactual.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/mynah-s2s/third_party/xproj/pocket-tts "
    "--manifest " + remote + "/worker-runtime/shared/fable_p5_doreco_all/all_fit.jsonl "
    "--path-map /root/upb-remote=" + remote + "/upb-remote "
    "--contrasts " + remote + "/worker-runtime/shared/fable_p5_doreco_all/contrasts.json "
    "--out {run_dir}/results.json --max-items 8 --window 6 --draws 8 --max-seconds 20 "
    "--prompt-seconds 5 --seed 20261201 --device cuda"
)
q = json.loads(qp.read_text())
i = "F01-fable-p3a-tf-counterfactual-doreco"
if i not in {j["id"] for j in q}:
    q.append({"id":i,"status":"PENDING","command":cmd,"depends":[],"allow_dependency_status":[],
              "timeout_s":14400,"result_file":"{run_dir}/results.json",
              "hypothesis":"Fable P3a teacher-forced symbol accessibility on verified DoReCo speakers",
              "package":"fable-experiments-v2/P3a",
              "scientific_gate":"Real-speech teacher-forced diagnostic; control contrast must be positive/local before interpreting target contrasts."})
qp.write_text(json.dumps(q,indent=2,ensure_ascii=False)+"\n")
print("queued",i)

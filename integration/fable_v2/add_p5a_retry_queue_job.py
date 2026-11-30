#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

qp = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
fx = f"{remote}/worker-runtime/shared/fable-experiments-v2"
data = f"{remote}/worker-runtime/shared/fable_p5_doreco_all/all_fit.jsonl"
cmd = lambda out, rows, per: (
    "{python} " + fx + "/p5_composition/layer_probe.py "
    "--model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--manifest " + data + " --path-map /root/upb-remote=" + remote + "/upb-remote "
    "--out " + out + f" --mode original --max-rows {rows} --max-per-type {per} "
    "--min-per-type 5 --batch-size 8 --prompt-seconds 3 --device cuda"
)
q = json.loads(qp.read_text())
ids = {j["id"] for j in q}
for j in q:
    if j.get("id") == "D04-fable-p5a-layer-probe-doreco-all-speakers" and j.get("status") == "PENDING":
        j["status"] = "SKIPPED"
        j["skip_reason"] = "superseded after wrapper passed directory to file-valued --out"
def add(i, rows, per, deps):
    if i not in ids:
        q.append({"id":i,"status":"PENDING","command":cmd("{run_dir}/probe.json",rows,per),
                  "depends":deps,"allow_dependency_status":["COMPLETE","INCONCLUSIVE"] if deps else [],
                  "timeout_s":14400,"result_file":"{run_dir}/probe.json",
                  "hypothesis":"Fable P5a layerwise phonetic structure probe; teacher-forced diagnostic only",
                  "package":"fable-experiments-v2/p5_composition",
                  "scientific_gate":"Four-speaker DoReCo pilot; shuffled control and data coverage required."})
add("D05-fable-p5a-layer-probe-device-smoke-outputfix",160,8,[])
add("D06-fable-p5a-layer-probe-doreco-outputfix",598,20,["D05-fable-p5a-layer-probe-device-smoke-outputfix"])
qp.write_text(json.dumps(q,indent=2,ensure_ascii=False)+"\n")
print("queued D05/D06")

#!/usr/bin/env python3
"""Queue the corrected Fable P1 dry run and matched table-only arms."""
from __future__ import annotations

import json
import sys
from pathlib import Path

qp = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
fx = f"{remote}/worker-runtime/shared/fable-experiments-v2"
contract = f"{remote}/worker-runtime/shared/fable_v2_contract_doreco/interface_contract.json"
train = f"{remote}/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/train_fit.jsonl"
dev = f"{remote}/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/test_fit.jsonl"
common = (
    "{python} " + fx + "/bin/train_interface.py --model-dir {root}/hf_v3 "
    "--pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
    "--contract " + contract + " --train-manifest " + train + " --dev-manifest " + dev + " "
    "--path-map /root/upb-remote=" + remote + "/upb-remote --embedding pretrained "
    "--batch-size 8 --train-limit 290 --dev-limit 308 --min-train-rows 64 "
    "--max-seconds 20 --prompt-seconds 5 --device cuda"
)
q = json.loads(qp.read_text())
ids = {j["id"] for j in q}
def add(i, cmd, deps, hypothesis):
    if i not in ids:
        q.append({"id":i,"status":"PENDING","command":cmd,"depends":deps,
                  "allow_dependency_status":["COMPLETE","INCONCLUSIVE"] if deps else [],
                  "timeout_s":14400,"result_file":"{run_dir}/progress.jsonl",
                  "hypothesis":hypothesis,"package":"fable-experiments-v2/P1",
                  "scientific_gate":"Teacher-forced migration only until independent free-running decoder evaluation."})
dry = common + " --out {run_dir} --arm P1_dry --p-compact 0.5 --steps 2 --dry-run"
add("E01-fable-p1-dry-run-doreco", dry, [], "P1 actual-model contract, parity, masks and gradient-path smoke")
for arm, p in (("control", "0.0"), ("mixed", "0.5"), ("compact", "1.0")):
    cmd = common + f" --out {{run_dir}} --arm P1_A_{arm} --p-compact {p} --steps 1000"
    add(f"E0{2 + (0 if arm == 'control' else 1 if arm == 'mixed' else 2)}-fable-p1-A-{arm}-doreco",
        cmd, ["E01-fable-p1-dry-run-doreco"], f"P1 Stage A {arm}: pretrained-row interface migration")
qp.write_text(json.dumps(q, indent=2, ensure_ascii=False) + "\n")
print("queued", [x["id"] for x in q[-4:]])

#!/usr/bin/env python3
"""C2 shootout arms (SHOOTOUT_PREREG): matched 500-step continuations of
D3A3000-EMA on the N28C2POOL labeled pools. A0 = pilot-identical opts with
C2 weights 0; A1 = identical + progress/ending weights 1.0. run.sh train
(gate stage C2PROG11; R2 after GUIDED10 refusal). usage (worker): -> verified JSON.
Stored command form: {run_dir} single, literal braces doubled.
"""
import json, sys
sys.path.insert(0, "/home/gabriele/upb")
from experiments.nc1.clone_guard import verify_entry_before_queue
CK = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
ENC = "/home/gabriele/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/upbn/encoder.py"
POOL = "/home/gabriele/upb-runtime/exp/nc1/N28C2POOL"

def entry(eid, arm, pw):
    cmd = ("UPB_GATE_STAGE=C2PROG11 UPB_REPLAY_MANIFEST=" + POOL + "/replay_labeled.jsonl "
           "UPB_DONOR_MANIFEST=" + POOL + "/donor_labeled.jsonl "
           "UPB_DONOR_DEV_MANIFEST=/home/gabriele/upb-runtime/staging-step4/ar_donor/dev.jsonl "
           "UPB_DONOR_LANGUAGE=ar UPB_DONOR_RECEIPT=" + POOL + "/donor_receipt.json "
           "UPB_STAGE_ESTIMATE_H=0.3 bash /home/gabriele/upb/experiments/nc1/run.sh train __RUN_DIR__/results.json "
           + arm + " " + CK + " --scope joint --replay-languages en,it,hi,xh,yo,sw,cs,de,es,pt "
           "--max-donor-rows 100000 --max-replay-rows 4000 --donor-share 0.25 --flow-batch-multiplier 4 "
           "--seed 23 --twin-weight 0 --parent-weights ema --anchor-vel-weight 1.0 --anchor-vel-null-prob 0.0 "
           "--anchor-eos-weight 0.01 --anchor-z-weight 0 --steps 500 --save-every 250,500 "
           "--no-initial-save --allow-existing-language --eos-weight 0.1 "
           "--progress-weight " + pw + " --ending-weight " + pw)
    cmd = cmd.replace("{", "{{").replace("}", "}}").replace("__RUN_DIR__", "{run_dir}")
    return {"id": eid, "command": cmd, "pass_statuses": ["COMPLETE"],
            "result_file": "{run_dir}/results.json", "timeout_s": 7200,
            "hypothesis": "C2 shootout arm " + arm + ": matched 500-step D3A3000-EMA continuation on labeled D1-clean pools",
            "status": "PENDING"}

out = []
for eid, arm, pw in (("SA-N28-C2A0-S23-R3", "N28C2A0-S23", "0.0"), ("SA-N28-C2A1-S23-R3", "N28C2A1-S23", "1.0")):
    e = entry(eid, arm, pw)
    assert "{run_dir}" in e["command"] and "{{run_dir}}" not in e["command"]
    verify_entry_before_queue(e, CK, bundle_encoder_path=ENC, repo_dir="/home/gabriele/upb", home="/home/gabriele")
    print("verified", eid, file=sys.stderr)
    out.append(e)
print(json.dumps(out))

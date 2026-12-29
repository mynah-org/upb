#!/usr/bin/env python3
"""C2 ONE-entry smoke (6 steps) via run.sh smoke step: pilot-identical opts plus
--progress-weight 1 --ending-weight 1 on the N28C2POOL labeled manifests.
Queue ONLY after pool_receipt.json coverage is verified.
usage (worker): python3 build_c2smoke_entry.py -> verified JSON on stdout.
Stored command form: {run_dir} single, literal braces doubled (worker format pass).
"""
import json, sys
sys.path.insert(0, "/home/gabriele/upb")
from experiments.nc1.clone_guard import verify_entry_before_queue
CK = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
ENC = "/home/gabriele/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/upbn/encoder.py"
POOL = "/home/gabriele/upb-runtime/exp/nc1/N28C2POOL"
cmd = ("UPB_REPLAY_MANIFEST=" + POOL + "/replay_labeled.jsonl "
       "UPB_DONOR_MANIFEST=" + POOL + "/donor_labeled.jsonl "
       "UPB_DONOR_DEV_MANIFEST=/home/gabriele/upb-runtime/staging-step4/ar_donor/dev.jsonl "
       "UPB_DONOR_LANGUAGE=ar "
       "UPB_DONOR_RECEIPT=/home/gabriele/upb-runtime/staging-step4/ar_donor/R1.receipt.json "
       "UPB_STAGE_ESTIMATE_H=0.1 bash /home/gabriele/upb/experiments/nc1/run.sh smoke __RUN_DIR__/results.json "
       "N28C2SMK " + CK + " --scope joint --replay-languages en,it,hi,xh,yo,sw,cs,de,es,pt "
       "--max-donor-rows 100000 --max-replay-rows 4000 --donor-share 0.25 --flow-batch-multiplier 4 "
       "--seed 23 --twin-weight 0 --parent-weights ema --anchor-vel-weight 1.0 --anchor-vel-null-prob 0.0 "
       "--anchor-eos-weight 0.01 --anchor-z-weight 0 --save-every 6 --no-initial-save "
       "--allow-existing-language --eos-weight 0.1 --progress-weight 1.0 --ending-weight 1.0")
cmd = cmd.replace("{", "{{").replace("}", "}}").replace("__RUN_DIR__", "{run_dir}")
e = {"id": "SA-N28-C2SMK-S1", "command": cmd, "pass_statuses": ["COMPLETE"],
     "result_file": "{run_dir}/results.json", "timeout_s": 1800,
     "hypothesis": "C2 smoke: 6-step run.sh smoke with progress/ending heads on labeled D1-clean pools; telemetry must show progress_frames>0 and checkpoint_000006 must carry progress_heads",
     "status": "PENDING"}
assert "{run_dir}" in e["command"] and "{{run_dir}}" not in e["command"]
verify_entry_before_queue(e, CK, bundle_encoder_path=ENC, repo_dir="/home/gabriele/upb", home="/home/gabriele")
print("verified", e["id"], file=sys.stderr)
print(json.dumps([e]))

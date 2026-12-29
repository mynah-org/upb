#!/usr/bin/env python3
"""C2 AUC diagnostic capture: s0gate3 fork (records z_cond per frame) on the
A1 checkpoint over the 94-item battery panel, seed 11. Heads are applied
offline to z_cond; generation itself is the unmodified serving loop.
usage (worker): python3 build_c2cap_entry.py -> verified JSON on stdout.
"""
import json, subprocess, sys
sys.path.insert(0, "/home/gabriele/upb")
from experiments.nc1.clone_guard import verify_entry_before_queue
# A1 was trained with encoder 0c97d8cf; the pinned bundle for rev f00b87db carries exactly it.
REV_FULL = subprocess.run(["git", "-C", "/home/gabriele/upb", "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
EVAL = "/home/gabriele/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_f00b87dbce4eadb6e30882d3df04890318ae47ec/eval_upb_native.py"
CK = "/home/gabriele/upb-runtime/exp/nc1/N28C2A1-S23/train/checkpoint_000500.pt"
ENC = "/home/gabriele/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_f00b87dbce4eadb6e30882d3df04890318ae47ec/upbn/encoder.py"
out = "/home/gabriele/upb-runtime/exp/nc1/N28C2CAP"
cmd = (f"HF_HOME=$HOME/upb-runtime/hf-cache /home/gabriele/mynah-s2s/.venv-v2/bin/python "
       f"/home/gabriele/upb-runtime/staging-night28/s0gate3_gen.py {EVAL} {out}/diag "
       f"--checkpoint {CK} --model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
       f"--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
       f"--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
       f"--cpe-root $HOME/upb/runtime/cpe "
       f"--manifest /home/gabriele/upb-runtime/staging-night28/man_batt94.jsonl --out {out}/ev "
       f"--cfg 2 --seed 11 --lang-mode true --unknown-language null --weights ema "
       f"--min-seconds 0 --max-seconds 30 --max-frames 375 --eos-threshold -1.0 --eos-countdown 1 "
       f"> __RUN_DIR__/gen.log 2>&1; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
       f"json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)' "
       f"__RUN_DIR__/gen.log $rc __RUN_DIR__/results.json; exit $rc")
cmd = cmd.replace("{", "{{").replace("}", "}}").replace("__RUN_DIR__", "{run_dir}")
e = {"id": "SA-N28-C2CAP-S12", "command": cmd, "pass_statuses": ["COMPLETE"],
     "result_file": "{run_dir}/results.json", "timeout_s": 3600,
     "hypothesis": "C2 kill-(i) diagnostic: capture z_cond trajectories of A1 on battery94 seed11 for offline free-running progress AUC vs clock",
     "status": "PENDING"}
assert "{run_dir}" in e["command"] and "{{run_dir}}" not in e["command"]
verify_entry_before_queue(e, CK, bundle_encoder_path=ENC, repo_dir="/home/gabriele/upb", home="/home/gabriele")
print("verified", e["id"], file=sys.stderr)
print(json.dumps([e]))

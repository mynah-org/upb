#!/usr/bin/env python3
"""S0 gate (iii) entries: SDPA vs eager-attention fork on 3 items, seed 11.
usage (worker): python3 build_gate3_entries.py -> verified JSON stdout."""
import json, sys
sys.path.insert(0, "/home/gabriele/upb")
from experiments.nc1.clone_guard import verify_entry_before_queue
EVAL = "$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py"
CK = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
ENC = "/home/gabriele/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/upbn/encoder.py"
def entry(eid, tag, eager):
    out = f"/home/gabriele/upb-runtime/exp/nc1/N28GATE3/{tag}"
    cmd = (f"HF_HOME=$HOME/upb-runtime/hf-cache UPB_ATTN_EAGER={eager} /home/gabriele/mynah-s2s/.venv-v2/bin/python "
           f"/home/gabriele/upb-runtime/staging-night28/s0gate3_gen.py {EVAL} {out}/diag "
           f"--checkpoint {CK} --model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
           f"--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
           f"--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
           f"--cpe-root $HOME/upb/runtime/cpe "
           f"--manifest /home/gabriele/upb-runtime/staging-night28/man_gate3.jsonl --out {out}/ev "
           f"--cfg 2 --seed 11 --lang-mode true --unknown-language null --weights ema "
           f"--min-seconds 0 --max-seconds 30 --max-frames 375 --eos-threshold -1.0 --eos-countdown 1 "
           f"> __RUN_DIR__/gen.log 2>&1; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
           f"json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)' "
           f"__RUN_DIR__/gen.log $rc __RUN_DIR__/results.json; exit $rc")
    cmd = cmd.replace("{", "{{").replace("}", "}}").replace("__RUN_DIR__", "{run_dir}")
    return {"id": eid, "command": cmd, "pass_statuses": ["COMPLETE"],
            "result_file": "{run_dir}/results.json", "timeout_s": 1800,
            "hypothesis": "S0 gate (iii) in-situ: SDPA vs eager softmax attention fidelity on 3 items",
            "status": "PENDING"}
out = []
for eid, tag, eager in (("SA-N28-GATE3SDPA2", "sdpa", 0), ("SA-N28-GATE3EAGER2", "eager", 1)):
    e = entry(eid, tag, eager)
    assert "{run_dir}" in e["command"] and "{{run_dir}}" not in e["command"]
    verify_entry_before_queue(e, CK, bundle_encoder_path=ENC, repo_dir="/home/gabriele/upb", home="/home/gabriele")
    print("verified", eid, file=sys.stderr)
    out.append(e)
print(json.dumps(out))

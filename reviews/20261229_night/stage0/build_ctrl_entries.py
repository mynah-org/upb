#!/usr/bin/env python3
"""Build Track-A controller smoke entries (OFF parity / ON controller).

The standalone worker string-formats the stored command ({run_dir}), so
literal braces in the embedded python -c must be doubled in the stored form.
Built with a placeholder to avoid f-string brace collapse (the 2026-12-29
CTRL6OFF WORKER_EXCEPTION KeyError '"status"' was exactly that).
usage (worker): python3 build_ctrl_entries.py  -> JSON on stdout (verified)
"""
import json, sys
sys.path.insert(0, "/home/gabriele/upb")
from experiments.nc1.clone_guard import verify_entry_before_queue
EVAL = "$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py"
CK = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
ENC = "/home/gabriele/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/upbn/encoder.py"
def entry(eid, tag, ctrl):
    out = f"/home/gabriele/upb-runtime/exp/nc1/N28CTRL/{tag}"
    cmd = (f"HF_HOME=$HOME/upb-runtime/hf-cache UPB_CTRL={ctrl} /home/gabriele/mynah-s2s/.venv-v2/bin/python "
           f"/home/gabriele/upb-runtime/staging-night28/controller_gen.py {EVAL} {out}/diag "
           f"--checkpoint {CK} --model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
           f"--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
           f"--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
           f"--cpe-root $HOME/upb/runtime/cpe "
           f"--manifest /home/gabriele/upb-runtime/staging-night28/man_ctrl6.jsonl --out {out}/ev "
           f"--cfg 2 --seed 11 --lang-mode true --unknown-language null --weights ema "
           f"--min-seconds 0 --max-seconds 30 --max-frames 375 --eos-threshold -1.0 --eos-countdown 1 "
           f"> __RUN_DIR__/gen.log 2>&1; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
           f"json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)' "
           f"__RUN_DIR__/gen.log $rc __RUN_DIR__/results.json; exit $rc")
    # stored form: literal braces doubled for the worker's format pass; placeholder -> {{run_dir}}
    cmd = cmd.replace("{", "{{").replace("}", "}}").replace("__RUN_DIR__", "{run_dir}")
    return {"id": eid, "command": cmd, "pass_statuses": ["COMPLETE"],
            "result_file": "{run_dir}/results.json", "timeout_s": 1800,
            "hypothesis": "Track A controller smoke (6 items): OFF=parity vs factorial baseline; ON=silence-hangover stop",
            "status": "PENDING"}
out = []
for eid, tag, ctrl in (("SA-N28-CTRL6OFF-D", "off", 0), ("SA-N28-CTRL6ON-D", "on", 1)):
    e = entry(eid, tag, ctrl)
    assert "__RUN_DIR__" not in e["command"] and "{run_dir}" in e["command"] and "{{run_dir}}" not in e["command"]
    verify_entry_before_queue(e, CK, bundle_encoder_path=ENC, repo_dir="/home/gabriele/upb", home="/home/gabriele")
    print("verified", eid, file=sys.stderr)
    out.append(e)
print(json.dumps(out))

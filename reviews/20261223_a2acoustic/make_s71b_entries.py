#!/usr/bin/env python3
"""Queue entries for sec.71b EOS identifiability cells (dgx1 only).

Points at the staging copy of tf_eos.py (with trunc/rate-slow kinds) so the
deployed tree is not modified while the sec.71 chain is running; the staged
file hash is recorded in STATE/receipt and becomes the deployed revision
after the sec.71 chain completes. Braces doubled for worker interpolate.
usage: make_s71b_entries.py STAGED_TF_EOS_PATH
"""
import hashlib
import json
import sys

SCRIPT = sys.argv[1]
EVAL = ("$HOME/upb-runtime/pinned/"
        "eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/"
        "eval_upb_native.py")
CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
COMMON = ("HF_HOME=$HOME/upb-runtime/hf-cache "
          "/home/gabriele/mynah-s2s/.venv-v2/bin/python " + SCRIPT + " " + EVAL + " "
          "--checkpoint " + CKPT + " "
          "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
          "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
          "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
          "--cpe-root $HOME/upb/runtime/cpe ")
TAIL = (" > {run_dir}/gen.log 2>&1; rc=$?; "
        "python3 -c 'import json,sys; r=int(sys.argv[2]); "
        "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
        "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json; exit $rc")

PANELS = {
    "pv": ("$HOME/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl",
           "/home/gabriele/upb-runtime/exp/nc1/TFEOS-S66/items_gt_pv.jsonl"),
    "pt": ("$HOME/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl",
           "/home/gabriele/upb-runtime/exp/nc1/TFEOS-S66/items_gt_pt.jsonl"),
}
CELLS = [  # (cell suffix, kind, frames)
    ("pvtrunc", "trunc", 25),
    ("pttrunc", "trunc", 25),
    ("pvslow", "rate-slow", 0),
    ("ptslow", "rate-slow", 0),
]
BASE = "/home/gabriele/upb-runtime/exp/nc1/TFEOS-S71B/D3A3000"
entries = []
for cell, kind, frames in CELLS:
    panel = "pv" if cell.startswith("pv") else "pt"
    man, items = PANELS[panel]
    out = f"{BASE}/{cell}"
    cmd = (COMMON +
           f"--manifest {man} --out {out}/ev --tf-out {out}/tf --items {items} "
           f"--stretch-kind {kind} --stretch-frames {frames} "
           "--cfg 2 --seed 11 --lang-mode true --unknown-language null --weights ema "
           "--min-seconds 0 --max-seconds 30 --max-frames 375 "
           "--eos-threshold 1000000000 --eos-countdown 1" + TAIL)
    entries.append({
        "id": f"SA-E1-DGX-TFEOS-S71B-D3A3000-{cell}",
        "status": "PENDING",
        "command": cmd,
        "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"],
        "timeout_s": 3600,
        "depends": [],
        "expect": {"version": 1, "stages": [{"name": "tf", "nonempty": [f"{out}/tf/TF_RECEIPT.json"]}]},
    })
print(hashlib.sha256(open("experiments/r9/next/tf_eos.py", "rb").read()).hexdigest(),
      "local tf_eos sha256", file=sys.stderr)
print(json.dumps(entries, indent=1))

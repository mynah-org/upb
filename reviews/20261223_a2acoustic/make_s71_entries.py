#!/usr/bin/env python3
"""Generate standalone queue entries for sec.71 EOS follow-up (dgx1 only).

Mirrors the S66 TFEOS entry shape exactly (same evaluator pin, checkpoint,
flags); only stretch kind/frames, panel manifest/items and out dirs change.
Plus the pv11 free-run dump of D3A3000 (eos_dump, fresh out dir).
Writes entries JSON to stdout.
"""
import json

EVAL = ("$HOME/upb-runtime/pinned/"
        "eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/"
        "eval_upb_native.py")
CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
COMMON = ("HF_HOME=$HOME/upb-runtime/hf-cache "
          "/home/gabriele/mynah-s2s/.venv-v2/bin/python "
          "$HOME/upb/experiments/r9/next/tf_eos.py " + EVAL + " "
          "--checkpoint " + CKPT + " "
          "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
          "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
          "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
          "--cpe-root $HOME/upb/runtime/cpe ")
# NOTE: braces doubled — queue_worker.interpolate() treats {...} as a
# placeholder (KeyError: '"status"' otherwise; S66 entries use {{...}}).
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
CELLS = [  # (cell suffix, stretch kind, frames)
    ("pvdeleteabs", "delete-abs", 0),
    ("ptdeleteabs", "delete-abs", 0),
    ("pvfreeze50", "freeze", 50),
    ("ptfreeze50", "freeze", 50),
    ("pvftrunc50", "freeze-trunc", 50),
    ("ptftrunc50", "freeze-trunc", 50),
]
BASE = "/home/gabriele/upb-runtime/exp/nc1/TFEOS-S71/D3A3000"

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
        "id": f"SA-E1-DGX-TFEOS-S71-D3A3000-{cell}",
        "status": "PENDING",
        "command": cmd,
        "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"],
        "timeout_s": 3600,
        "depends": [],
        "expect": {"version": 1, "stages": [{"name": "tf", "nonempty": [f"{out}/tf/TF_RECEIPT.json"]}]},
    })

DUMP_OUT = "/home/gabriele/upb-runtime/exp/nc1/EOSDUMP-S71-D3A3000/pv11"
dump_cmd = ("HF_HOME=$HOME/upb-runtime/hf-cache "
            "/home/gabriele/mynah-s2s/.venv-v2/bin/python "
            "$HOME/upb/experiments/r9/next/eos_dump.py " + EVAL + " "
            "--checkpoint " + CKPT + " "
            "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
            "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
            "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
            "--cpe-root $HOME/upb/runtime/cpe "
            "--manifest $HOME/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl "
            f"--out {DUMP_OUT} "
            "--cfg 2 --seed 11 --lang-mode true --unknown-language null --weights ema "
            "--min-seconds 0 --max-seconds 30 --eos-threshold 1000000000" + TAIL)
entries.append({
    "id": "SA-E1-DGX-EOSDUMP-S71-D3A3000-pv11",
    "status": "PENDING",
    "command": dump_cmd,
    "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"],
    "timeout_s": 3600,
    "depends": [],
    "expect": {"version": 1, "stages": [{"name": "dump", "nonempty": [f"{DUMP_OUT}/eos_dump.json"]}]},
})

print(json.dumps(entries, indent=1))

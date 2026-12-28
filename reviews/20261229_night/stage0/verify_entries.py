#!/usr/bin/env python3
"""Worker-side clone_guard verification of generated N28 entries before qadd.
usage: verify_entries.py ENTRIES.json  (run on dgx1 via cpu.sh)"""
import json
import sys

sys.path.insert(0, "/home/gabriele/upb")
from experiments.nc1.clone_guard import verify_entry_before_queue

entries = json.load(open(sys.argv[1]))
CKPT = {
    "SA-N28-BATT-D3A3K": "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt",
    "SA-N28-BATT-D3BAR-EMA": "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt",
}
bad = 0
for e in entries:
    try:
        r = verify_entry_before_queue(e, CKPT[e["id"]], home="/home/gabriele",
                                      repo_dir="/home/gabriele/upb")
        print("VERIFIED", e["id"], json.dumps(r)[:200])
    except Exception as exc:  # noqa: BLE001 - report every failure, refuse queueing
        bad += 1
        print("REFUSED", e["id"], type(exc).__name__, str(exc)[:500])
sys.exit(1 if bad else 0)

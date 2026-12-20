#!/usr/bin/env python3
"""Build the Q5 gradient-probe queue entry for dgx2. Usage: build_probe_entry.py OUT.json"""
import json
import sys
from pathlib import Path

snippet = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)
cmd = (
    "UPB_STAGE_ESTIMATE_H=0.2 /home/gabriele/mynah-s2s/.venv-v2/bin/python "
    "$HOME/upb/upbn/grad_probe3.py"
    " --parent $HOME/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"
    " --parent-weights ema"
    " --model-dir $HOME/upb-runtime/foundation/english24l"
    " --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
    " --donor-manifest $HOME/upb-runtime/staging-step4/ar_donor/R1.jsonl --donor-language ar"
    " --replay-manifest $HOME/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl --pt-language pt"
    " --out $HOME/upb-runtime/exp/nc1/GRADPROBE3-TRIM25P --draws 32 --batch-size 8 --rows 400"
    f" > {{run_dir}}/gen.log 2>&1; rc=$?; {snippet}"
)
entry = {
    "id": "SA-E1-DGX2-GRADPROBE3-TRIM25P",
    "command": cmd,
    "status": "PENDING",
    "depends": [],
    "pass_statuses": ["COMPLETE"],
    "expect": {"version": 1, "stages": [
        {"name": "results", "nonempty": [
            "/home/gabriele/upb-runtime/exp/nc1/GRADPROBE3-TRIM25P/results.json"]}]},
}
Path(sys.argv[1]).write_text(json.dumps([entry], indent=1) + "\n")
print("built probe entry:", entry["id"])

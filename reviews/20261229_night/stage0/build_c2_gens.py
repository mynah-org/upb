#!/usr/bin/env python3
"""Preserve-battery generation entries for the C2 shootout arms (clone of
build_pilot_gens.py pattern). Queue only after both arms PASS and the
checkpoint_000500 progress_heads key is verified on A1.
usage (worker): python3 build_c2_gens.py /home/gabriele/upb -> verified JSON.
"""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
from experiments.nc1.clone_guard import verify_entry_before_queue  # noqa: E402

HOME = "/home/gabriele"
REV_FULL = subprocess.run(["git", "-C", f"{HOME}/upb", "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
PINNED_ENC = f"{HOME}/upb/upbn/encoder.py"
ARM_MAP = {
    "N28C2A0-S23": ("N28C2A0-S23-EMA", "SA-N28-C2BATTA0-EMA"),
    "N28C2A1-S23": ("N28C2A1-S23-EMA", "SA-N28-C2BATTA1-EMA"),
}
entries = []
for train_arm, (gen_arm, eid) in ARM_MAP.items():
    ck = f"{HOME}/upb-runtime/exp/nc1/{train_arm}/train/checkpoint_000500.pt"
    cmd = (f"UPB_STAGE_ESTIMATE_H=0.3 UPB_GEN_WEIGHTS=ema "
           f"bash {HOME}/upb/experiments/nc1/run.sh preserve {{run_dir}}/results.json "
           f"{gen_arm} {ck} {REV_FULL}")
    e = {"id": eid, "command": cmd, "pass_statuses": ["COMPLETE"],
         "result_file": "{run_dir}/results.json", "timeout_s": 3600,
         "hypothesis": "C2 shootout permanent-battery generation (preserve panel_test8, EMA): paired raw trail/cap readout A1 vs A0",
         "status": "PENDING"}
    verify_entry_before_queue(e, ck, bundle_encoder_path=PINNED_ENC,
                              repo_dir=f"{HOME}/upb", home=HOME)
    entries.append(e)
    print(f"verified {eid}", file=sys.stderr)
print(json.dumps(entries))

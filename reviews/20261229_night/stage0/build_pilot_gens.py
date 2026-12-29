#!/usr/bin/env python3
"""Build preserve-battery generation entries for the M0 pilot arms.

usage (on dgx1, after the three trains complete):
  python3 build_pilot_gens.py UPB_REPO_ROOT
Prints entry JSON to stdout. Each entry is verified with
clone_guard.verify_entry_before_queue against the arm's checkpoint_000500.pt
(training-time bundle encoder from the pinned e58f996 bundle) before printing;
any verification failure aborts with no output (fail closed).
"""
import json, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
from experiments.nc1.clone_guard import verify_entry_before_queue  # noqa: E402

HOME = "/home/gabriele"
import subprocess
# The pilot arms were trained by the deployed checkout itself (GUIDED10/r10), so the
# generation bundle rev is that checkout's HEAD (run_generate.sh materializes the pinned
# bundle from that git rev) and the training-time encoder is its upbn/encoder.py.
# (Written from the e58f996 assumption first; clone_guard refused: D2 bundle mismatch.)
REV_FULL = subprocess.run(["git", "-C", f"{HOME}/upb", "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
PINNED_ENC = f"{HOME}/upb/upbn/encoder.py"
ARM_MAP = {  # pilot train arm -> (gen arm name, queue id)
    "SEQSTEP6C0-S23": ("SEQSTEP6C0-S23-EMA", "SA-N28-BATT6C0-EMA"),
    "SEQSTEP6C2-S23": ("SEQSTEP6C2-S23-EMA", "SA-N28-BATT6C2-EMA"),
    "SEQSTEP6D3-S23": ("SEQSTEP6D3-S23-EMA", "SA-N28-BATT6D3-EMA"),
}
entries = []
for train_arm, (gen_arm, eid) in ARM_MAP.items():
    ck = f"{HOME}/upb-runtime/exp/nc1/{train_arm}/train/checkpoint_000500.pt"
    cmd = (f"UPB_STAGE_ESTIMATE_H=0.3 UPB_GEN_WEIGHTS=ema "
           f"bash {HOME}/upb/experiments/nc1/run.sh preserve {{run_dir}}/results.json "
           f"{gen_arm} {ck} {REV_FULL}")
    e = {"id": eid, "command": cmd, "pass_statuses": ["COMPLETE"],
         "result_file": "{run_dir}/results.json", "timeout_s": 3600,
         "hypothesis": "M0 pilot permanent-battery generation (preserve panel_test8, EMA): paired EOS readout vs C0",
         "status": "PENDING"}
    verify_entry_before_queue(e, ck, bundle_encoder_path=PINNED_ENC,
                              repo_dir=f"{HOME}/upb", home=HOME)
    entries.append(e)
    print(f"verified {eid}", file=sys.stderr)
print(json.dumps(entries))

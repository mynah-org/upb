#!/usr/bin/env python3
"""§58 Stage-2 TRAIN entry DRAFTS (prep only; queue gated on Stage-0 verdict).
Clones the PASS SA-E1-DGX2-SEQSTEP4AR-23-TRAIN shape with arm substitutions:
  A1 pure dose:      SEQSTEP5A1AR-S23, 1000 steps, standard donor R1.
  A2 q-enriched:     SEQSTEP5A2AR-S23, 500 steps, enriched donor slice.
Both from parent SEQSTEP3TRIM25P-S23 (factored, not continuation-stacked).
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
BASE = {
    "command": (
        "UPB_GATE_STAGE=VELDIST8 "
        "UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl "
        "UPB_DONOR_MANIFEST={donor} "
        "UPB_DONOR_DEV_MANIFEST=/home/gabriele/upb-runtime/staging-step4/ar_donor/dev.jsonl "
        "UPB_DONOR_LANGUAGE=ar "
        "UPB_DONOR_RECEIPT={receipt} "
        "UPB_STAGE_ESTIMATE_H={est} "
        "bash /home/gabriele/upb/experiments/nc1/run.sh train {run_dir}/results.json {arm} "
        "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt "
        "--scope joint --replay-languages en,it,hi,xh,yo,sw,cs,de,es,pt "
        "--max-donor-rows 100000 --max-replay-rows 4000 --donor-share 0.25 "
        "--flow-batch-multiplier 4 --seed 23 --twin-weight 0 --parent-weights ema "
        "--steps {steps} --save-every {steps} --no-initial-save "
        "--anchor-vel-weight 1.0 --anchor-vel-null-prob 0.0 --anchor-eos-weight 0.01 --anchor-z-weight 0"
    ),
    "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"],
    "timeout_s": 14400,
    "status": "PENDING",
}

def make(tag, arm, steps, est, gpu_h, donor, receipt):
    cmd = (BASE["command"]
           .replace("{donor}", donor).replace("{receipt}", receipt)
           .replace("{est}", str(est)).replace("{arm}", arm)
           .replace("{steps}", str(steps)))
    return {
        "id": f"SA-E1-DGX2-{tag}-TRAIN", "command": cmd, "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"], "timeout_s": 14400, "gpu_h": gpu_h,
        "expect": {"version": 1, "stages": [
            {"name": "producer", "results": f"/home/gabriele/upb-runtime/exp/nc1/{arm}/train/results.json", "status": "COMPLETE"},
            {"name": "ckpts", "glob": f"/home/gabriele/upb-runtime/exp/nc1/{arm}/train/checkpoint_*.pt", "count": 1}]},
        "status": "PENDING",
    }

R1 = "/home/gabriele/upb-runtime/staging-step4/ar_donor/R1.jsonl"
R1R = "/home/gabriele/upb-runtime/staging-step4/ar_donor/R1.receipt.json"
A2 = "/home/gabriele/upb-runtime/staging-step4/a2/donor_a2_enriched.jsonl"
A2R = "/home/gabriele/upb-runtime/staging-step4/a2/R1a2.receipt.json"
entries = [
    make("SEQSTEP5A1AR-23", "SEQSTEP5A1AR-S23", 1000, 2.6, 1.2, R1, R1R),
    make("SEQSTEP5A2AR-23", "SEQSTEP5A2AR-S23", 500, 1.3, 0.6, A2, A2R),
]
p = HERE / "SEQSTEP5_TRAIN_DRAFTS.json"
p.write_text(json.dumps(entries, indent=1) + "\n")
print("wrote", p, [e["id"] for e in entries])

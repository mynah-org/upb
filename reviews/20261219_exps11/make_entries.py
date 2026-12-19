#!/usr/bin/env python3
"""EXP274 ç|x pair for TRIM25P-S11 lineage on dgx (parent SEQTRIM-S11 vs arm
SEQSTEP3TRIM25P-S11). Clones the PASS R-pair shapes from the dgx2 queue
(SA-E1-DGX2-EXPTRIM{25P}23R-EXP274-GEN/SCORE) with S11 substitutions.
Completes the day-2 NOT-verified item: EXP-scale ç FA on TRIM25P-S11
(only the s23 lineage pair was run; readout reviews/20261219_exptrim25p)."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
WRITER = ("; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,"
          "\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)'")
PANEL = "/home/gabriele/upb-runtime/staging-exp/exp_de274.jsonl"

def pair(tag, arm, ckpt):
    gen_id = f"SA-E1-DGX-{tag}-EXP274-GEN"
    out = f"/home/gabriele/upb-runtime/exp/nc1/{arm}/gen_expde274"
    gen = {
        "id": gen_id,
        "command": (f"UPB_STAGE_ESTIMATE_H=0.3 UPB_EVAL_UPBN_REV=e58f996 UPB_GENERATE_LANGUAGES=de "
                    f"UPB_GEN_WEIGHTS=ema bash $HOME/upb/experiments/nc1/run.sh gen {{run_dir}}/results.json "
                    f"{arm} {ckpt} expde274 {PANEL} e58f996"),
        "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"],
        "timeout_s": 7200,
        "gpu_h": 0.3,
        "expect": {"version": 1, "stages": [
            {"name": "producer", "results": f"{out}/results.json", "status": "COMPLETE"},
            {"name": "provenance", "nonempty": [f"{out}/standalone_provenance.txt"]},
            {"name": "audio", "glob": f"{out}/wav/*.wav", "count": 274}],
            "parent": {"status": ["COMPLETE"]}},
        "status": "PENDING",
    }
    pdir = f"/home/gabriele/upb-runtime/exp/nc1/{arm}/{arm}_preserve"
    score = {
        "id": f"SA-E1-DGX-{tag}-EXP274-SCORE",
        "command": (f"bash $HOME/upb/experiments/nc1/preserve_score.sh {arm}@$HOME/upb-runtime/exp/nc1/{arm}/gen_expde274 "
                    f"> {{run_dir}}/preserve.log 2>&1{WRITER} {{run_dir}}/preserve.log $rc {{run_dir}}/results.json; exit $rc"),
        "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"],
        "allow_dependency_status": ["PASS"],
        "depends": [gen_id],
        "timeout_s": 3600,
        "gpu_h": 0.0,
        "expect": {"version": 1, "stages": [
            {"name": "scored", "nonempty": [f"{pdir}/recognition.json", f"{pdir}/recognition_input.json",
                                            f"{pdir}/recognition.complete", f"{pdir}/source_hashes.sha256"]}],
            "parent": {"status": ["COMPLETE"]}},
        "status": "PENDING",
    }
    return [gen, score]

entries = (pair("EXPTRIM11R", "EXPTRIM-S11R-EMA", "/home/gabriele/upb-runtime/exp/nc1/SEQTRIM-S11/train/checkpoint_000500.pt")
           + pair("EXPTRIM25P11R", "EXPTRIM25P-S11R-EMA", "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S11/train/checkpoint_000500.pt"))
out = HERE / "EXPS11_ENTRIES_20261219.json"
out.write_text(json.dumps(entries, indent=1) + "\n")
print("wrote", out, "entries", len(entries), "charge", sum(e["gpu_h"] for e in entries))
for e in entries: print(e["id"], e["gpu_h"], e.get("depends"))

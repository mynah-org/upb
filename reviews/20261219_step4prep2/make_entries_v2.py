#!/usr/bin/env python3
"""Build SEQSTEP4AR entries v2 = v1 draft (13 entries, byte-cloned) + PV47 pair.

PV47 pair clones the measured T25PV47 precedent entries in the dgx2 queue
(SA-E1-DGX-T25PV47-S23-GEN/SCORE, PASS 2026-12-19): direct run_generate.sh on
panel_test8 with appended --seed 47 (records seeds 11+47, 188 wavs), then
preserve_score.sh. Substitutions: arm/out paths for SEQSTEP4AR-S23PV47-EMA,
checkpoint = the future step-4 checkpoint, depends=[TRAIN] added (v1
deviation (a) precedent: checkpoint produced by its own TRAIN entry).
Closes reviews/20261219_step4entries/REPORT.md section 4.2 gap 1 so the
SUPERVISED_TRACK section-56 joint caps gate (pooled <=5/180 AND each-seed
<=3/60 over gen seeds 11/29/47) is measurable. Gap 2 (contrast probes) is
closed by design in REPORT.md (post-hoc CPU leg on dgx), not by entries.
"""
import copy
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
V1 = HERE.parent / "20261219_step4entries" / "SEQSTEP4AR_ENTRIES_DRAFT_20261219.json"
OUT = HERE / "SEQSTEP4AR_ENTRIES_V2_20261219.json"

WRITER = ("; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,"
          "\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)'")

GEN_OUT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP4AR-S23PV47-EMA/gen_pv8"
CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP4AR-S23/train/checkpoint_000500.pt"
PANEL = "/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
ARM = "SEQSTEP4AR-S23PV47-EMA"
TRAIN_ID = "SA-E1-DGX2-SEQSTEP4AR-23-TRAIN"
GEN_ID = "SA-E1-DGX2-SEQSTEP4AR-23-PV47-GEN"
SCORE_ID = "SA-E1-DGX2-SEQSTEP4AR-23-PV47-SCORE"

pv47_gen = {
    "id": GEN_ID,
    "command": (
        "UPB_STAGE_ESTIMATE_H=0.15 UPB_EVAL_UPBN_REV=e58f996 "
        f"bash $HOME/upb/standalone/run_generate.sh {GEN_OUT} {CKPT} {PANEL} 2 "
        "--weights ema --languages cs,en,hi,it,rw,sw,xh,yo --per-language 12 "
        "--min-seconds 1.5 --max-seconds 14 --seed 47 "
        f"> {{run_dir}}/gen.log 2>&1{WRITER} {{run_dir}}/gen.log $rc "
        "{run_dir}/results.json; exit $rc"
    ),
    "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"],
    "depends": [TRAIN_ID],
    "timeout_s": 7200,
    "gpu_h": 0.15,
    "expect": {
        "version": 1,
        "stages": [
            {"name": "producer", "results": f"{GEN_OUT}/results.json", "status": "COMPLETE"},
            {"name": "provenance", "nonempty": [f"{GEN_OUT}/standalone_provenance.txt"]},
            {"name": "audio", "glob": f"{GEN_OUT}/wav/*.wav", "count": 188},
            {"name": "audio_s11", "glob": f"{GEN_OUT}/wav/*__s11.wav", "count": 94},
            {"name": "audio_s47", "glob": f"{GEN_OUT}/wav/*__s47.wav", "count": 94},
        ],
        "parent": {"status": ["COMPLETE"]},
    },
    "status": "PENDING",
}

PRESERVE_DIR = f"/home/gabriele/upb-runtime/exp/nc1/{ARM}/{ARM}_preserve"
pv47_score = {
    "id": SCORE_ID,
    "command": (
        f"bash $HOME/upb/experiments/nc1/preserve_score.sh {ARM}@{GEN_OUT} "
        f"> {{run_dir}}/preserve.log 2>&1{WRITER} {{run_dir}}/preserve.log $rc "
        "{run_dir}/results.json; exit $rc"
    ),
    "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"],
    "allow_dependency_status": ["PASS"],
    "depends": [GEN_ID],
    "timeout_s": 3600,
    "gpu_h": 0.0,
    "expect": {
        "version": 1,
        "stages": [
            {"name": "scored", "nonempty": [
                f"{PRESERVE_DIR}/recognition.json",
                f"{PRESERVE_DIR}/recognition_input.json",
                f"{PRESERVE_DIR}/recognition.complete",
                f"{PRESERVE_DIR}/source_hashes.sha256",
            ]},
        ],
        "parent": {"status": ["COMPLETE"]},
    },
    "status": "PENDING",
}


def main():
    v1 = json.loads(V1.read_text())
    assert len(v1) == 13, len(v1)
    ids = {e["id"] for e in v1}
    assert GEN_ID not in ids and SCORE_ID not in ids
    v2 = copy.deepcopy(v1) + [pv47_gen, pv47_score]
    OUT.write_text(json.dumps(v2, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT} entries={len(v2)} charge={sum(e.get('gpu_h', 0) for e in v2)}")
    for e in v2:
        print(e["id"], e.get("status"), e.get("gpu_h"), "depends=", e.get("depends"))


if __name__ == "__main__":
    main()

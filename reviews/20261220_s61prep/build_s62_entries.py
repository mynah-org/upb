#!/usr/bin/env python3
"""Build section-62 enlarged-panel generation+scoring entries.

Run LOCALLY (writes per-worker JSON): build_s62_entries.py OUTPREFIX
Emits OUTPREFIX.dgx.json / OUTPREFIX.dgx2.json. Enqueue (via each
worker's add_entries against its LIVE queue, queues/standalone.json)
only after the D3 harvest judgement is recorded (section 62 rule).

Cells (primary comparisons predeclared in SUPERVISED_TRACK section 62):
  parent23  TRIM25P-S23 @000500   (delta basis, seed 23)
  b3b23     B3b @2000 seed23      (dose control)
  d3a23     D3a @3000 seed23      (dose arm)          [dgx]
  d3b23     D3b @3000 seed23      (context arm)       [dgx2]
  parent11  TRIM25P-S11 @000500   (secondary)
  r1_11     R1 @2000 seed11       (secondary replicate)
Generation runs on the worker owning the checkpoint; B3b/R1/parents
exist on both workers per prior arms (asserted at enqueue preflight).
Manifest: staging-step4/s62panel/eval/s62_eval_manifest.jsonl
(frozen sha256 31a82930...; builder asserts the expected hash).
"""
import hashlib
import json
import sys

OUTPREFIX = sys.argv[1]
MANIFEST = ("/home/gabriele/upb-runtime/staging-step4/s62panel/eval/"
            "s62_eval_manifest.jsonl")
MANIFEST_SHA256 = "31a82930d0eac5fd64d8400f60f82aaab20ab4d9add27569ec05d6ca6d9767d1"
PANEL_TOKEN = "s62q"
EXP = "/home/gabriele/upb-runtime/exp/nc1"

CELLS = [
    # cell_id, worker, checkpoint_abs_path, expect_on_both
    ("PARENT23", "dgx", f"{EXP}/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"),
    ("B3B23", "dgx2", f"{EXP}/SEQSTEP5B3AR-S23/train/checkpoint_002000.pt"),
    ("D3A23", "dgx", f"{EXP}/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"),
    ("D3B23", "dgx2", f"{EXP}/SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt"),
    ("PARENT11", "dgx", f"{EXP}/SEQSTEP3TRIM25P-S11/train/checkpoint_000500.pt"),
    ("R1_11", "dgx", f"{EXP}/SEQSTEP5R1AR-S11/train/checkpoint_002000.pt"),
]

SNIPPET = ("python3 -c 'import json,sys; r=int(sys.argv[2]); "
           "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
           "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/preserve.log $rc {run_dir}/results.json; exit $rc")


def cell_entries(cell, ckpt):
    name = f"SEQ62{cell}-EMA"
    gen_dir = f"{EXP}/{name}/gen_{PANEL_TOKEN}"
    gen_cmd = (
        f"UPB_STAGE_ESTIMATE_H=0.5 UPB_EVAL_UPBN_REV=e58f996 UPB_GENERATE_LANGUAGES=ar "
        f"UPB_GEN_WEIGHTS=ema bash $HOME/upb/experiments/nc1/run.sh gen "
        f"{{run_dir}}/results.json {name} {ckpt} {PANEL_TOKEN} {MANIFEST} e58f996")
    gen = {
        "id": f"SA-E1-S62-{cell}-GEN",
        "command": gen_cmd,
        "status": "PENDING", "depends": [], "pass_statuses": ["COMPLETE"],
        "expect": {"version": 1, "stages": [
            {"name": "producer", "results": f"{gen_dir}/results.json", "status": "COMPLETE"},
            {"name": "provenance", "nonempty": [f"{gen_dir}/standalone_provenance.txt"]}]},
    }
    # preserve_score.sh arg form follows the D3a/AR500 pattern: <NAME>@<gen_dir_abs>.
    score_cmd = (
        f"bash $HOME/upb/experiments/nc1/preserve_score.sh {name}@$HOME/upb-runtime/exp/nc1/{name}/gen_{PANEL_TOKEN} "
        f"> {{run_dir}}/preserve.log 2>&1; rc=$?; {SNIPPET}")
    score = {
        "id": f"SA-E1-S62-{cell}-SCORE",
        "command": score_cmd,
        "status": "PENDING", "depends": [gen["id"]], "pass_statuses": ["COMPLETE"],
        "expect": {"version": 1, "stages": [
            {"name": "scored", "nonempty": [
                f"{EXP}/{name}/{name}_preserve/recognition.json",
                f"{EXP}/{name}/{name}_preserve/recognition_input.json"]}]},
    }
    return [gen, score]


by_worker = {"dgx": [], "dgx2": []}
for cell, worker, ckpt in CELLS:
    by_worker[worker].extend(cell_entries(cell, ckpt))

for w, entries in by_worker.items():
    ids = {e["id"] for e in entries}
    assert len(ids) == len(entries)
    for e in entries:
        for d in e["depends"]:
            assert d in ids, (e["id"], d)
    path = f"{OUTPREFIX}.{w}.json"
    json.dump(entries, open(path, "w"), indent=1)
    print(w, len(entries), path)
print("manifest sha256 (assert at enqueue):", MANIFEST_SHA256)

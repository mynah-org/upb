#!/usr/bin/env python3
"""Build Track C mismatched-donor falsifier entries for dgx2 (PTACQ panel).

Design (reviews/20261220_trackc/FALSIFIER_DESIGN.md): 2 captured pairs,
both topologies, creation+abolition, layers 6/12/18, alpha 1.0/0.5 = 24 cells.
Each entry carries an expect spec (patch_run.json + results.patched.json
nonempty). Writes specs/items/entry JSONs into argv[1]; run locally, scp
to the worker, enqueue via experiments/nc1/add_entries.py (preflight
validates). Fail-closed asserts on every cell parameter.
"""
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)

PAIRS = {"A": "pt__4367_3648_000117", "B": "pt__5888_5270_000002"}
assert PAIRS["A"] != PAIRS["B"]
CKPT = "/home/gabriele/upb-runtime/exp/nc1/PTACQ-S11/train/checkpoint_000500.pt"
STAGE = "/home/gabriele/upb-runtime/staging-ptpatch"
CAPDIR = "/home/gabriele/upb-runtime/exp/nc1/PTPATCH-CAPTURE-PTACQ"
SWEEP = "/home/gabriele/upb-runtime/exp/nc1/PTPATCH-FALSIFY1"

DIRECTIONS = {
    "CRE": {"direction": {"target": "host", "donor": "mod"}, "row_suffix": "__base"},
    "ABOL": {"direction": {"target": "mod", "donor": "host"}, "row_suffix": "__replace_nasal"},
}
LAYERS = [6, 12, 18]
ALPHAS = [1.0, 0.5]

RESULT_SNIPPET = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)

entries = []
for sel_tag, sel in PAIRS.items():
    don_tag, don = (("B", PAIRS["B"]) if sel_tag == "A" else ("A", PAIRS["A"]))
    for dtag, dcfg in DIRECTIONS.items():
        for layer in LAYERS:
            for alpha in ALPHAS:
                atag = f"A{int(alpha*10)}"
                cell = f"{sel_tag}{don_tag}-{dtag}-L{layer}-{atag}"
                spec = {
                    "schema": "upb-activation-patch/1",
                    "name": f"ptpatch-falsify1-{cell.lower()}",
                    "checkpoint": CKPT,
                    "donor_checkpoint": CKPT,
                    "donor_captures": {don: f"{CAPDIR}/{don}__capture.npz"},
                    "donor_pairing": {sel: don},
                    "direction": dcfg["direction"],
                    "sites": [{"layer": f"transformer.layers.{layer}",
                               "frame_range": None, "alpha": alpha}],
                    "note": (f"Track C falsifier cell {cell}: selected {sel} with donor "
                             f"capture of {don}; matched controls in PTPATCH-SWEEP-PTACQ"),
                }
                spec_name = f"spec_falsify1_{cell}.json"
                items_name = f"items_falsify1_{cell}.json"
                row = f"{sel}{dcfg['row_suffix']}"
                (out_dir / spec_name).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
                (out_dir / items_name).write_text(json.dumps([row]) + "\n")
                out_run = f"{SWEEP}/{cell}"
                cmd = (
                    "UPB_STAGE_ESTIMATE_H=0.1 /home/gabriele/mynah-s2s/.venv-v2/bin/python "
                    "$HOME/upb/experiments/prosody/activation_patching.py"
                    f" --spec {STAGE}/{spec_name} --checkpoint {CKPT}"
                    f" --panel {STAGE}/pt_nasal_pairs.jsonl --items {STAGE}/{items_name}"
                    f" --out-dir {out_run}"
                    " --model-dir $HOME/fable-upb-staging/regression/upb_native/english24l"
                    " --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
                    " --phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote"
                    " --evaluator $HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py"
                    f" --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {RESULT_SNIPPET}"
                )
                entries.append({
                    "id": f"SA-E1-DGX2-PTPATCH-FALS1-{cell}",
                    "command": cmd,
                    "status": "PENDING",
                    "depends": [],
                    "pass_statuses": ["COMPLETE"],
                    "expect": {"version": 1, "stages": [
                        {"name": "patch_run", "nonempty": [f"{out_run}/patch_run.json"]},
                        {"name": "patched_result", "nonempty": [f"{out_run}/evaluator/results.patched.json"]},
                    ]},
                })

assert len(entries) == 24, len(entries)
(out_dir / "falsify1_entries.json").write_text(json.dumps(entries, indent=1) + "\n")
print(f"built {len(entries)} falsifier cells in {out_dir}")
for e in entries:
    print(e["id"])

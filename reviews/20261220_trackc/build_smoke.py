#!/usr/bin/env python3
"""Build Track C mismatched-smoke spec/items/entry for dgx2.
Writes into the output dir given in argv[1]: spec json, items json,
entry json (standalone-queue shape). Run locally; scp results to worker.
Asserts (fail-closed): pair bases distinct, donor capture path in spec
matches capture dir convention, items row belongs to selected pair.
"""
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)

PAIR_DONOR = "pt__4367_3648_000117"      # donor capture owner (pairA)
PAIR_HOST = "pt__5888_5270_000002"       # selected pair (pairB)
assert PAIR_DONOR != PAIR_HOST
CAPTURE = f"/home/gabriele/upb-runtime/exp/nc1/PTPATCH-CAPTURE-PTACQ/{PAIR_DONOR}__capture.npz"
CKPT = "/home/gabriele/upb-runtime/exp/nc1/PTACQ-S11/train/checkpoint_000500.pt"
STAGE = "/home/gabriele/upb-runtime/staging-ptpatch"

spec = {
    "schema": "upb-activation-patch/1",
    "name": "ptpatch-smoke-mismatch-1",
    "checkpoint": CKPT,
    "donor_checkpoint": CKPT,
    "donor_captures": {PAIR_DONOR: CAPTURE},
    "donor_pairing": {PAIR_HOST: PAIR_DONOR},
    "direction": {"target": "host", "donor": "mod"},
    "sites": [{"layer": "transformer.layers.12", "frame_range": None, "alpha": 1.0}],
    "note": ("Track C mismatched-donor smoke (2026-12-20): selected pairB donor = "
             "pairA capture; provenance asserts gate deployment of falsifier cells"),
}
items = [f"{PAIR_HOST}__base"]
assert items[0].startswith(PAIR_HOST)
spec_path = f"{STAGE}/spec_smoke_mismatch1.json"
items_path = f"{STAGE}/items_smoke_mismatch1.json"
out_run = ("/home/gabriele/upb-runtime/exp/nc1/PTPATCH-SMOKE-MISMATCH/"
           f"{PAIR_HOST}__L12_creation_a1p0_mismatch")

# Queue commands are .format() templates: literal braces doubled (preflight format_braces).
result_snippet = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)
cmd = (
    "UPB_STAGE_ESTIMATE_H=0.15 /home/gabriele/mynah-s2s/.venv-v2/bin/python "
    "$HOME/upb/experiments/prosody/activation_patching.py"
    f" --spec {spec_path} --checkpoint {CKPT}"
    f" --panel {STAGE}/pt_nasal_pairs.jsonl --items {items_path}"
    f" --out-dir {out_run}"
    " --model-dir $HOME/fable-upb-staging/regression/upb_native/english24l"
    " --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
    " --phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote"
    " --evaluator $HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py"
    f" --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
)
entry = {"id": "SA-E1-DGX2-PTPATCH-SMOKE-MISMATCH-1", "command": cmd,
         "status": "PENDING", "depends": []}

(out_dir / "spec_smoke_mismatch1.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
(out_dir / "items_smoke_mismatch1.json").write_text(json.dumps(items) + "\n")
(out_dir / "smoke_entry.json").write_text(json.dumps([entry], indent=1) + "\n")
print("built:", spec_path, items_path, entry["id"])

#!/usr/bin/env python3
"""Patch-only Track C prefill smoke R3 for dgx2, reusing capture R2.

R2 diagnosis (2026-12-21): capture completed with L23 prefill matrices
(197 = offset 64 + 132 CPE symbols + 1) and extras, but the patch specs
requested transformer.layers.12, which the default capture patterns do
not store as a prefill matrix. This builder therefore emits only the
alpha=0/alpha=1 anchored patch entries at transformer.layers.23 against
the existing R2 capture. Run locally; scp outputs to dgx2 staging, then
add_entries.py against the live standalone queue.
"""
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)

PAIR = "pt__5888_5270_000002"
CKPT = "/home/gabriele/upb-runtime/exp/nc1/PTACQ-S11/train/checkpoint_000500.pt"
STAGE = "/home/gabriele/upb-runtime/staging-prefill"
PANEL = "/home/gabriele/upb-runtime/staging-ptpatch/pt_nasal_pairs.jsonl"
EVAL = ("$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_"
        "upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py")
MODEL_DIR = "$HOME/fable-upb-staging/regression/upb_native/english24l"
POCKET = "/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
PHON = "/home/gabriele/upb-remote-evacuation-20261129/upb-remote"
CAP_NPZ = ("/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-SMOKE-R2/"
           f"{PAIR}__capture.npz")
PY = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
LAYER = "transformer.layers.23"
result_snippet = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)

entries = []
for tag, alpha in (("A0", 0.0), ("A1", 1.0)):
    spec = {
        "schema": "upb-activation-patch/1",
        "name": f"ptprefill-smoke-{tag.lower()}-l23-r3",
        "checkpoint": CKPT,
        "donor_checkpoint": CKPT,
        "donor_captures": {PAIR: CAP_NPZ},
        "direction": {"target": "host", "donor": "mod"},
        "anchored": {"mode": "A1", "k": 1},
        "sites": [{"layer": LAYER, "alpha": alpha}],
        "note": (f"Track C v2 prefill smoke {tag} L23 R3 (2026-12-21): anchored "
                 f"A1 k=1 alpha={alpha} at {LAYER}, donor=own-pair R2 prefill "
                 "capture; A0 is the bit-identity falsifier vs the capture-run "
                 "generation"),
    }
    spec_path = f"{STAGE}/spec_prefill_smoke_{tag}_L23_R3.json"
    items_path = f"{STAGE}/items_patch_smoke_{tag}_L23_R3.json"
    out_run = ("/home/gabriele/upb-runtime/exp/nc1/"
               f"PTPREFILL-PATCH-SMOKE-{tag}-L23-R3/{PAIR}__L23_a{alpha}")
    (out_dir / f"spec_prefill_smoke_{tag}_L23_R3.json").write_text(
        json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    (out_dir / f"items_patch_smoke_{tag}_L23_R3.json").write_text(
        json.dumps([f"{PAIR}__base"]) + "\n")
    cmd = (
        f"UPB_STAGE_ESTIMATE_H=0.1 {PY} $HOME/upb/experiments/prosody/activation_patching.py"
        f" --spec {spec_path} --checkpoint {CKPT} --panel {PANEL}"
        f" --items {items_path} --out-dir {out_run}"
        f" --model-dir {MODEL_DIR} --pocket-root {POCKET} --phoneme-root {PHON}"
        f" --evaluator {EVAL} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
    )
    entries.append({
        "id": f"SA-E1-DGX2-PREFILL-PATCH-SMOKE-{tag}-L23-R3-1",
        "command": cmd,
        "status": "PENDING",
        "depends": [],
    })

(out_dir / "prefill_patch_r3_entries.json").write_text(
    json.dumps(entries, indent=1) + "\n")
print("built:", [e["id"] for e in entries])

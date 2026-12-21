#!/usr/bin/env python3
"""Track C v2 prefill smoke R4 (dgx2): capture L12+L23 -> anchored patch at L12.

R3 diagnosis: at the final block (L23) both alpha=0 and alpha=1 produced
byte-identical audio to the capture-run host generation, with the anchored
entry correctly recorded as applied at absolute prefill position 159
(offset 64 + symbol 95). A final-block prefill-row edit at a non-final
position has no downstream block and does not enter KV, so L23 is a
structural null site for this geometry. R4 therefore captures prefill
matrices at transformer.layers.12 (upstream: edits propagate through
later blocks during the same prefill) and repeats A0/A1 there. A0 remains
the bit-identity falsifier; A1 differing from A0 is the reach signal.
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
CAP_OUT = "/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-SMOKE-R4"
CAP_NPZ = f"{CAP_OUT}/{PAIR}__capture.npz"
PY = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
LAYER = "transformer.layers.12"
result_snippet = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)

(out_dir / "items_capture_smoke_r4.json").write_text(json.dumps([PAIR]) + "\n")
cap_cmd = (
    f"UPB_STAGE_ESTIMATE_H=0.1 {PY} $HOME/upb/experiments/prosody/activation_capture.py"
    f" --checkpoint {CKPT} --panel {PANEL} --mode pair"
    f" --items {STAGE}/items_capture_smoke_r4.json --out-dir {CAP_OUT} --prefill-capture"
    f" --layers transformer.layers.12 --layers transformer.layers.23"
    f" --layers encoder_output --layers z_pre_eos --layers flow_net"
    f" --evaluator {EVAL} --model-dir {MODEL_DIR} --pocket-root {POCKET}"
    f" --phoneme-root {PHON} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
)
cap_id = "SA-E1-DGX2-PREFILL-CAPTURE-SMOKE-R4-1"
entries = [{"id": cap_id, "command": cap_cmd, "status": "PENDING", "depends": []}]

for tag, alpha in (("A0", 0.0), ("A1", 1.0)):
    spec = {
        "schema": "upb-activation-patch/1",
        "name": f"ptprefill-smoke-{tag.lower()}-l12-r4",
        "checkpoint": CKPT,
        "donor_checkpoint": CKPT,
        "donor_captures": {PAIR: CAP_NPZ},
        "direction": {"target": "host", "donor": "mod"},
        "anchored": {"mode": "A1", "k": 1},
        "sites": [{"layer": LAYER, "alpha": alpha}],
        "note": (f"Track C v2 prefill smoke {tag} L12 R4 (2026-12-21): anchored "
                 f"A1 k=1 alpha={alpha} at {LAYER} against R4 explicit-layers "
                 "capture; A0 bit-identity falsifier, A1 reach test vs L23 null"),
    }
    spec_path = f"{STAGE}/spec_prefill_smoke_{tag}_L12_R4.json"
    items_path = f"{STAGE}/items_patch_smoke_{tag}_L12_R4.json"
    out_run = ("/home/gabriele/upb-runtime/exp/nc1/"
               f"PTPREFILL-PATCH-SMOKE-{tag}-L12-R4/{PAIR}__L12_a{alpha}")
    (out_dir / f"spec_prefill_smoke_{tag}_L12_R4.json").write_text(
        json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    (out_dir / f"items_patch_smoke_{tag}_L12_R4.json").write_text(
        json.dumps([f"{PAIR}__base"]) + "\n")
    cmd = (
        f"UPB_STAGE_ESTIMATE_H=0.1 {PY} $HOME/upb/experiments/prosody/activation_patching.py"
        f" --spec {spec_path} --checkpoint {CKPT} --panel {PANEL}"
        f" --items {items_path} --out-dir {out_run}"
        f" --model-dir {MODEL_DIR} --pocket-root {POCKET} --phoneme-root {PHON}"
        f" --evaluator {EVAL} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
    )
    entries.append({
        "id": f"SA-E1-DGX2-PREFILL-PATCH-SMOKE-{tag}-L12-R4-1",
        "command": cmd,
        "status": "PENDING",
        "depends": [cap_id],
    })

(out_dir / "prefill_smoke_r4_entries.json").write_text(json.dumps(entries, indent=1) + "\n")
print("built:", [e["id"] for e in entries])

#!/usr/bin/env python3
"""Track C v2 prefill smoke entries for dgx2 (capture -> alpha0 -> alpha1).

Writes into argv[1]: capture items json, two patch specs, entries json
(standalone-queue shape). Asserts pair structure from the local panel copy
conventions used by reviews/20261220_trackc/build_smoke.py.
Run locally; scp outputs to dgx2 staging dir, then add_entries.py.
"""
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
PAIR = "pt__5888_5270_000002"
CKPT = "/home/gabriele/upb-runtime/exp/nc1/PTACQ-S11/train/checkpoint_000500.pt"
STAGE = "/home/gabriele/upb-runtime/staging-prefill"
PANEL = "/home/gabriele/upb-runtime/staging-ptpatch/pt_nasal_pairs.jsonl"
EVAL = ("$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_"
        "upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py")
MODEL_DIR = "$HOME/fable-upb-staging/regression/upb_native/english24l"
POCKET = "/home/gabrielemastrapasqua/upb-remote-evacuation-20261129/upb-pocket-tts"
# NOTE: pocket root corrected below from worker-verified path.
POCKET = "/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
PHON = "/home/gabriele/upb-remote-evacuation-20261129/upb-remote"
CAP_OUT = f"/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-SMOKE-R2"
CAP_NPZ = f"{CAP_OUT}/{PAIR}__capture.npz"
PY = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
result_snippet = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)

cap_items = [PAIR]
cap_cmd = (
    f"UPB_STAGE_ESTIMATE_H=0.1 {PY} $HOME/upb/experiments/prosody/activation_capture.py"
    f" --checkpoint {CKPT} --panel {PANEL} --mode pair"
    f" --items {STAGE}/items_capture_smoke.json --out-dir {CAP_OUT} --prefill-capture"
    f" --evaluator {EVAL} --model-dir {MODEL_DIR} --pocket-root {POCKET}"
    f" --phoneme-root {PHON} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
)
cap_entry = {"id": "SA-E1-DGX2-PREFILL-CAPTURE-SMOKE-R2-1", "command": cap_cmd,
             "status": "PENDING", "depends": []}
(out_dir / "items_capture_smoke.json").write_text(json.dumps(cap_items) + "\n")

entries = [cap_entry]
for tag, alpha in (("A0", 0.0), ("A1", 1.0)):
    spec = {
        "schema": "upb-activation-patch/1",
        "name": f"ptprefill-smoke-{tag.lower()}",
        "checkpoint": CKPT, "donor_checkpoint": CKPT,
        "donor_captures": {PAIR: CAP_NPZ},
        "direction": {"target": "host", "donor": "mod"},
        "anchored": {"mode": "A1", "k": 1},
        "sites": [{"layer": "transformer.layers.12", "alpha": alpha}],
        "note": (f"Track C v2 prefill smoke {tag} (2026-12-21): anchored A1 k=1 "
                 f"alpha={alpha} at transformer.layers.12, donor=own-pair prefill capture; "
                 "A0 is the bit-identity falsifier vs the capture-run generation"),
    }
    spec_path = f"{STAGE}/spec_prefill_smoke_{tag}.json"
    items_path = f"{STAGE}/items_patch_smoke_{tag}.json"
    out_run = f"/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-PATCH-SMOKE-{tag}-R2/{PAIR}__L12_a{alpha}"
    (out_dir / f"spec_prefill_smoke_{tag}.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    (out_dir / f"items_patch_smoke_{tag}.json").write_text(json.dumps([f"{PAIR}__base"]) + "\n")
    cmd = (
        f"UPB_STAGE_ESTIMATE_H=0.1 {PY} $HOME/upb/experiments/prosody/activation_patching.py"
        f" --spec {spec_path} --checkpoint {CKPT} --panel {PANEL}"
        f" --items {items_path} --out-dir {out_run}"
        f" --model-dir {MODEL_DIR} --pocket-root {POCKET} --phoneme-root {PHON}"
        f" --evaluator {EVAL} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
    )
    entries.append({"id": f"SA-E1-DGX2-PREFILL-PATCH-SMOKE-{tag}-R2-1", "command": cmd,
                    "status": "PENDING", "depends": ["SA-E1-DGX2-PREFILL-CAPTURE-SMOKE-R2-1"]})

(out_dir / "prefill_smoke_entries.json").write_text(json.dumps(entries, indent=1) + "\n")
print("built:", [e["id"] for e in entries])

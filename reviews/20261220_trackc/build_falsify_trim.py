#!/usr/bin/env python3
"""Build scaled TRIM25P mismatched-falsifier entries for dgx.

Pairs: the 13 captured bases in PTPATCH-CAPTURE-ALL88 (aligned pool,
sweep_readout_all13). Donor = next pair in sorted order (rotation),
L12 alpha 1.0, creation + abolition = 26 cells. Out dirs named
<pair>__L12_<dir>_a1p0_mismatch so the ORIGINAL sweep_readout.py
tag-prefix grouping works unchanged. Matched controls: PTPATCH-SWEEP.
usage: build_falsify_trim.py OUT_DIR  (writes specs/items/entries jsons)
"""
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)

CAPDIR = "/home/gabriele/upb-runtime/exp/nc1/PTPATCH-CAPTURE-ALL88"
CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S11/train/checkpoint_000500.pt"
STAGE = "/home/gabriele/upb-runtime/staging-ptpatch"
PANEL = "/home/gabriele/upb-runtime/exp/nc1/PTPATCH-CAPTURE-ALL88/panel_items.jsonl"  # capture panel (13 aligned bases); staging panel has a different base set (FT-00 defect)
SWEEP = "/home/gabriele/upb-runtime/exp/nc1/PTPATCH-FALSIFY-TRIM25P"

# 13 aligned bases (sweep_readout_all13.json), sorted for stable rotation.
PAIRS = sorted([
    "pt__9351_10229_000077", "pt__2959_2564_000020", "pt__12865_13396_000009",
    "pt__2959_2564_000005", "pt__9485_6390_000019", "pt__9217_6390_000031",
    "pt__2959_2564_000024", "pt__9217_6390_000005", "pt__10250_6390_000014",
    "pt__4367_3604_000024", "pt__9485_6390_000003", "pt__4367_3648_000121",
    "pt__9485_6390_000004",
])
assert len(PAIRS) == 13 and len(set(PAIRS)) == 13

DIRECTIONS = {
    "creation": ({"target": "host", "donor": "mod"}, "__base"),
    "abolition": ({"target": "mod", "donor": "host"}, "__replace_nasal"),
}
SNIPPET = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)

entries = []
for i, sel in enumerate(PAIRS):
    if sel == "pt__2959_2564_000005":
        continue  # FT batch cells already applied+PASS for this pair
    don = PAIRS[(i + 1) % len(PAIRS)]
    assert don != sel
    for dname, (direction, suffix) in DIRECTIONS.items():
        tag = f"{sel}__L12_{dname}_a1p0_mismatch"
        spec = {
            "schema": "upb-activation-patch/1",
            "name": f"ptpatch-falsify-trim-{tag}",
            "checkpoint": CKPT,
            "donor_checkpoint": CKPT,
            "donor_captures": {don: f"{CAPDIR}/{don}__capture.npz"},
            "donor_pairing": {sel: don},
            "direction": direction,
            "sites": [{"layer": "transformer.layers.12", "frame_range": None, "alpha": 1.0}],
            "note": f"Track C scaled falsifier: {sel} donor={don} (rotation); matched control PTPATCH-SWEEP",
        }
        (out_dir / f"spec_faltrim_{tag}.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
        (out_dir / f"items_faltrim_{tag}.json").write_text(json.dumps([f"{sel}{suffix}"]) + "\n")
        out_run = f"{SWEEP}/{tag}"
        cmd = (
            "UPB_STAGE_ESTIMATE_H=0.1 /home/gabriele/mynah-s2s/.venv-v2/bin/python "
            "$HOME/upb/experiments/prosody/activation_patching.py"
            f" --spec {STAGE}/spec_faltrim_{tag}.json --checkpoint {CKPT}"
            f" --panel {PANEL} --items {STAGE}/items_faltrim_{tag}.json"
            f" --out-dir {out_run}"
            " --model-dir $HOME/fable-upb-staging/regression/upb_native/english24l"
            " --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
            " --phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote"
            " --evaluator $HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py"
            f" --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {SNIPPET}"
        )
        entries.append({
            "id": f"SA-E1-DGX-PTPATCH-FT2-{i:02d}-{dname[:4].upper()}",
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
(out_dir / "faltrim_entries.json").write_text(json.dumps(entries, indent=1) + "\n")
print(f"built {len(entries)} TRIM25P falsifier cells")

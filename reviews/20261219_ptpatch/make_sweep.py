#!/usr/bin/env python3
"""§57 patching sweep builder (run ON dgx via cpu.sh).
Cells: capture-backed pairs x layers {6,12,18} x alpha {0.5,1.0} x directions
{creation mod->host, abolition host->mod}. One entry per cell (donor-exhaustion
refusals isolated per entry). Specs/items/entries written to staging dir;
entries JSON printed path for preflight+queue by coordinator.
usage: make_sweep.py CAPTURE_DIR CKPT PANEL STAGE_DIR OUT_ENTRIES.json
"""
import json
import sys
from pathlib import Path

cap_dir, ckpt, panel, stage = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
out_entries = Path(sys.argv[5])
ID_PREFIX = sys.argv[6] if len(sys.argv) > 6 else "SA-E1-DGX-PTPATCH-"
pairs_panel = [json.loads(l) for l in open(panel, encoding="utf-8")]
bases = []
for r in pairs_panel:
    if r["filename"].endswith("__base"):
        b = r["filename"][:-len("__base")]
        if (cap_dir / f"{b}__capture.npz").exists() and b not in bases:
            bases.append(b)
print("capture-backed bases:", bases)
assert bases, "no capture-backed pairs"

WRITER = ("; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,"
          "\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)'")
LAYERS = [6, 12, 18]
ALPHAS = [0.5, 1.0]
DIRS = [("creation", "mod->host", "__base"), ("abolition", "host->mod", "__replace_nasal")]
entries = []
for base in bases:
    for layer in LAYERS:
        for alpha in ALPHAS:
            for dname, direction, suffix in DIRS:
                tag = f"{base}__L{layer}_{dname}_a{alpha}".replace(".", "p")
                spec = {
                    "schema": "upb-activation-patch/1",
                    "name": f"ptpatch-{tag}",
                    "checkpoint": ckpt,
                    "donor_captures": {base: str(cap_dir / f"{base}__capture.npz")},
                    "direction": direction,
                    "sites": [{"layer": f"transformer.layers.{layer}", "alpha": alpha}],
                    "note": f"§57 sweep {tag}",
                }
                spec_p = stage / f"spec_{tag}.json"
                spec_p.write_text(json.dumps(spec, indent=1) + "\n")
                items_p = stage / f"items_{tag}.json"
                items_p.write_text(json.dumps([base + suffix]) + "\n")
                out_dir = f"/home/gabriele/upb-runtime/exp/nc1/PTPATCH-SWEEP/{tag}"
                atag = f"{tag}".replace(".", "p").upper()
                entries.append({
                    "id": f"{ID_PREFIX}{atag}",
                    "command": (
                        "UPB_STAGE_ESTIMATE_H=0.15 /home/gabriele/mynah-s2s/.venv-v2/bin/python "
                        "$HOME/upb/experiments/prosody/activation_patching.py "
                        f"--spec {spec_p} --checkpoint {ckpt} --panel {panel} --items {items_p} "
                        f"--out-dir {out_dir} "
                        "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
                        "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
                        "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
                        "--evaluator $HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py "
                        f"--weights ema > {{run_dir}}/gen.log 2>&1{WRITER} {{run_dir}}/gen.log $rc {{run_dir}}/results.json; exit $rc"
                    ),
                    "result_file": "{run_dir}/results.json",
                    "pass_statuses": ["COMPLETE"],
                    "timeout_s": 1800,
                    "gpu_h": 0.05,
                    "expect": {"version": 1, "stages": [
                        {"name": "patch_run", "nonempty": [f"{out_dir}/patch_run.json"]}]},
                    "status": "PENDING",
                })
out_entries.write_text(json.dumps(entries, indent=1) + "\n")
print(f"wrote {out_entries} entries={len(entries)} charge={sum(e['gpu_h'] for e in entries)}")

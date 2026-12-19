#!/usr/bin/env python3
"""§57 patching smoke builder (run ON dgx via cpu.sh after capture read).
Writes spec + items + entry JSON for ONE smoke cell:
  pair  = first PT nasal pair (base from pairs panel, __base host row)
  direction mod->host (creation): target __base row, donor mod capture
  site  transformer.layers.12, alpha from argv (0.0 null first, then 0.5)
Fail-closed if the donor capture npz names do not match expectation.
usage: make_patch_smoke.py CAPTURE_DIR CKPT PANEL STAGE_DIR ALPHA TAG
"""
import json
import sys
from pathlib import Path

cap_dir, ckpt, panel, stage = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
alpha, tag = float(sys.argv[5]), sys.argv[6]

pairs_panel = [json.loads(l) for l in open(panel, encoding="utf-8")]
host = None
for r in pairs_panel:
    if not r["filename"].endswith("__base"):
        continue
    b = r["filename"][: -len("__base")]
    if (cap_dir / f"{b}__capture.npz").exists():
        host, base = r, b
        break
if host is None:
    print("no capture-backed pair in", cap_dir)
    print("dir listing:", sorted(p.name for p in cap_dir.glob("*"))[:20])
    sys.exit(2)
npz = cap_dir / f"{base}__capture.npz"
print("selected pair base:", base)

spec = {
    "schema": "upb-activation-patch/1",
    "name": f"ptpatch-smoke-{tag}-l12",
    "checkpoint": ckpt,
    "donor_captures": {base: str(npz)},
    "direction": "mod->host",
    "sites": [{"layer": "transformer.layers.12", "alpha": alpha}],
    "note": f"§57 smoke {tag}: creation direction, L12, alpha={alpha}",
}
spec_p = stage / f"patch_spec_smoke_{tag}.json"
spec_p.write_text(json.dumps(spec, indent=1) + "\n")
items_p = stage / f"patch_items_smoke_{tag}.json"
items_p.write_text(json.dumps([host["filename"]]) + "\n")

WRITER = ("; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,"
          "\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)'")
OUT_DIR = f"/home/gabriele/upb-runtime/exp/nc1/PTPATCH-SMOKE-{tag.upper()}"
entry = {
    "id": f"SA-E1-DGX-PTPATCH-SMOKE-{tag.upper()}",
    "command": (
        "UPB_STAGE_ESTIMATE_H=0.15 /home/gabriele/mynah-s2s/.venv-v2/bin/python "
        "$HOME/upb/experiments/prosody/activation_patching.py "
        f"--spec {spec_p} --checkpoint {ckpt} --panel {panel} --items {items_p} "
        f"--out-dir {OUT_DIR} "
        "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
        "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
        "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
        "--evaluator $HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py "
        f"--weights ema > {{run_dir}}/gen.log 2>&1{WRITER} {{run_dir}}/gen.log $rc {{run_dir}}/results.json; exit $rc"
    ),
    "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"],
    "timeout_s": 1800,
    "gpu_h": 0.15,
    "expect": {"version": 1, "stages": [
        {"name": "patch_run", "nonempty": [f"{OUT_DIR}/patch_run.json"]}]},
    "status": "PENDING",
}
entry_p = stage / f"PTPATCH_SMOKE_{tag.upper()}_ENTRY.json"
entry_p.write_text(json.dumps([entry], indent=1) + "\n")
print("spec", spec_p, "items", items_p, "entry", entry_p, entry["id"])

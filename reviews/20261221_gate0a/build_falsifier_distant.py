#!/usr/bin/env python3
"""Distant-suffix falsifier cells for Gate-0b (dgx2): A1D at L6/L12, alpha=1.

Reuses the Gate-0b TRIM25P capture (PTPREFILL-CAPTURE-GATE0B). Per the
pre-registered design, the off-target span sits >=4 symbols downstream
of the differing segment; pairs whose suffix is too short refuse
fail-closed and count as the missing-sample stratum (bounds reported,
never silently dropped). Readout: readout_gate0a.py (its PTPREFILL-GATE0* glob matches
these DIST cell roots under the same SWEEP_ROOT).
argv[1] = panel jsonl; argv[2] = output dir.
"""
import json
import sys
from pathlib import Path

panel_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in panel_path.read_text().splitlines() if l.strip()]
hosts = sorted(r["filename"] for r in rows if r["filename"].endswith("__base"))
bases = sorted(h[: -len("__base")] for h in hosts)
assert len(bases) == 15

CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"
STAGE = "/home/gabriele/upb-runtime/staging-gate0b"
PANEL = "/home/gabriele/upb-runtime/staging-ptpatch/pt_nasal_pairs.jsonl"
EVAL = ("$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_"
        "upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py")
MODEL_DIR = "$HOME/fable-upb-staging/regression/upb_native/english24l"
POCKET = "/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
PHON = "/home/gabriele/upb-remote-evacuation-20261129/upb-remote"
CAP_OUT = "/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-GATE0B"
PY = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
result_snippet = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)
donors = {b: f"{CAP_OUT}/{b}__capture.npz" for b in bases}
(out_dir / "items_hosts_gate0b.json").write_text(json.dumps(hosts) + "\n")

entries = []
for layer_no in (12, 6):
    layer = f"transformer.layers.{layer_no}"
    spec = {
        "schema": "upb-activation-patch/1",
        "name": f"gate0b-dist-l{layer_no}-a1.0-host<-mod",
        "checkpoint": CKPT,
        "donor_checkpoint": CKPT,
        "donor_captures": donors,
        "direction": {"target": "host", "donor": "mod"},
        "anchored": {"mode": "A1D", "k": 1},
        "sites": [{"layer": layer, "alpha": 1.0}],
        "note": (f"Track C Gate-0b distant-suffix falsifier L{layer_no} alpha=1.0 "
                 "(reviews/20261221_gate0a/DESIGN_GATE0B.md addendum; span >=4 "
                 "symbols downstream of diff; short-suffix refusals recorded)"),
    }
    spec_name = f"spec_gate0b_dist_L{layer_no}_a1.0_host.json"
    (out_dir / spec_name).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    out_run = ("/home/gabriele/upb-runtime/exp/nc1/"
               f"PTPREFILL-GATE0B-DIST-L{layer_no}-a1.0-host")
    cmd = (
        f"UPB_STAGE_ESTIMATE_H=0.2 {PY} $HOME/upb/experiments/prosody/activation_patching.py"
        f" --spec {STAGE}/{spec_name} --checkpoint {CKPT} --panel {PANEL}"
        f" --items {STAGE}/items_hosts_gate0b.json --out-dir {out_run}"
        f" --model-dir {MODEL_DIR} --pocket-root {POCKET} --phoneme-root {PHON}"
        f" --evaluator {EVAL} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
    )
    entries.append({
        "id": f"SA-E1-DGX2-GATE0B-DIST-L{layer_no}-a1.0-HOST-1",
        "command": cmd,
        "status": "PENDING",
        "depends": [],
    })

(out_dir / "gate0b_dist_entries.json").write_text(json.dumps(entries, indent=1) + "\n")
print("built:", [e["id"] for e in entries])

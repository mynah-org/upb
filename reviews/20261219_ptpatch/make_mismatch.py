#!/usr/bin/env python3
"""Mismatched-donor falsifier cells (Neon #13 Q4): donor activations from a
DIFFERENT pair (cyclic next base) transplanted at L12 alpha=1.0, both
directions, 3 original bases. If score deltas match matched-donor cells,
the effect is generic disruption, not phonetic steering.
usage: make_mismatch.py CAPTURE_DIR CKPT PANEL STAGE_DIR OUT_ENTRIES.json"""
import json
import sys
from pathlib import Path

cap_dir, ckpt, panel, stage = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
out_entries = Path(sys.argv[5])
BASES = ["pt__2959_2564_000020", "pt__2959_2564_000005", "pt__9217_6390_000031"]
WRITER = ("; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,"
          "\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)'")
entries = []
for i, base in enumerate(BASES):
    donor = BASES[(i + 1) % len(BASES)]
    for dname, direction, suffix in (("creation", "mod->host", "__base"),
                                     ("abolition", "host->mod", "__replace_nasal")):
        tag = f"{base}__MISMATCH-{donor}__L12_{dname}_a1p0"
        spec = {"schema": "upb-activation-patch/1", "name": f"ptpatch-{tag}",
                "checkpoint": ckpt,
                "donor_captures": {donor: str(cap_dir / f"{donor}__capture.npz")},
                "direction": direction,
                "sites": [{"layer": "transformer.layers.12", "alpha": 1.0}],
                "note": f"§58 falsifier mismatched donor {donor} -> {base}"}
        spec_p = stage / f"spec_{tag}.json"
        spec_p.write_text(json.dumps(spec, indent=1) + "\n")
        items_p = stage / f"items_{tag}.json"
        items_p.write_text(json.dumps([base + suffix]) + "\n")
        out_dir = f"/home/gabriele/upb-runtime/exp/nc1/PTPATCH-MISMATCH/{tag}"
        entries.append({
            "id": f"SA-E1-DGX-PTPATCH-MISMATCH-{base}__{dname.upper()}",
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
print(f"wrote {out_entries} entries={len(entries)}")
for e in entries:
    print(e["id"])

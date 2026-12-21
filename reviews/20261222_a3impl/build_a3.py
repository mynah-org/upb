#!/usr/bin/env python3
"""Build Track C A3 steering specs + queue entries (DESIGN_A3 sec.4).

Run on the worker holding the Gate-0b captures (dgx2) with the worker
python (pure stdlib). Writes specs + items files under STAGE and two
entry files: a3_smoke_entries.json (C9 alpha=0 only) and
a3_batch_entries.json (C1-C8, C10-C12). Queue the smoke first, verify
bit-equality from its outputs, then queue the batch.

Delta files come from a3_build_deltas.py output dirs:
  --delta-k1-l12 DIR_L12_K1   (delta_<pair>_L12.npz, vectors tgt/wrong/zs)
  --delta-k1-l0 DIR_L0_K1     (tgt-only deltas at L0 for C10)
  --delta-k2-l12 DIR_L12_K2   (k=2 deltas for C12)
argv: STAGE_DIR OUT_DIR DELTA_K1_L12 DELTA_K1_L0 DELTA_K2_L12 DELTAS_EXPECTED_PAIRS_JSON
"""
import json
import os
import sys
from pathlib import Path

CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"
PANEL = "/home/gabriele/upb-runtime/staging-ptpatch/pt_nasal_pairs.jsonl"
CAP_OUT = "/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-GATE0B"
POCKET = "/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
PHON = "/home/gabriele/upb-remote-evacuation-20261129/upb-remote"
EVAL = ("/home/gabriele/upb-runtime/pinned/"
        "eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py")
PY = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
MODEL_DIR = "$HOME/fable-upb-staging/regression/upb_native/english24l"
RESULT_SNIPPET = ("python3 -c 'import json,sys; r=int(sys.argv[2]); "
                  "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\","
                  "\"rc\":r,\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)' "
                  "{run_dir}/gen.log $rc {run_dir}/results.json; exit $rc")

# cell: (vectors, alpha, layer_no, anchored_mode, k, sign, target, items_key, delta_dir_key)
CELLS = {
    "C1": (["tgt"], 1.0, 12, "A1", 1, 1, "host", "hosts", "k1l12"),
    "C2": (["tgt"], 0.5, 12, "A1", 1, 1, "host", "hosts", "k1l12"),
    "C3": (["wrong"], 1.0, 12, "A1", 1, 1, "host", "hosts", "k1l12"),
    "C4": (["wrong"], 0.5, 12, "A1", 1, 1, "host", "hosts", "k1l12"),
    "C5": (["zs"], 1.0, 12, "A1", 1, 1, "host", "hosts", "k1l12"),
    "C6": (["tgt", "wrong"], 1.0, 12, "A1", 1, 1, "host", "hosts", "k1l12"),
    "C7": (["tgt"], 1.0, 12, "A1D", 1, 1, "host", "hosts", "k1l12"),
    "C8": (["wrong"], 1.0, 12, "A1D", 1, 1, "host", "hosts", "k1l12"),
    "C9": (["tgt"], 0.0, 12, "A1", 1, 1, "host", "hosts", "k1l12"),
    "C10": (["tgt"], 1.0, 0, "A1", 1, 1, "host", "hosts", "k1l0"),
    "C11": (["tgt"], 1.0, 12, "A1", 1, -1, "mod", "mods", "k1l12"),
    "C12": (["tgt"], 1.0, 12, "A1", 2, 1, "host", "hosts", "k2l12"),
}


def main(argv):
    if len(argv) != 6:
        print(__doc__, file=sys.stderr)
        return 2
    stage = Path(argv[0]); out_dir = Path(argv[1])
    ddirs = {"k1l12": argv[2], "k1l0": argv[3], "k2l12": argv[4]}
    bases = json.loads(Path(argv[5]).read_text())
    stage.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    donors = {b: f"{CAP_OUT}/{b}__capture.npz" for b in bases}
    for key in ("hosts", "mods"):
        src = Path(f"/home/gabriele/upb-runtime/staging-gate0b/items_{key}_gate0b.json")
        data = json.loads(src.read_text())
        (stage / f"items_{key}_a3.json").write_text(json.dumps(data) + "\n")
    smoke, batch = [], []
    for cell, (vectors, alpha, layer_no, mode, k, sign, target, ikey, dkey) in CELLS.items():
        layer = f"transformer.layers.{layer_no}"
        ddir = ddirs[dkey]
        delta_files = {b: f"{ddir}/delta_{b}_L{layer_no}.npz" for b in bases}
        spec = {
            "schema": "upb-activation-patch/1",
            "name": f"a3-{cell.lower()}-l{layer_no}-a{alpha}-{'_'.join(vectors)}",
            "checkpoint": CKPT,
            "donor_checkpoint": CKPT,
            "donor_captures": donors,
            "direction": {"target": target, "donor": "mod" if target == "host" else "host"},
            "anchored": {"mode": mode, "k": k},
            "steering": {"delta_files": delta_files, "vectors": vectors,
                         "coordinate_system": "symbol", "sign": sign},
            "sites": [{"layer": layer, "alpha": alpha}],
            "note": (f"Track C A3 {cell} (DESIGN_A3 sec.4; SUPERVISED_TRACK sec.65) "
                     f"vectors={vectors} alpha={alpha} L{layer_no} mode={mode} k={k} sign={sign}"),
        }
        spec_name = f"spec_a3_{cell}.json"
        (stage / spec_name).write_text(
            json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
        out_run = f"/home/gabriele/upb-runtime/exp/nc1/A3-{cell}-L{layer_no}-a{alpha}"
        cmd = (
            f"UPB_STAGE_ESTIMATE_H=0.2 {PY} $HOME/upb/experiments/prosody/activation_patching.py"
            f" --spec {stage}/{spec_name} --checkpoint {CKPT} --panel {PANEL}"
            f" --items {stage}/items_{ikey}_a3.json --out-dir {out_run}"
            f" --model-dir {MODEL_DIR} --pocket-root {POCKET} --phoneme-root {PHON}"
            f" --evaluator {EVAL} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {RESULT_SNIPPET}"
        )
        entry = {"id": f"SA-E1-DGX2-A3-{cell}-1", "command": cmd, "status": "PENDING",
                 "depends": [], "pass_statuses": ["COMPLETE"],
                 "expect": {"version": 1, "stages": [{"name": "patch", "nonempty": [
                     out_run + "/patch_run.json", out_run + "/PATCHED.json"]}]}}
        (smoke if cell == "C9" else batch).append(entry)
    (out_dir / "a3_smoke_entries.json").write_text(json.dumps(smoke, indent=1) + "\n")
    (out_dir / "a3_batch_entries.json").write_text(json.dumps(batch, indent=1) + "\n")
    print(f"built: smoke {len(smoke)}, batch {len(batch)} entries; pairs={len(bases)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

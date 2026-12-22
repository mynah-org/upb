#!/usr/bin/env python3
"""Build Track C A2 steering specs + queue entries (SUPERVISED_TRACK
sec.68). Clone of reviews/20261222_a3impl/build_a3.py restricted to the
A2 cell set {C1 tgt a1.0, C2 tgt a0.5, C3 wrong a1.0, C9 tgt a0.0},
anchored mode A2 at L12, k=1, symbol coordinates, LOPO deltas from
a3_build_deltas --mode A2 (Gate-0B captures).

Run on dgx1 (the worker that will execute the cells) with worker
python (pure stdlib). Writes specs + items under STAGE and two entry
files: a2_smoke_entries.json (C9 alpha=0 only) and a2_batch_entries.json.
Queue smoke first, verify identity, then batch.

argv: STAGE_DIR OUT_DIR DELTA_DIR_A2 ITEMS_HOSTS_JSON
DELTA_DIR_A2 holds delta_<pair>_L12.npz (A2 mode build).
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
                  "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)' "
                  "{run_dir}/gen.log $rc {run_dir}/results.json; exit $rc")

# cell: (vectors, alpha, layer_no, mode, k, sign, target, items_key)
CELLS = {
    "C1": (["tgt"], 1.0, 12, "A2", 1, 1, "host", "hosts"),
    "C2": (["tgt"], 0.5, 12, "A2", 1, 1, "host", "hosts"),
    "C3": (["wrong"], 1.0, 12, "A2", 1, 1, "host", "hosts"),
    "C9": (["tgt"], 0.0, 12, "A2", 1, 1, "host", "hosts"),
}


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    stage = Path(argv[0])
    out_dir = Path(argv[1])
    ddir = Path(argv[2])
    items_src = Path(argv[3])
    stage.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(items_src.read_text())
    if not items:
        print("refused: empty items list")
        return 2
    # pair base for delta/donor file names: strip the __base item suffix
    bases = [b[:-len("__base")] if b.endswith("__base") else b for b in items]
    # F2 (review): refuse a wrong-mode delta dir instead of silently
    # steering A2 specs with A1 vectors (filenames are mode-agnostic).
    receipt_p = ddir / "build_receipt.json"
    if not receipt_p.is_file():
        print(f"refused: delta dir {ddir} has no build_receipt.json "
              "(cannot verify --mode A2 provenance)")
        return 2
    try:
        dparams = json.loads(receipt_p.read_text()).get("params", {})
    except Exception as exc:  # noqa: BLE001
        print(f"refused: unreadable delta build receipt: {exc}")
        return 2
    if dparams.get("mode") != "A2" or int(dparams.get("k", -1)) != 1 \
            or dparams.get("layers") != [12]:
        print(f"refused: delta dir is not an A2 k=1 L12 build: params={dparams}")
        return 2
    for b in bases:
        f = ddir / f"delta_{b}_L12.npz"
        if not f.is_file():
            print(f"refused: missing A2 delta file {f}")
            return 2
        if not (Path(CAP_OUT) / f"{b}__capture.npz").is_file():
            print(f"refused: missing donor capture for {b}")
            return 2
    donors = {b: f"{CAP_OUT}/{b}__capture.npz" for b in bases}
    (stage / "items_hosts_a2.json").write_text(json.dumps(items) + "\n")
    smoke, batch = [], []
    for cell, (vectors, alpha, layer_no, mode, k, sign, target, ikey) in CELLS.items():
        layer = f"transformer.layers.{layer_no}"
        delta_files = {b: f"{ddir}/delta_{b}_L{layer_no}.npz" for b in bases}
        spec = {
            "schema": "upb-activation-patch/1",
            "name": f"a2-{cell.lower()}-l{layer_no}-a{alpha}-{'_'.join(vectors)}",
            "checkpoint": CKPT,
            "donor_checkpoint": CKPT,
            "donor_captures": donors,
            "direction": {"target": target, "donor": "mod" if target == "host" else "host"},
            "anchored": {"mode": mode, "k": k},
            "steering": {"delta_files": delta_files, "vectors": vectors,
                         "coordinate_system": "symbol", "sign": sign},
            "sites": [{"layer": layer, "alpha": alpha}],
            "note": (f"Track C A2 {cell} (SUPERVISED_TRACK sec.68) "
                     f"vectors={vectors} alpha={alpha} L{layer_no} mode={mode} k={k} sign={sign}"),
        }
        spec_name = f"spec_a2_{cell}.json"
        (stage / spec_name).write_text(
            json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
        out_run = f"/home/gabriele/upb-runtime/exp/nc1/A2-{cell}-L{layer_no}-a{alpha}"
        cmd = (
            f"UPB_STAGE_ESTIMATE_H=0.2 {PY} $HOME/upb/experiments/prosody/activation_patching.py"
            f" --spec {stage}/{spec_name} --checkpoint {CKPT} --panel {PANEL}"
            f" --items {stage}/items_{ikey}_a2.json --out-dir {out_run}"
            f" --model-dir {MODEL_DIR} --pocket-root {POCKET} --phoneme-root {PHON}"
            f" --evaluator {EVAL} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {RESULT_SNIPPET}"
        )
        entry = {"id": f"SA-E1-DGX-A2-{cell}-1", "command": cmd, "status": "PENDING",
                 "depends": [], "pass_statuses": ["COMPLETE"],
                 "expect": {"version": 1, "stages": [{"name": "patch", "nonempty": [
                     out_run + "/patch_run.json", out_run + "/PATCHED.json"]}]}}
        (smoke if cell == "C9" else batch).append(entry)
    (out_dir / "a2_smoke_entries.json").write_text(json.dumps(smoke, indent=1) + "\n")
    (out_dir / "a2_batch_entries.json").write_text(json.dumps(batch, indent=1) + "\n")
    print(f"built: smoke {len(smoke)}, batch {len(batch)} entries; pairs={len(bases)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

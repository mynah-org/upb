#!/usr/bin/env python3
"""§57 capture entry: clones SA-E1-DGX-CAPTURE-PV-SMOKE2 shape (PASS precedent)
with PT nasal pairs panel, TRIM25P-S11 checkpoint, --layers transformer.layers.*
(D3 patching precedent), EMA weights, true language mode (defaults)."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
WRITER = ("; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,"
          "\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)'")
OUT_DIR = "/home/gabriele/upb-runtime/exp/nc1/PTPATCH-CAPTURE-S11"
entry = {
    "id": "SA-E1-DGX-PTPATCH-CAPTURE-S11",
    "command": (
        "UPB_STAGE_ESTIMATE_H=0.3 /home/gabriele/mynah-s2s/.venv-v2/bin/python "
        "$HOME/upb/experiments/prosody/activation_capture.py "
        "--checkpoint $HOME/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S11/train/checkpoint_000500.pt "
        "--panel $HOME/upb-runtime/staging-ptpatch/pt_nasal_pairs.jsonl "
        "--layers transformer.layers.* --weights ema "
        f"--out-dir {OUT_DIR} "
        "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
        "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
        "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
        "--evaluator $HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py "
        f"> {{run_dir}}/gen.log 2>&1{WRITER} {{run_dir}}/gen.log $rc {{run_dir}}/results.json; exit $rc"
    ),
    "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"],
    "timeout_s": 3600,
    "gpu_h": 0.3,
    "expect": {"version": 1, "stages": [
        {"name": "instrument", "nonempty": [f"{OUT_DIR}/instrument.json"]}]},
    "status": "PENDING",
}
p = HERE / "PTPATCH_CAPTURE_ENTRY.json"
p.write_text(json.dumps([entry], indent=1) + "\n")
print("wrote", p, entry["id"], entry["gpu_h"])

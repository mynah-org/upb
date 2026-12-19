#!/usr/bin/env python3
"""EOS-dump entries for SEQSTEP4AR-S23 diagnose-first (dgx2). Clones the PASS
SA-E1-DGX2-EOSDUMP-PT-pv11 shape with repo eos_dump path (hash 0505272c ==
staging-night3 copy, verified 2026-12-19). Regimes: PV seed11, PV seed29
(caps-spike seed), AR seed11 (ar500 panel). Diagnose-only: no fit authorised
by these dumps alone (eos_repair gates fit behind PATHOLOGY)."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
WRITER = ("; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,"
          "\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)'")
CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP4AR-S23/train/checkpoint_000500.pt"
BASE_OUT = "/home/gabriele/upb-runtime/exp/nc1/EOSDUMP-SEQSTEP4AR-S23"
PV_PANEL = "/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
AR_PANEL = "/home/gabriele/upb-runtime/staging-step4/ar500_eval_manifest.jsonl"


def entry(tag, panel, seed):
    out = f"{BASE_OUT}/{tag}"
    return {
        "id": f"SA-E1-DGX2-EOSDUMP-STEP4AR-{tag}",
        "command": (
            f"mkdir -p {BASE_OUT} && HF_HOME=$HOME/upb-runtime/hf-cache "
            "/home/gabriele/mynah-s2s/.venv-v2/bin/python "
            "$HOME/upb/experiments/r9/next/eos_dump.py "
            "$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py "
            f"--checkpoint {CKPT} "
            "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
            "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
            "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
            f"--cpe-root $HOME/upb/runtime/cpe --manifest {panel} --out {out} "
            f"--cfg 2 --seed {seed} --lang-mode true --unknown-language null --weights ema "
            "--min-seconds 0 --max-seconds 30 --eos-threshold 1000000000 --eos-countdown 1 "
            f"> {{run_dir}}/gen.log 2>&1{WRITER} {{run_dir}}/gen.log $rc {{run_dir}}/results.json; exit $rc"
        ),
        "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"],
        "fail_statuses": ["FAILED"],
        "timeout_s": 3600,
        "gpu_h": 0.2,
        "expect": {"version": 1, "stages": [
            {"name": "dump", "nonempty": [f"{out}/eos_dump.json"]}]},
        "status": "PENDING",
    }


entries = [entry("pv11", PV_PANEL, 11), entry("pv29", PV_PANEL, 29), entry("ar11", AR_PANEL, 11)]
p = HERE / "EOSDUMP_STEP4AR_ENTRIES.json"
p.write_text(json.dumps(entries, indent=1) + "\n")
print("wrote", p, [e["id"] for e in entries])

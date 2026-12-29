#!/usr/bin/env python3
"""Torture battery evaluation entries (TORTURE_SPEC v1): controller OFF/ON over
panel_torture.jsonl (308 held-out items), seeds 11+29, D3A3000-EMA.
ON uses controller_gen.py defaults (v1 config: winsorized causal-p90 activity,
hangover 12f, min_active 8, min_frames 16, no EOS veto); ONF (hangover 25 +
veto -8) was measured separately on CTRL94 and is not re-run here.
usage (worker): python3 build_torture_entries.py -> verified JSON on stdout.
Stored command form: {run_dir} single, literal braces doubled (worker format pass).
"""
import json, sys
sys.path.insert(0, "/home/gabriele/upb")
from experiments.nc1.clone_guard import verify_entry_before_queue
EVAL = "$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py"
CK = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
ENC = "/home/gabriele/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/upbn/encoder.py"
def entry(eid, tag, ctrl, seed):
    out = f"/home/gabriele/upb-runtime/exp/nc1/N28TORTURE/{tag}{seed}"
    cmd = (f"HF_HOME=$HOME/upb-runtime/hf-cache UPB_CTRL={ctrl} /home/gabriele/mynah-s2s/.venv-v2/bin/python "
           f"/home/gabriele/upb-runtime/staging-night28/controller_gen.py {EVAL} {out}/diag "
           f"--checkpoint {CK} --model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
           f"--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
           f"--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
           f"--cpe-root $HOME/upb/runtime/cpe "
           f"--manifest /home/gabriele/upb-runtime/staging-night28/panel_torture.jsonl --out {out}/ev "
           f"--cfg 2 --seed {seed} --lang-mode true --unknown-language null --weights ema "
           f"--min-seconds 0 --max-seconds 30 --max-frames 375 --eos-threshold -1.0 --eos-countdown 1 "
           f"> __RUN_DIR__/gen.log 2>&1; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
           f"json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)' "
           f"__RUN_DIR__/gen.log $rc __RUN_DIR__/results.json; exit $rc")
    cmd = cmd.replace("{", "{{").replace("}", "}}").replace("__RUN_DIR__", "{run_dir}")
    return {"id": eid, "command": cmd, "pass_statuses": ["COMPLETE"],
            "result_file": "{run_dir}/results.json", "timeout_s": 3600,
            "hypothesis": "Torture battery v1: controller OFF/ON paired over 308 held-out items, seeds 11/29, D3A3000-EMA",
            "status": "PENDING"}
out = []
for tag, ctrl in (("off", 0), ("on", 1)):
    for seed in (11, 29):
        e = entry(f"SA-N28-TORTURE{tag.upper()}-S{seed}-R2", tag, ctrl, seed)
        assert "{run_dir}" in e["command"] and "{{run_dir}}" not in e["command"]
        verify_entry_before_queue(e, CK, bundle_encoder_path=ENC, repo_dir="/home/gabriele/upb", home="/home/gabriele")
        print("verified", e["id"], file=sys.stderr)
        out.append(e)
print(json.dumps(out))

#!/usr/bin/env python3
"""§60 B3b completion entries (run ON dgx2):
- EOS dump entries PV11/PT11 for checkpoint_002000 (eos_dump.py pattern).
- PV extra-seed GEN/SCORE clones (53/59/61/67/71) from the PASS B3b PV47
  entries with the §59 expect-glob defect FIXED and asserted: expect
  stage name audio_s<seed> and glob *__s<seed>.wav must match --seed.
usage: build_b3eos.py QUEUE.json OUT.json"""
import json
import sys
from pathlib import Path

QUEUE, OUT = sys.argv[1], sys.argv[2]
q = json.load(open(QUEUE))
items = q["entries"] if isinstance(q, dict) else q
by_id = {e["id"]: e for e in items}
HOME = "/home/gabriele"
WRITER = ("; rc=$?; python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,"
          "\"log\":sys.argv[1]}},open(sys.argv[3],\"w\"),indent=1)'")
CKPT = f"{HOME}/upb-runtime/exp/nc1/SEQSTEP5B3AR-S23/train/checkpoint_002000.pt"
PV_PANEL = f"{HOME}/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
PT_PANEL = f"{HOME}/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl"
DROP = ("started_at", "finished_at", "run_id", "result_sha256", "returncode",
        "raw_status", "taxonomy", "artifact_state", "verified",
        "verify_report", "worker_host")


def dump_entry(panel, tag):
    base = f"{HOME}/upb-runtime/exp/nc1/EOSDUMP-S59-B3"
    out = f"{base}/{tag}"
    return {
        "id": f"SA-E1-DGX2-EOSDUMP-S59-B3-{tag}",
        "command": (
            f"mkdir -p {base} && HF_HOME=$HOME/upb-runtime/hf-cache "
            "/home/gabriele/mynah-s2s/.venv-v2/bin/python "
            "$HOME/upb/experiments/r9/next/eos_dump.py "
            "$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py "
            f"--checkpoint {CKPT} "
            "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
            "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
            "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
            f"--cpe-root $HOME/upb/runtime/cpe --manifest {panel} --out {out} "
            "--cfg 2 --seed 11 --lang-mode true --unknown-language null --weights ema "
            "--min-seconds 0 --max-seconds 30 --eos-threshold 1000000000 --eos-countdown 1 "
            f"> {{run_dir}}/gen.log 2>&1{WRITER} {{run_dir}}/gen.log $rc {{run_dir}}/results.json; exit $rc"
        ),
        "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"],
        "timeout_s": 3600, "gpu_h": 0.2,
        "expect": {"version": 1, "stages": [
            {"name": "dump", "nonempty": [f"{out}/eos_dump.json"]}]},
        "status": "PENDING",
    }


entries = [dump_entry(PV_PANEL, "pv11"), dump_entry(PT_PANEL, "pt11")]
gen0 = by_id["SA-E1-DGX2-SEQSTEP5B3AR-23-PV47-GEN"]
sco0 = by_id["SA-E1-DGX2-SEQSTEP5B3AR-23-PV47-SCORE"]
assert gen0.get("status") == "PASS" and sco0.get("status") == "PASS", (gen0.get("status"), sco0.get("status"))
for seed in (53, 59, 61, 67, 71):
    for src_e, kind in ((gen0, "GEN"), (sco0, "SCORE")):
        s = json.dumps(src_e)
        s = s.replace("SEQSTEP5B3AR-S23PV47-EMA", f"SEQSTEP5B3AR-S23PV47S{seed}-EMA")
        s = s.replace(f"PV47-{kind}", f"PV47S{seed}-{kind}")
        s = s.replace("__s47.wav", f"__s{seed}.wav").replace(
            '"audio_s47"', f'"audio_s{seed}"')
        if kind == "GEN":
            assert "--seed 47" in s
            s = s.replace("--seed 47", f"--seed {seed}")
        e = json.loads(s)
        ds = json.dumps(e)
        assert "__s47" not in ds and "audio_s47" not in ds, (seed, kind)
        if kind == "GEN":
            assert f"__s{seed}.wav" in ds and f"audio_s{seed}" in ds, (seed, kind)
        if kind == "GEN":
            assert f"--seed {seed}" in e["command"]
            assert "checkpoint_002000.pt" in e["command"]
        if kind == "SCORE":
            e["depends"] = [f"SA-E1-DGX2-SEQSTEP5B3AR-23-PV47S{seed}-GEN"]
        for k in DROP:
            e.pop(k, None)
        e["status"] = "PENDING"
        entries.append(e)
Path(OUT).write_text(json.dumps(entries, indent=1) + "\n")
print("wrote", OUT, len(entries))
for e in entries:
    print(e["id"])

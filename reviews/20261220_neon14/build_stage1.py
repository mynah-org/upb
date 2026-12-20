#!/usr/bin/env python3
"""§59 Stage-1 entries (run ON the target worker):
- PV extra gen-seeds 53/59/61/67/71 cloned from that worker's PASS PV47
  GEN/SCORE entries (run-dir token + --seed renamed per seed).
- EOS dump entries (eos_dump.py pattern from make_eosdump_entries.py)
  for PV11/PT11 on this worker's checkpoints.
usage: build_stage1.py QUEUE.json OUT.json   (worker inferred from paths)
Writes JSON list; prints ids. Fail-closed asserts on source transforms.
"""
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

SEEDS = [53, 59, 61, 67, 71]
PV_PANEL = f"{HOME}/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
PT_PANEL = f"{HOME}/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl"


def pv_seed_entries(src_gen_id, src_score_id, tok_old, tok_new_tmpl, id_old_tmpl):
    gen0, sco0 = by_id[src_gen_id], by_id[src_score_id]
    out = []
    for s in SEEDS:
        tok_new = tok_new_tmpl.format(seed=s)
        g = json.loads(json.dumps(gen0).replace(tok_old, tok_new))
        assert f"--seed {s}" not in g["command"]
        g["command"] = g["command"].replace("--seed 47", f"--seed {s}")
        assert f"--seed {s}" in g["command"]
        g["id"] = id_old_tmpl.format(seed=s, kind="GEN")
        base = g["id"].rsplit("-", 1)[0]
        g["status"] = "PENDING"
        for k in ("started_at", "finished_at", "run_id", "result_sha256",
                  "returncode", "raw_status", "taxonomy", "artifact_state",
                  "verified", "verify_report", "worker_host"):
            g.pop(k, None)
        sc = json.loads(json.dumps(sco0).replace(tok_old, tok_new))
        sc["id"] = id_old_tmpl.format(seed=s, kind="SCORE")
        sc["depends"] = [g["id"]]
        sc["status"] = "PENDING"
        for k in ("started_at", "finished_at", "run_id", "result_sha256",
                  "returncode", "raw_status", "taxonomy", "artifact_state",
                  "verified", "verify_report", "worker_host"):
            sc.pop(k, None)
        out += [g, sc]
    return out


def dump_entry(wtag, arm_tag, ckpt, panel, seed, tag):
    base = f"{HOME}/upb-runtime/exp/nc1/EOSDUMP-S59-{arm_tag}"
    out = f"{base}/{tag}"
    return {
        "id": f"SA-E1-{wtag}-EOSDUMP-S59-{arm_tag}-{tag}",
        "command": (
            f"mkdir -p {base} && HF_HOME=$HOME/upb-runtime/hf-cache "
            "/home/gabriele/mynah-s2s/.venv-v2/bin/python "
            "$HOME/upb/experiments/r9/next/eos_dump.py "
            "$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py "
            f"--checkpoint {ckpt} "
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


# Worker selected by which source PV47 entries exist in this queue.
if "SA-E1-DGX2-SEQSTEP5A1AR-23-PV47-GEN-R2" in by_id:
    WTAG = "DGX2"
    entries = pv_seed_entries(
        "SA-E1-DGX2-SEQSTEP5A1AR-23-PV47-GEN-R2",
        "SA-E1-DGX2-SEQSTEP5A1AR-23-PV47-SCORE-R2",
        "S23PV47-R2-EMA", "S23PV47S{seed}-R2-EMA",
        "SA-E1-DGX2-SEQSTEP5A1AR-23-PV47S{seed}-{kind}")
    PAR = f"{HOME}/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"
    A1 = f"{HOME}/upb-runtime/exp/nc1/SEQSTEP5A1AR-S23/train/checkpoint_001000.pt"
    entries += [
        dump_entry(WTAG, "PAR", PAR, PV_PANEL, 11, "pv11"),
        dump_entry(WTAG, "PAR", PAR, PT_PANEL, 11, "pt11"),
        dump_entry(WTAG, "A1", A1, PV_PANEL, 11, "pv11"),
        dump_entry(WTAG, "A1", A1, PT_PANEL, 11, "pt11"),
    ]
elif "SA-E1-DGX-SEQSTEP5A2AR-23-PV47-GEN" in by_id:
    WTAG = "DGX"
    entries = pv_seed_entries(
        "SA-E1-DGX-SEQSTEP5A2AR-23-PV47-GEN",
        "SA-E1-DGX-SEQSTEP5A2AR-23-PV47-SCORE",
        "S23PV47-EMA", "S23PV47S{seed}-EMA",
        "SA-E1-DGX-SEQSTEP5A2AR-23-PV47S{seed}-{kind}")
    A2 = f"{HOME}/upb-runtime/exp/nc1/SEQSTEP5A2AR-S23/train/checkpoint_000500.pt"
    entries += [
        dump_entry(WTAG, "A2", A2, PV_PANEL, 11, "pv11"),
        dump_entry(WTAG, "A2", A2, PT_PANEL, 11, "pt11"),
    ]
else:
    raise SystemExit("no source PV47 entries found in queue (fail-closed)")

Path(OUT).write_text(json.dumps(entries, indent=1) + "\n")
print("wrote", OUT, len(entries))
for e in entries:
    print(e["id"])

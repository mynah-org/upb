#!/usr/bin/env python3
"""Build D3b (3000-step, PT-context-expanded replay) entries for dgx2.

Run on dgx2 via cpu.sh: build_d3b.py QUEUE.json OUT.json
Transforms B3b (SEQSTEP5B3AR-S23) entries: token -> SEQSTEP5D3BAR,
steps 2000->3000, save-every LIST incl 2500, replay manifest ->
d3b_expand/replay_d3b.jsonl (asserted), curve C500/C1000 kept +
C1500 retargeted C2000 + C2500 cloned, EOS dumps at 3000 only.
Identical schedule/recipe to D3a otherwise (matched pair).
"""
import json
import sys

src_path, out_path = sys.argv[1], sys.argv[2]
q = json.load(open(src_path))
REPLAY_NEW = "/home/gabriele/upb-runtime/staging-step4/d3b_expand/replay_d3b.jsonl"
REPLAY_OLD = "replay_pvdeespt_trim.jsonl"

b3 = {e["id"]: e for e in q if "SEQSTEP5B3AR-S23" in e["id"]}
assert b3, "no B3b entries"

SNIPPET = ("exit $rc")


def xform(e):
    s = json.dumps(e)
    s = s.replace("SEQSTEP5B3AR", "SEQSTEP5D3BAR")
    s = s.replace("{run_dir}/result.json", "{run_dir}/results.json")
    e = json.loads(s)
    e["status"] = "PENDING"
    e["pass_statuses"] = ["COMPLETE"]
    for k in ("run_id", "started_at", "finished_at", "returncode", "raw_status",
              "taxonomy", "artifact_state", "result_sha256", "dispatch_warning"):
        e.pop(k, None)
    e["depends"] = [d.replace("SEQSTEP5B3AR", "SEQSTEP5D3BAR") for d in (e.get("depends") or [])]
    return e


KEEP = ["TRAIN", "DE500-GEN", "DE500-SCORE", "ES500-GEN", "ES500-SCORE",
        "PT500-GEN", "PT500-SCORE", "AR500-GEN", "AR500-SCORE",
        "PV500-GEN", "PV500-SCORE", "PV47-GEN", "PV47-SCORE"]
picked = []
for suf in KEEP:
    src = [e for e in b3.values() if e["id"].endswith(f"-23-{suf}")]
    assert len(src) == 1, (suf, [e["id"] for e in src])
    picked.append(xform(src[0]))

# curve entries do not exist for B3b (2000-only saves); clone AR500 GEN shape from D3a pattern via B3 AR500 panels is wrong-step; instead build curve entries from AR500-GEN template with ckpt substitution (asserted below)
train = [e for e in picked if e["id"].endswith("TRAIN")][0]
cmd = train["command"]
assert "--steps 2000" in cmd and "--seed 23" in cmd, cmd[:300]
cmd = cmd.replace("--steps 2000", "--steps 3000")
assert "--save-every" in cmd
import re
cmd = re.sub(r"--save-every \S+", "--save-every 500,1000,1500,2000,2500,3000", cmd)
assert "--save-every 500,1000,1500,2000,2500,3000" in cmd
assert REPLAY_OLD in cmd, cmd[:400]
cmd = cmd.replace(REPLAY_OLD, "d3b_expand/replay_d3b.jsonl")
assert "d3b_expand/replay_d3b.jsonl" in cmd
train["command"] = cmd
for e in picked:
    if "--replay-manifest" in e["command"] or "replay" in e["command"]:
        pass
# panels don't take replay manifest; only train does. assert no old replay path remains anywhere:
for e in picked:
    assert REPLAY_OLD not in e["command"], e["id"]

ar_gen = [e for e in picked if e["id"].endswith("AR500-GEN")][0]
ar_score = [e for e in picked if e["id"].endswith("AR500-SCORE")][0]
train_id = train["id"]
for step in (500, 1000, 2000, 2500):
    ck = f"checkpoint_{step:06d}.pt"
    for suf, tmpl in (("GEN", ar_gen), ("SCORE", ar_score)):
        e = json.loads(json.dumps(tmpl))
        tag = f"AR500C{step}"
        e["id"] = e["id"].replace("AR500", tag)
        e["command"] = e["command"].replace("SEQSTEP5D3BAR-S23AR-EMA", f"SEQSTEP5D3BAR-S23AR-C{step}-EMA")
        if suf == "GEN":
            assert "checkpoint_002000.pt" in e["command"], e["command"][:300]
            e["command"] = e["command"].replace("checkpoint_002000.pt", ck)
            assert ck in e["command"]
        e["depends"] = [train_id]
        picked.append(e)

# EOS dumps at 3000 (pv11/pt11)
EVAL = ("$HOME/upb-runtime/pinned/"
        "eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/"
        "eval_upb_native.py")
for regime, manifest in (("pv11", "/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"),
                         ("pt11", "/home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl")):
    outdir = f"/home/gabriele/upb-runtime/exp/nc1/EOSDUMP-S61-D3B-C3000/{regime}"
    ck = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3BAR-S23/train/checkpoint_003000.pt"
    dump_cmd = (
        f"mkdir -p {outdir} && HF_HOME=$HOME/upb-runtime/hf-cache "
        f"/home/gabriele/mynah-s2s/.venv-v2/bin/python $HOME/upb/experiments/r9/next/eos_dump.py "
        f"{EVAL} --checkpoint {ck} "
        "--model-dir $HOME/fable-upb-staging/regression/upb_native/english24l "
        "--pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts "
        "--phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote "
        "--cpe-root $HOME/upb/runtime/cpe "
        f"--manifest {manifest} --out {outdir} --cfg 2 --seed 11 --lang-mode true "
        "--unknown-language null --weights ema --min-seconds 0 --max-seconds 30 "
        "--eos-threshold 1000000000 --eos-countdown 1 > {run_dir}/gen.log 2>&1; rc=$?; "
        "python3 -c 'import json,sys; r=int(sys.argv[2]); "
        "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
        "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json; exit $rc"
    )
    picked.append({"id": f"SA-E1-DGX2-EOSDUMP-S61-D3B-C3000-{regime}", "command": dump_cmd,
                   "status": "PENDING", "depends": [train_id], "pass_statuses": ["COMPLETE"],
                   "expect": {"version": 1, "stages": [{"name": "dump", "nonempty": [f"{outdir}/eos_dump.json"]}]}})

assert len({e["id"] for e in picked}) == len(picked)
ids = {e["id"] for e in picked}
for e in picked:
    for d in e["depends"]:
        assert d in ids, (e["id"], d)
json.dump(picked, open(out_path, "w"), indent=1)
print("built D3b entries:", len(picked))
for e in picked:
    print(e["id"])

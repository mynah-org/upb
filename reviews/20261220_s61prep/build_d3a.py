#!/usr/bin/env python3
"""Build R1 EOS dumps + D3a (3000-step dose-only) entries for dgx.

Run on dgx via cpu.sh: build_d3a.py QUEUE.json OUT.json
Transforms R1 (run1 full set) entries: seed 11->23 (train only),
steps 2000->3000, save-every LIST 500,1000,1500,2000,2500,3000 (exact
B3b recipe otherwise: warmup 100, lr_min_ratio 1.0 constant LR),
dirs SEQSTEP5R1AR->SEQSTEP5D3AAR. Curve: C500/C1000 kept, C1500
retargeted C2000, C2500 cloned. EOS dumps: R1@2000 (pv11/pt11) first,
then D3a at 1000/2000/3000 depending on D3a TRAIN. All asserts fail-closed.
"""
import json
import sys

src_path, out_path = sys.argv[1], sys.argv[2]
q = json.load(open(src_path))

SNIPPET_TAIL = "exit $rc"
EVAL = ("$HOME/upb-runtime/pinned/"
        "eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/"
        "eval_upb_native.py")


def dump_entry(eid, ckpt, outdir, manifest, depends):
    cmd = (
        f"mkdir -p {outdir} && HF_HOME=$HOME/upb-runtime/hf-cache "
        f"/home/gabriele/mynah-s2s/.venv-v2/bin/python $HOME/upb/experiments/r9/next/eos_dump.py "
        f"{EVAL} --checkpoint {ckpt} "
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
    return {"id": eid, "command": cmd, "status": "PENDING", "depends": depends,
            "pass_statuses": ["COMPLETE"],
            "expect": {"version": 1, "stages": [{"name": "dump", "nonempty": [f"{outdir}/eos_dump.json"]}]}}


PV_MANIFEST = "/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
PT_MANIFEST = "/home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl"
entries = []

# Part A: R1@2000 EOS dumps (seed-11 EOS anchor, Neon Q2)
r1_ckpt = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5R1AR-S11/train/checkpoint_002000.pt"
for regime, manifest in (("pv11", PV_MANIFEST), ("pt11", PT_MANIFEST)):
    entries.append(dump_entry(f"SA-E1-DGX-EOSDUMP-S60-R1-{regime}", r1_ckpt,
                              f"/home/gabriele/upb-runtime/exp/nc1/EOSDUMP-S60-R1/{regime}",
                              manifest, []))

# Part B: D3a from R1 run1 entries
r1 = {e["id"]: e for e in q if "SEQSTEP5R1AR-11-" in e["id"]}
assert r1, "no R1 entries found"


def xform(e, curve_map=None):
    s = json.dumps(e)
    s = s.replace("SEQSTEP5R1AR", "SEQSTEP5D3AAR")
    s = s.replace("SEQSTEP5D3AAR-S11", "SEQSTEP5D3AAR-S23")
    s = s.replace("{run_dir}/result.json", "{run_dir}/results.json")
    e = json.loads(s)
    e["status"] = "PENDING"
    e["pass_statuses"] = ["COMPLETE"]
    for k in ("run_id", "started_at", "finished_at", "returncode", "raw_status",
              "taxonomy", "artifact_state", "result_sha256", "dispatch_warning"):
        e.pop(k, None)
    e["depends"] = [d.replace("SEQSTEP5R1AR", "SEQSTEP5D3AAR").replace("-11-", "-23-")
                    for d in (e.get("depends") or [])]
    return e


KEEP = ["TRAIN", "DE500-GEN", "DE500-SCORE", "ES500-GEN", "ES500-SCORE",
        "PT500-GEN", "PT500-SCORE", "AR500-GEN", "AR500-SCORE",
        "PV500-GEN", "PV500-SCORE", "PV47-GEN", "PV47-SCORE",
        "AR500C500-GEN", "AR500C500-SCORE", "AR500C1000-GEN", "AR500C1000-SCORE",
        "AR500C1500-GEN", "AR500C1500-SCORE"]
picked = []
for suf in KEEP:
    src = [e for e in r1.values() if e["id"].endswith(f"-11-{suf}")]
    assert len(src) == 1, (suf, [e["id"] for e in src])
    e = xform(src[0])
    e["id"] = e["id"].replace("-11-", "-23-")
    picked.append(e)

by_id = {e["id"]: e for e in picked}
train_id = [i for i in by_id if i.endswith("TRAIN")][0]
train = by_id[train_id]
cmd = train["command"]
assert "--steps 2000" in cmd and "--seed 11" in cmd and "--save-every 500" in cmd, cmd[:400]
cmd = cmd.replace("--steps 2000", "--steps 3000")
cmd = cmd.replace("--seed 11", "--seed 23")
cmd = cmd.replace("--save-every 500", "--save-every 500,1000,1500,2000,2500,3000")
assert "--steps 3000" in cmd and "--seed 23" in cmd
assert "--save-every 500,1000,1500,2000,2500,3000" in cmd
train["command"] = cmd

# Curve retarget: C1500 -> C2000, clone -> C2500
def retarget(tag_from, tag_to, ck_from, ck_to):
    for suf in ("GEN", "SCORE"):
        old = [e for e in picked if f"{tag_from}-{suf}" in e["id"]]
        assert len(old) == 1, (tag_from, suf)
        e = old[0]
        e["id"] = e["id"].replace(tag_from, tag_to)
        e["command"] = e["command"].replace(ck_from, ck_to)
        e["command"] = e["command"].replace(tag_from.replace("AR500", "AR-"), tag_to.replace("AR500", "AR-"))
        if suf == "GEN":
            assert ck_to in e["command"], e["id"]
            assert tag_to.replace("AR500", "AR-") in e["command"], e["id"]
        e["depends"] = [d.replace(tag_from, tag_to) for d in e["depends"]]

retarget("AR500C1500", "AR500C2000", "checkpoint_001500.pt", "checkpoint_002000.pt")
for suf in ("GEN", "SCORE"):
    src = [e for e in picked if f"AR500C2000-{suf}" in e["id"]][0]
    clone = json.loads(json.dumps(src))
    clone["id"] = src["id"].replace("AR500C2000", "AR500C2500")
    clone["command"] = (src["command"].replace("checkpoint_002000.pt", "checkpoint_002500.pt")
                        .replace("AR-C2000-EMA", "AR-C2500-EMA"))
    assert "AR-C2500-EMA" in clone["command"], clone["id"]
    if suf == "GEN":
        assert "checkpoint_002500.pt" in clone["command"], clone["id"]
    clone["depends"] = [d.replace("AR500C2000", "AR500C2500") for d in src["depends"]]
    picked.append(clone)

# checkpoint asserts for curve GENs
for e in picked:
    for tag, ck in (("AR500C500", "checkpoint_000500.pt"), ("AR500C1000", "checkpoint_001000.pt"),
                    ("AR500C2000", "checkpoint_002000.pt"), ("AR500C2500", "checkpoint_002500.pt")):
        if tag in e["id"] and e["id"].endswith("GEN"):
            assert ck in e["command"], (e["id"], ck)

ids = {e["id"] for e in picked}
for e in picked:
    for d in e["depends"]:
        assert d in ids, (e["id"], d)
entries.extend(picked)

# Part C: D3a EOS dumps at 1000/2000/3000 (depend on train)
for step in (1000, 2000, 3000):
    ck = f"/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_{step:06d}.pt"
    for regime, manifest in (("pv11", PV_MANIFEST), ("pt11", PT_MANIFEST)):
        entries.append(dump_entry(
            f"SA-E1-DGX-EOSDUMP-S61-D3A-C{step}-{regime}", ck,
            f"/home/gabriele/upb-runtime/exp/nc1/EOSDUMP-S61-D3A-C{step}/{regime}",
            manifest, [train_id]))

assert len({e["id"] for e in entries}) == len(entries)
json.dump(entries, open(out_path, "w"), indent=1)
print("built entries:", len(entries))
for e in entries:
    print(e["id"], e.get("depends"))

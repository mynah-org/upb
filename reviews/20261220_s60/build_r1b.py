#!/usr/bin/env python3
"""Build R1B lean retrain entries from the dgx §60 R1 queue entries.

Run on dgx via cpu.sh: build_r1b.py QUEUE.json OUT.json
Fixes vs R1: --save-every is a step LIST (500,1000,1500,2000), not a period
(R1 run1 saved only 500/2000; curve GENs at 1000/1500 failed closed).
Lean subset: TRAIN + PT@2000 + AR@2000 panels + AR curve 500/1000/1500.
Also fixes worker result naming (results.json + pass_statuses COMPLETE).
Fail-closed asserts on every rename and checkpoint step.
"""
import json
import sys

src_path, out_path = sys.argv[1], sys.argv[2]
q = json.load(open(src_path))
r1 = [e for e in q if "SEQSTEP5R1AR" in e["id"]]
assert len(r1) == 19, len(r1)

KEEP_SUFFIXES = ("-TRAIN", "-PT500-GEN", "-PT500-SCORE",
                 "-AR500-GEN", "-AR500-SCORE",
                 "-AR500C500-GEN", "-AR500C500-SCORE",
                 "-AR500C1000-GEN", "-AR500C1000-SCORE",
                 "-AR500C1500-GEN", "-AR500C1500-SCORE")


def xform(e):
    s = json.dumps(e)
    s = s.replace("SEQSTEP5R1AR", "SEQSTEP5R1BAR")
    s = s.replace("{run_dir}/result.json", "{run_dir}/results.json")
    e = json.loads(s)
    e["status"] = "PENDING"
    e["pass_statuses"] = ["COMPLETE"]
    for k in ("run_id", "started_at", "finished_at", "returncode", "raw_status",
              "taxonomy", "artifact_state", "result_sha256", "dispatch_warning"):
        e.pop(k, None)
    return e


picked = []
for e in r1:
    if any(e["id"].endswith(suf) for suf in KEEP_SUFFIXES):
        picked.append(xform(e))
assert len(picked) == len(KEEP_SUFFIXES), [e["id"] for e in picked]

by_id = {e["id"]: e for e in picked}
train = by_id[[i for i in by_id if i.endswith("TRAIN")][0]]
cmd = train["command"]
assert "--save-every 500" in cmd, cmd[:300]
cmd = cmd.replace("--save-every 500", "--save-every 500,1000,1500,2000")
assert "--save-every 500,1000,1500,2000" in cmd
assert "--seed 11" in cmd and "--steps 2000" in cmd
train["command"] = cmd

for e in picked:
    deps = e.get("depends") or []
    e["depends"] = [d.replace("SEQSTEP5R1AR", "SEQSTEP5R1BAR") for d in deps]
    for d in e["depends"]:
        assert d in by_id, (e["id"], d)

curve_steps = {"AR500C500": "checkpoint_000500.pt", "AR500C1000": "checkpoint_001000.pt",
               "AR500C1500": "checkpoint_001500.pt"}
for e in picked:
    for tag, ck in curve_steps.items():
        if tag in e["id"] and e["id"].endswith("GEN"):
            assert "SEQSTEP5R1BAR" in e["command"]
            assert ck in e["command"], (e["id"], ck, e["command"][:200])

json.dump(picked, open(out_path, "w"), indent=1)
print("R1B entries", len(picked))
for e in picked:
    print(e["id"], e.get("depends"))

#!/usr/bin/env python3
"""Build §60 R1 replicate entries (train seed 11, save-every 500) from the
B3b entries, plus AR500 curve gens/scores at checkpoint 500/1000/1500.
Fail-closed asserts on every rename (defect classes: wrong checkpoint
step, wrong seed, stale run token). Usage: build_r1.py B3B_ENTRIES OUT.json
"""
import json
import sys

src, outp = sys.argv[1], sys.argv[2]
items = json.load(open(src))
assert isinstance(items, list) and len(items) == 13, len(items)

def xform(e):
    s = json.dumps(e)
    s = s.replace("SEQSTEP5B3AR-S23", "SEQSTEP5R1AR-S11")
    s = s.replace("SEQSTEP5B3AR-23", "SEQSTEP5R1AR-11")
    s = s.replace("SEQSTEP5B3AR", "SEQSTEP5R1AR")
    s = s.replace("SA-E1-DGX2-SEQSTEP5R1AR", "SA-E1-DGX-SEQSTEP5R1AR")
    e = json.loads(s)
    assert "B3AR" not in json.dumps(e), e["id"]
    return e

r1 = [xform(e) for e in items]
for e in r1:
    if "TRAIN" in e["id"]:
        c = e["command"]
        assert "--seed 23" in c and "--steps 2000" in c and "--save-every 2000" in c
        c = c.replace("--seed 23", "--seed 11").replace(
            "--save-every 2000", "--save-every 500")
        e["command"] = c
    e["status"] = "PENDING"

by_id = {e["id"]: e for e in r1}
curve = []
for step in (500, 1000, 1500):
    ck = f"checkpoint_{step:06d}.pt"
    for kind in ("GEN", "SCORE"):
        src_e = by_id[f"SA-E1-DGX-SEQSTEP5R1AR-11-AR500-{kind}"]
        s = json.dumps(src_e)
        s = s.replace("SEQSTEP5R1AR-S11AR-EMA", f"SEQSTEP5R1AR-S11AR-C{step}-EMA")
        s = s.replace("-AR500-GEN", f"-AR500C{step}-GEN").replace(
            "-AR500-SCORE", f"-AR500C{step}-SCORE")
        if kind == "GEN":
            assert "checkpoint_002000.pt" in s
            s = s.replace("checkpoint_002000.pt", ck)
        e = json.loads(s)
        assert f"SEQSTEP5R1AR-S11AR-C{step}-EMA" in json.dumps(e)
        if kind == "GEN":
            assert ck in e["command"], (step, e["command"][:200])
        e["status"] = "PENDING"
        curve.append(e)
out = r1 + curve
json.dump(out, open(outp, "w"), indent=1)
print("R1 entries", len(out))
for e in out:
    print(e["id"], e.get("depends"))

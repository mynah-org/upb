#!/usr/bin/env python3
"""Build §59 B1/B2 queue entries from the §58 A2 draft entries by string
transformation (token/run-name renames only, plus declared changes):
B1 (dgx): 1000 steps (--steps/--save-every 1000), gens point at
checkpoint_001000.pt. B2 (dgx2): ids DGX2, replay manifest -> PTx3 file.
Usage: build_b1b2_entries.py A2_ENTRIES.json OUT_B1.json OUT_B2.json
"""
import json
import sys

src, out_b1, out_b2 = sys.argv[1], sys.argv[2], sys.argv[3]
items = json.load(open(src))
assert isinstance(items, list) and len(items) == 13, len(items)


def build(token, train_fix, gen_fix, id_prefix_fix=None):
    out = []
    for e in items:
        s = json.dumps(e).replace("SEQSTEP5A2AR", token)
        e = json.loads(s)
        if "TRAIN" in e["id"]:
            e["command"] = train_fix(e["command"])
        if "-GEN" in e["id"] or "-GEN-" in e["id"]:
            e["command"] = gen_fix(e["command"])
        e["status"] = "PENDING"
        out.append(e)
    if id_prefix_fix:
        s = json.dumps(out)
        for a, b in id_prefix_fix:
            s = s.replace(a, b)
        out = json.loads(s)
    return out


def b1_train(cmd):
    assert "--steps 500" in cmd and "--save-every 500" in cmd
    return cmd.replace("--steps 500", "--steps 1000").replace(
        "--save-every 500", "--save-every 1000")


def b1_entry_gpu(e):
    return e


b1 = build(
    "SEQSTEP5B1AR",
    b1_train,
    lambda c: c.replace("checkpoint_000500.pt", "checkpoint_001000.pt"),
)
for e in b1:
    if "TRAIN" in e["id"]:
        e["gpu_h"] = 1.2
    assert "checkpoint_000500" not in e["command"] or "TRIM25P" in e["command"].split(
        "checkpoint_000500")[0] or "-GEN" not in e["id"], e["id"]
json.dump(b1, open(out_b1, "w"), indent=1)
print("B1", len(b1), [e["id"] for e in b1[:2]])


def b2_train(cmd):
    assert "replay_pvdeespt_trim.jsonl" in cmd
    return cmd.replace("replay_pvdeespt_trim.jsonl",
                       "replay_pvdeespt_trim_ptx3.jsonl")


b2 = build(
    "SEQSTEP5B2AR",
    b2_train,
    lambda c: c,
    id_prefix_fix=[("SA-E1-DGX-SEQSTEP5B2AR", "SA-E1-DGX2-SEQSTEP5B2AR")],
)
json.dump(b2, open(out_b2, "w"), indent=1)
print("B2", len(b2), [e["id"] for e in b2[:2]])

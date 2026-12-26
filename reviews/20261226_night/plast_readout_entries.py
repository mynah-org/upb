#!/usr/bin/env python3
"""Clone SEQDEES11R E500/DE500 GEN+SCORE entries for the 6 PLAST arms.

Fixes vs the historical templates: expect paths gen_fr500e -> gen_es500/gen_de500
(the fr-clone bug that made SEQDEES11R GENs INCONCLUSIVE and blocked SCOREs).
Inserts each arm's readout chain right after its TRAIN entry, depends wired:
GEN -> TRAIN, SCORE -> GEN. Run-state fields stripped; status PENDING.
Executed on dgx1 against ~/upb-runtime/queues/standalone.json (backup taken).
"""
import copy
import json
import os
import shutil
import sys
import time

QPATH = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/upb-runtime/queues/standalone.json")

STATE_FIELDS = ["started_at", "finished_at", "run_id", "result_sha256",
                "returncode", "raw_status", "taxonomy", "artifact_state",
                "verified", "verify_report", "worker_host", "blocked_at",
                "blocked_by", "blocked_kind", "blocked_origin",
                "blocked_reason"]


def fresh(tmpl, new_id):
    e = copy.deepcopy(tmpl)
    e["id"] = new_id
    e["status"] = "PENDING"
    for f in STATE_FIELDS:
        e.pop(f, None)
    return e


def main():
    q = json.load(open(QPATH))
    by_id = {e["id"]: e for e in q}
    tmpl = {}
    for suffix in ("E500-GEN", "E500-SCORE", "DE500-GEN", "DE500-SCORE"):
        tmpl[suffix] = by_id["SA-E1-DGX-SEQDEES11R-" + suffix]

    trains = [e for e in q if e["id"].startswith("SA-E1-DGX-PLAST-")
              and e["id"].endswith("-TRAIN")]
    assert len(trains) == 6, len(trains)
    assert not any("PLAST" in e["id"] and not e["id"].endswith("-TRAIN")
                   for e in q), "PLAST readout entries already exist"

    new_entries = {}
    for tr in trains:
        # SA-E1-DGX-PLAST-L3-S11-TRAIN
        parts = tr["id"].split("-")  # [SA,E1,DGX,PLAST,L3,S11,TRAIN]
        arm, seed = parts[4], parts[5]
        base = "PLAST-%s-%s" % (arm, seed)
        train_dir = "PLAST-%s-%s/train" % (arm, seed)
        chain = []
        for suffix, old_name, new_name, gen_dir in (
            ("E500-GEN", "SEQDEESR-S11E500-EMA", base + "E500-EMA", "gen_es500"),
            ("E500-SCORE", "SEQDEESR-S11E500-EMA", base + "E500-EMA", "gen_es500"),
            ("DE500-GEN", "SEQDEESR-S11DE500-EMA", base + "DE500-EMA", "gen_de500"),
            ("DE500-SCORE", "SEQDEESR-S11DE500-EMA", base + "DE500-EMA", "gen_de500"),
        ):
            e = fresh(tmpl[suffix], "SA-E1-DGX-%s-%s" % (base, suffix))
            e["command"] = e["command"].replace(old_name, new_name)
            e["command"] = e["command"].replace(
                "exp/nc1/SEQDEESR-S11/train", "exp/nc1/" + train_dir)
            if e.get("expect"):
                e["expect"] = json.loads(
                    json.dumps(e["expect"]).replace(old_name, new_name)
                    .replace("gen_fr500e", gen_dir))
            if suffix.endswith("GEN"):
                e["depends"] = [tr["id"]]
            else:
                e["depends"] = ["SA-E1-DGX-%s-%s-GEN" % (base, suffix.split("-")[0])]
            chain.append(e)
        new_entries[tr["id"]] = chain

    out = []
    for e in q:
        out.append(e)
        out.extend(new_entries.get(e["id"], []))

    ids = [e["id"] for e in out]
    assert len(ids) == len(set(ids)), "duplicate ids"
    idset = set(ids)
    for e in out:
        for d in e.get("depends") or []:
            assert d in idset, (e["id"], d)

    bak = QPATH + ".bak-plastread-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    shutil.copy(QPATH, bak)
    tmp = QPATH + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, QPATH)
    print("backup", bak)
    print("entries before/after", len(q), len(out))
    for tid, chain in new_entries.items():
        print(tid, "->", [c["id"] for c in chain])


if __name__ == "__main__":
    main()

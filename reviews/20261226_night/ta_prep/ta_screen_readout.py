#!/usr/bin/env python3
"""Summarize Tamil screen per-save GEN readouts (probe_gen_*.json).

Adopted ceilings (Neon Q3 + coordinator RECONCILIATION.md): primary layer
h8 (selected on dev), fixed-sequence interpretation 500 -> 250 -> 100,
paired delta vs FS0 at same save mandatory, approximant capped
MARKING_LEVEL_MAX (PROVISIONAL twin route), lateral measurer-blocked.
Reads probe_gen_<TAG><save>.json for TAG in (TAMIL1, TAMIL1FS0),
saves (500, 250, 100); missing files reported MISSING.
usage: ta_screen_readout.py STAGING_TA1_DIR
"""
import json
import os
import sys

TA = sys.argv[1]
FAMS = ("stop_voiceless", "approximant", "lateral")


def cell(tag, save, fam):
    p = os.path.join(TA, "probe_gen_%s%d.json" % (tag, save))
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    v = r["results"]["sentence"]["h8"][fam]["intervocalic"]
    c = v.get("codec") or {}
    return {"verdict": v.get("verdict"), "codec": c.get("status"),
            "auc_lo95": c.get("auc_lo95_utterance"), "ba": c.get("ba_pooled"),
            "rec": c.get("recall_ret"), "gates": c.get("gates")}


def fmt(x):
    return "-" if x is None else round(x, 3)


for fam in FAMS:
    print("== %s intervocalic (h8)" % fam)
    for save in (500, 250, 100):
        a, b = cell("TAMIL1", save, fam), cell("TAMIL1FS0", save, fam)
        def s(v):
            return "MISSING" if v is None else "%s codec=%s lo95=%s BA=%s rec=%s gates=%s" % (
                v["verdict"], v["codec"], fmt(v["auc_lo95"]), fmt(v["ba"]),
                fmt(v["rec"]), v["gates"])
        drec = ("" if a is None or b is None or a["rec"] is None or b["rec"] is None
                else " dRec=%+.3f dBA=%+.3f" % (a["rec"] - b["rec"], a["ba"] - b["ba"]))
        print(" save%d DONOR %s | FS0 %s%s" % (save, s(a), s(b), drec))

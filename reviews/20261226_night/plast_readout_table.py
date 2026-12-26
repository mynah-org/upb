#!/usr/bin/env python3
"""Aggregate PLAST (and parent/reference) recognition readouts into a table.

Reads every <arm>*_preserve/recognition.json under exp/nc1 for PLAST arms,
DEACQ parents and the SEQDEESR reference; prints per arm: ES PER (CI),
ES hit-max-frames rate, DE PER (CI), DE hit-max-frames rate, floor PERs.
Missing readouts are reported as MISSING, never invented.

usage: plast_readout_table.py [NC1_DIR]
"""
import glob
import json
import os
import sys

BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/upb-runtime/exp/nc1")
ARMS = ["DEACQ-S11", "DEACQ-S23", "SEQDEESR-S11",
        "PLAST-L4-S11", "PLAST-L3-S11", "PLAST-L1-S11",
        "PLAST-L4-S23", "PLAST-L3-S23", "PLAST-L1-S23"]


def readout(arm, lang):
    hits = glob.glob(os.path.join(
        BASE, "%s%s500-EMA" % (arm, "E" if lang == "es" else "DE"),
        "*_preserve", "recognition.json"))
    if not hits:
        return None
    r = json.load(open(hits[0]))
    v = r.get("by_condition_language", {}).get("upb_true_cfg2|%s" % lang, {})
    fl = r.get("real_speech_floor", {}).get(lang, {})
    return {"per": v.get("per"), "ci": v.get("ci95_utterance_per"),
            "hitmax": v.get("hit_max_frames_rate"),
            "floor": fl.get("per"), "valid": r.get("valid_languages", {}).get(lang)}


def fmt(x, nd=4):
    return "-" if x is None else round(x, nd)


print("%-16s | %-22s | %-22s" % ("ARM", "ES PER [CI] hitmax", "DE PER [CI] hitmax"))
for arm in ARMS:
    es, de = readout(arm, "es"), readout(arm, "de")
    def cell(v):
        if v is None:
            return "MISSING"
        ci = "[%s,%s]" % (fmt(v["ci"][0], 3), fmt(v["ci"][1], 3)) if v["ci"] else "-"
        return "%s %s h=%s" % (fmt(v["per"]), ci, fmt(v["hitmax"], 2))
    print("%-16s | %-22s | %-22s" % (arm, cell(es), cell(de)))

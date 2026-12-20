#!/usr/bin/env python3
"""Neon #16 Q2 CPU audit: duration + speech-rate distributions by pool.

usage: duration_rate_audit.py AR_DONOR REPLAY PT_EVAL PV_EVAL
Phones = IPA chars minus stress/space (consistent proxy as Q3-3).
Reports per pool: n rows/speakers, duration median/p25/p75, rate median/p25/p75.
Hypothesis under test: AR donor shorter/faster than PT/PV pools
(duration-prior shift reading of B3b PV-late down + PT-premature up).
"""
import json
import statistics
import sys
from pathlib import Path


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def n_phones(ipa):
    return sum(1 for ch in ipa if ch not in " ˈˌ")


def summ(rows, label):
    durs = [r["duration"] for r in rows if r.get("duration")]
    rates = [n_phones(r["ipa"]) / r["duration"] for r in rows if r.get("duration") and n_phones(r["ipa"])]
    spk = len({r.get("speaker") for r in rows})
    def q(v, p):
        v = sorted(v)
        i = p * (len(v) - 1)
        lo = int(i)
        return round(v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (i - lo), 3)
    print(f"{label}: n={len(rows)} speakers={spk} "
          f"dur med={q(durs,.5)} p25={q(durs,.25)} p75={q(durs,.75)} | "
          f"rate med={q(rates,.5)} p25={q(rates,.25)} p75={q(rates,.75)}")


ar = load(sys.argv[1])
replay = load(sys.argv[2])
summ([r for r in ar if r.get("language") == "ar"], "AR donor pool")
summ([r for r in replay if r.get("language") == "pt"], "PT replay slice")
summ([r for r in replay if r.get("language") != "pt"], "PV replay (non-PT)")
summ(load(sys.argv[3]), "PT11 eval panel")
summ(load(sys.argv[4]), "PV11 eval panel")

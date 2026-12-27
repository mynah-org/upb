#!/usr/bin/env python3
"""Paired per-item PER deltas between PLAST arms from recognition.json items.

Aligns items by filename (same eval panel), utterance PER = edits/ref_len.
Bootstrap over items (10000 reps, seed 23): mean paired delta + 95% CI.
Negative delta = first arm better (lower PER). hit_max_frames compared as
raw counts. Missing pairs are reported, never imputed.
usage: plast_paired_delta.py NC1_DIR ARM_A ARM_B [ARM_C ...]  (A-B, A-C, ...)
"""
import glob
import json
import os
import random
import sys

BASE = sys.argv[1]
ARMS = sys.argv[2:]


def items_of(arm, lang):
    hits = glob.glob(os.path.join(
        BASE, "%s%s500-EMA" % (arm, "E" if lang == "es" else "DE"),
        "*_preserve", "recognition.json"))
    if not hits:
        return None
    r = json.load(open(hits[0]))
    out = {}
    for it in r.get("items") or []:
        out[it["filename"]] = (it["edits"] / it["ref_len"],
                               str(it.get("hit_max_frames")) == "True")
    return out


def paired(a, b, label):
    common = sorted(set(a) & set(b))
    if not common:
        print(label, "no common items"); return
    d = [a[f][0] - b[f][0] for f in common]
    rng = random.Random(23)
    n = len(d)
    boots = []
    for _ in range(10000):
        boots.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
    ha = sum(1 for f in common if a[f][1]); hb = sum(1 for f in common if b[f][1])
    print("%s n=%d delta=%+.4f CI95=[%+.4f,%+.4f] hitmax A=%d B=%d (common-window counts)" % (
        label, n, sum(d) / n, lo, hi, ha, hb))


for lang in ("es", "de"):
    data = {a: items_of(a, lang) for a in ARMS}
    for other in ARMS[1:]:
        if data[ARMS[0]] is None or data[other] is None:
            print("%s %s-%s MISSING" % (lang.upper(), ARMS[0], other)); continue
        paired(data[ARMS[0]], data[other],
               "%s %s-%s" % (lang.upper(), ARMS[0], other))

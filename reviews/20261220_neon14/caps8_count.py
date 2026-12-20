#!/usr/bin/env python3
"""§59 Stage-1 caps over 8 gen-seeds per checkpoint (valid-only).
Reads recognition.json files for PV500 (seeds 11/29), PV47 (47) and
PV47S{53,59,61,67,71} extra-seed panels under NC1_ROOT for one arm.
Usage: caps8_count.py NC1_ROOT ARM_TOKEN
ARM_TOKEN e.g. SEQSTEP5A1AR-S23 (dgx2, -R2-EMA dirs) — suffix passed in argv[3].
Prints per-seed valid caps/n and pooled rate. Fail-closed on missing files.
"""
import json
import sys
from pathlib import Path

nc1 = Path(sys.argv[1])
token = sys.argv[2]          # e.g. SEQSTEP5A1AR-S23
suffix = sys.argv[3]         # e.g. -R2-EMA or -EMA

def caps_of(path):
    d = json.load(open(path))
    vl = {l for l, v in (d.get("valid_languages") or {}).items() if v}
    out = {}
    for i in d["items"]:
        if i["language"] in vl:
            s = str(i.get("seed"))
            a = out.setdefault(s, [0, 0])
            a[0] += 1
            a[1] += bool(i.get("hit_max_frames"))
    return out

panels = [(f"{token}PV500{suffix}", "PV500"), (f"{token}PV47{suffix}", "PV47")] + [
    (f"{token}PV47S{seed}{suffix}", f"PV47S{seed}") for seed in (53, 59, 61, 67, 71)
]
tot_k = tot_n = 0
for dirname, tag in panels:
    p = nc1 / dirname / f"{dirname}_preserve" / "recognition.json"
    if not p.exists():
        raise SystemExit(f"FAILED: missing {p} (fail-closed)")
    for seed, (n, k) in sorted(caps_of(p).items()):
        print(tag, "seed", seed, "valid_caps", k, "/", n)
        tot_k += k
        tot_n += n
print("pooled80", tot_k, "/", tot_n, "rate", round(tot_k / tot_n, 4) if tot_n else None)

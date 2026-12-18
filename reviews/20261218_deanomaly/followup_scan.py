#!/usr/bin/env python3
import json, sys, random
from pathlib import Path
ROOT = Path(sys.argv[1])
TARGET = "de__5283_4428_000564"
print("ROOT exists", ROOT.exists())
g1 = list(ROOT.glob("*DE*_preserve/recognition.json"))
print("glob1 n=", len(g1), [str(x.parent.name) for x in g1[:5]])
g2 = list(ROOT.glob("*/recognition.json"))
# preserve dirs are ROOT/<arm>_preserve/recognition.json ? actually ROOT/<exp>/*_preserve/recognition.json
g3 = list(ROOT.glob("*/*_preserve/recognition.json"))
print("glob *_preserve n=", len(g3), [str(x.parent.name) for x in g3[:5]])
scan = []
for pres in g3:
    if "DE" not in pres.parent.name:
        continue
    try:
        d = json.loads(pres.read_text())
    except Exception as e:
        print("err", pres, e); continue
    for it in d.get("items") or []:
        if it.get("filename") == TARGET:
            scan.append({"preserve": pres.parent.name, "seed": it.get("seed"), "lang": it.get("language"),
                         "PER": round(it["edits"]/it["ref_len"], 4) if it.get("ref_len") else None,
                         "edits": it["edits"], "ref_len": it["ref_len"], "hyp_len": len(it.get("hyp") or []),
                         "frames": it.get("frames"), "hit_max": bool(it.get("hit_max_frames"))})
print(f"SCAN n={len(scan)}")
for r in sorted(scan, key=lambda x: (x["PER"] or 0), reverse=True):
    print(r)
# bootstrap without target, vs TRIM and vs DEACQ
def load(arm):
    p = ROOT / arm / f"{arm}_preserve" / "recognition.json"
    d = json.loads(p.read_text())
    return {(str(i["language"]), str(i["filename"]), str(i.get("seed"))): i for i in d["items"]}
cand = load("SEQSTEP3TRIM2-S11DE-EMA")
for base_arm, lbl in [("SEQTRIM-S11DE-EMA","vsTRIM"), ("DEACQ-S11E500-EMA","vsDEACQ"), ("SEQSTEP3TRIM-S11DE-EMA","vsS3TRIM")]:
    base = load(base_arm)
    keys = sorted(set(cand) & set(base))
    rows = []
    for k in keys:
        if k[1] == TARGET: continue
        a, b = cand[k], base[k]
        rows.append((a["edits"]/a["ref_len"]-b["edits"]/b["ref_len"], a["edits"], b["edits"], a["ref_len"]))
    n = len(rows)
    rng = random.Random(20261218)
    B = 20000
    means, pools = [], []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        means.append(sum(rows[i][0] for i in idx)/n)
        pools.append((sum(rows[i][1] for i in idx)-sum(rows[i][2] for i in idx))/sum(rows[i][3] for i in idx))
    means.sort(); pools.sort()
    print(f"{lbl} excl-target n={n} mean point={sum(r[0] for r in rows)/n:.4f} CI[{means[int(.025*B)]:.4f},{means[int(.975*B)-1]:.4f}] pooled point={(sum(r[1] for r in rows)-sum(r[2] for r in rows))/sum(r[3] for r in rows):.4f} CI[{pools[int(.025*B)]:.4f},{pools[int(.975*B)-1]:.4f}]")

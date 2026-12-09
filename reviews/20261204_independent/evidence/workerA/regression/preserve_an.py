"""Preservation readout of an enc_preserve.py results.json (B5c / B7 format): paired phone error of every encoder x backbone
pairing against the RELEASED pairing (Mixed23 + released UPB-23 encoder = "base+upb"), and against Mixed23's own table
("base+table") as a secondary reference. Same items and seed for every pairing; difference per item, bootstrap over items, 95 %.
Pooled over calibrated languages (cs de en es fr it, whichever are present), over the other languages (EXPLORATORY), and per
language. Also empty-output rate and duration ratio. usage: preserve_an.py RESULTS.json OUT_PREFIX"""
import json, sys, collections, random
from pathlib import Path
res, pre = Path(sys.argv[1]), sys.argv[2]
d = json.load(open(res)); R = d["records"]; CAL = {"cs", "de", "en", "es", "fr", "it"}
by = collections.defaultdict(dict)
for r in R: by[r["model"]][r["filename"]] = r
models = sorted(by); langs = sorted({r["language"] for r in R}); L = []; p = L.append; out = {"results": str(res), "status_in_file": d.get("status"), "models": models, "languages": langs, "cells": {}, "paired": {}}
p(f"# preservation readout  {res}\nrecords {len(R)}  models {models}\nlanguages {langs}  (calibrated present: {sorted(CAL & set(langs))}; others EXPLORATORY)")
p("\n## per pairing: mean PER | empty rate | mean duration s  (n)")
for m in models:
    v = list(by[m].values()); e = [r for r in v if r.get("active_s", 0) < 0.15]
    out["cells"][m] = {"n": len(v), "per": round(sum(r["per"] for r in v) / len(v), 3), "empty": round(len(e) / len(v), 3), "dur": round(sum(r["duration_s"] for r in v) / len(v), 2)}
    p(f"  {m.ljust(26)} {out['cells'][m]['per']:.3f} | {out['cells'][m]['empty']:.3f} | {out['cells'][m]['dur']:.2f}  ({len(v)})")
random.seed(0)
def boot(x):
    bs = sorted(sum(random.choices(x, k=len(x))) / len(x) for _ in range(2000)); return [round(sum(x) / len(x), 3), round(bs[49], 3), round(bs[1949], 3), len(x)]
def diffs(m, base, keep):
    ks = [k for k in sorted(set(by[m]) & set(by[base])) if keep(by[base][k])]; return [by[m][k]["per"] - by[base][k]["per"] for k in ks]
groups = [("calibrated", lambda r: r["language"] in CAL), ("other (EXPLORATORY)", lambda r: r["language"] not in CAL), ("all (pooled)", lambda r: True)] + [(f"lang {lg}{'' if lg in CAL else ' (expl.)'}", (lambda lg: lambda r: r["language"] == lg)(lg)) for lg in langs]
for base in ("base+upb", "base+table"):
    if base not in by: p(f"\n(no {base} records)"); continue
    p(f"\n## paired PER difference vs {base} (pairing - {base}; positive = worse; * = 95 % CI excludes 0)")
    p("  " + "group".ljust(22) + "".join(m[:24].rjust(30) for m in models if m != base))
    for gname, keep in groups:
        cells = []
        for m in models:
            if m == base: continue
            x = diffs(m, base, keep); v = boot(x) if x else None; out["paired"][f"{m}-{base}|{gname}"] = v
            cells.append("-" if not v else f"{v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]{'*' if v[1] > 0 or v[2] < 0 else ' '}({v[3]})")
        p("  " + gname.ljust(22) + "".join(c.rjust(30) for c in cells))
p("\nRecogniser-based PER; languages outside cs de en es fr it are exploratory. NOT VERIFIED by listening.")
Path(pre + ".txt").write_text("\n".join(L) + "\n"); json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False); print("\n".join(L))

"""Table of the utterance-initial dual-guidance study (dual_onset.py -> index_f*, dual_onset2.py -> index_g*): first target phone
wrong/missing (word at the start of the carrier "{t} ...", refit-1 head, no floor), by condition x system; paired difference vs
joint2 (bootstrap over items, 95 %). Recogniser-based; NOT VERIFIED by listening. usage: onset_dual2_an.py DIR OUT.txt"""
import json, sys, glob, collections, random
from pathlib import Path
R = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/index_[fg]*.jsonl")) for l in open(f)]
c = collections.defaultdict(list)
for r in R: c[(r["cond"], r["system"])].append(r)
conds = sorted({k[0] for k in c}, key=lambda s: (s[:2], s)); syss = sorted({k[1] for k in c}); L = [f"# onset dual-guidance table  rows {len(R)}  items {len({r['id'] for r in R})}  languages {sorted({r['language'] for r in R})}",
     "first_bad = first phone of the target word wrong/missing in the best-matching window; empty = active < 0.15 s; dist = normalised edit distance of the target window"]
L.append("cond".ljust(28) + "".join(f"{s}: first_bad  dist  empty (n)".rjust(44) for s in syss))
for cn in conds:
    cells = []
    for s in syss:
        v = c.get((cn, s), [])
        cells.append("-" if not v else f"{sum(not r['target_first_ok'] for r in v) / len(v):.3f}  {sum(r['target_dist'] for r in v) / len(v):.3f}  {sum(r.get('active_s', 0) < 0.15 for r in v) / len(v):.3f} ({len(v)})")
    L.append(cn.ljust(28) + "".join(x.rjust(44) for x in cells))
random.seed(0); by = {k: {(r["id"], r["seed"]): r for r in v} for k, v in c.items()}
L.append("\n## paired first_bad vs joint2 (cond - joint2; mean over seeds per item; bootstrap over items, 95 %; * = CI excludes 0)")
for cn in conds:
    if cn == "joint2": continue
    parts = []
    for s in syss:
        a, b = by.get((cn, s), {}), by.get(("joint2", s), {}); d = collections.defaultdict(list)
        for k in set(a) & set(b): d[k[0]].append(float(not a[k]["target_first_ok"]) - float(not b[k]["target_first_ok"]))
        x = [sum(v) / len(v) for v in d.values()]
        if not x: parts.append(f"{s} -"); continue
        bs = sorted(sum(random.choices(x, k=len(x))) / len(x) for _ in range(2000)); lo, hi = bs[49], bs[1949]
        parts.append(f"{s} {sum(x) / len(x):+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''} ({len(x)})")
    L.append(cn.ljust(28) + " | ".join(parts))
L.append("\nRecogniser-based (greedy CTC); languages sw es de fr tr: only es/de/fr are calibrated. NOT VERIFIED by listening.")
Path(sys.argv[2]).write_text("\n".join(L) + "\n"); print("\n".join(L))

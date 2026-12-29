#!/usr/bin/env python3
"""Stage-0a Mac decomposition: paired C0 vs A0 battery contrast (0 GPU).
Inputs: committed pilot_battery.json (C0) + c2_battery.json (A0).
Outputs: McNemar discordants, paired bootstrap CIs, dlog1p trail,
per-language (yo vs non-yo) decomposition. Pure stdlib, deterministic."""
import json, math, random, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P = json.load(open(ROOT/"reviews/20261229_night/stage0/pilot_battery.json"))["arms"]["C0"]
A = json.load(open(ROOT/"reviews/20261229_night/stage0/c2_battery.json"))["arms"]["A0"]

def rows(arm):
    # arm dict: find the list-of-rows entry
    for k,v in arm.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return { (r.get("filename") or r.get("file") or r.get("item"), r.get("seed")): r for r in v }
    raise SystemExit(f"no rows list in arm keys={list(arm)}")

pr, ar = rows(P), rows(A)
keys = sorted(set(pr) & set(ar), key=str)
print(f"paired keys: {len(keys)} (C0 {len(pr)}, A0 {len(ar)})")
r0 = pr[keys[0]]
print("row fields:", sorted(r0))
TRAIL = next(k for k in r0 if "trail" in k.lower())
LANG = next((k for k in r0 if k.lower() in ("lang","language","language_id")), None)
CAP = next((k for k in r0 if "cap" in k.lower()), None)
print("trail field:", TRAIL, "| lang field:", LANG, "| cap field:", CAP)

def tr(r): return float(r[TRAIL])
def lang_of(k):
    if LANG: return str(pr[k].get(LANG))
    fn = str(k[0])
    return fn.split("_")[0] if "_" in fn else "?"

pairs = [(tr(pr[k]), tr(ar[k]), lang_of(k)) for k in keys]
n = len(pairs)
random.seed(23)
def boot_ci(vals, B=20000):
    m = len(vals); s = sorted(vals)
    idx = [s.index(v) for v in vals]  # not used; resample below
    means = []
    for _ in range(B):
        means.append(statistics.fmean(vals[random.randrange(m)] for _ in range(m)))
    means.sort()
    return means[int(0.025*B)], means[int(0.975*B)]

def report(name, sub):
    if not sub: print(f"{name}: empty"); return
    d2 = sum(1 for c,a,_ in sub if c>2)-sum(1 for c,a,_ in sub if a>2)
    b01 = sum(1 for c,a,_ in sub if c>2 and a<=2)   # C0 bad, A0 good
    b10 = sum(1 for c,a,_ in sub if c<=2 and a>2)   # C0 good, A0 bad
    diff_pp = (sum(1 for c,a,_ in sub if a>2)-sum(1 for c,a,_ in sub if c>2))/len(sub)*100
    lo,hi = boot_ci([ (1.0 if a>2 else 0.0)-(1.0 if c>2 else 0.0) for c,a,_ in sub])
    dlog = [math.log1p(a)-math.log1p(c) for c,a,_ in sub]
    lo2,hi2 = boot_ci(dlog)
    # exact McNemar two-sided (binomial, p=0.5) on discordants
    m = b01+b10
    from math import comb
    k = min(b01,b10)
    p = min(1.0, 2*sum(comb(m,i) for i in range(k+1))*(0.5**m)) if m else 1.0
    print(f"{name} n={len(sub)} trail>2s C0={sum(1 for c,a,_ in sub if c>2)} A0={sum(1 for c,a,_ in sub if a>2)} "
          f"diff(A0-C0)={diff_pp:+.2f}pp CI[{lo*100:+.2f},{hi*100:+.2f}] McNemar n10={b01} n01={b10} p={p:.3f} "
          f"dlog1p={statistics.fmean(dlog):+.4f} CI[{lo2:+.4f},{hi2:+.4f}]")

report("ALL", pairs)
report("yo", [p for p in pairs if p[2]=="yo"])
report("non-yo", [p for p in pairs if p[2]!="yo"])
from collections import Counter
langs = Counter(p[2] for p in pairs)
for lg in sorted(langs):
    if lg not in ("yo",): report(lg, [p for p in pairs if p[2]==lg])
if CAP:
    cc = sum(1 for k in keys if pr[k].get(CAP)); ac = sum(1 for k in keys if ar[k].get(CAP))
    print(f"capped: C0={cc} A0={ac} (field {CAP})")

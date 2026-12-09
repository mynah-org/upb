"""KR5 readout (CPU, seconds). Paired comparisons of every pairing against the RELEASED pairing (Mixed23 + UPB-23 =
"base+upb") and of kab+table against Mixed23's table ("base+table"); same items / prompt / seed. Dimensions in separate
columns: phone error (PER), first-phone error (first reference phone not matched by an equal recognised phone in the
minimum-edit alignment, character level after leak.norm), empty output (active < 0.15 s), frame cap, voice_cos.
Bootstrap over items (2000, seed 0), 95 %. Calibrated languages (cs de en es fr it) decide; others are EXPLORATORY.
Rule (fixed before any result, from the task): on the pooled calibrated paired PER delta of the DEPLOYABLE pairing
kab+realign vs base+upb: upper 95 % bound <= +0.03 -> PRESERVED; lower bound > 0 and mean > +0.03 -> DEGRADED;
otherwise INCONCLUSIVE. The same rule is reported (secondary) for base+realign vs base+upb (does the realigned encoder
still match the released one on unmodified Mixed23) and for kab+table vs base+table.
usage: kab_preserve_an.py RESULTS.json OUT_PREFIX"""
import json, sys, collections, random
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/short_utterance_20261202"))
import leak as LK

res, pre = Path(sys.argv[1]), sys.argv[2]
for ext in (".txt", ".json"):
    if Path(pre + ext).exists():
        sys.exit(f"{pre}{ext} exists: refusing to overwrite")
d = json.load(open(res)); R = d["records"]; CAL = {"cs", "de", "en", "es", "fr", "it"}


def first_err(ref, hyp):
    ref, hyp = LK.norm(ref), LK.norm(hyp)
    n, m = len(ref), len(hyp)
    if n == 0:
        return None
    if m == 0:
        return 1.0
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ok = n, m, False
    while i > 0 and j > 0:
        if D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if i == 1: ok = ref[0] == hyp[j - 1]
            i, j = i - 1, j - 1
        elif D[i][j] == D[i - 1][j] + 1: i -= 1
        else: j -= 1
    return 0.0 if ok else 1.0


by = collections.defaultdict(dict)
for r in R:
    r = dict(r); r["first_err"] = first_err(r["ipa"], r.get("hyp", "")); r["empty"] = float(r.get("active_s", 0) < 0.15); r["cap"] = float(bool(r["hit_max_frames"]))
    by[r["model"]][r["filename"]] = r
models = sorted(by); langs = sorted({r["language"] for r in R})
DIMS = ["per", "first_err", "empty", "cap", "voice_cos"]
random.seed(0)


def boot(x):
    if not x: return None
    bs = sorted(sum(random.choices(x, k=len(x))) / len(x) for _ in range(2000))
    return [round(sum(x) / len(x), 4), round(bs[49], 4), round(bs[1949], 4), len(x)]


def diffs(m, base, keep, dim):
    ks = [k for k in sorted(set(by[m]) & set(by[base])) if keep(by[base][k]) and by[m][k].get(dim) is not None and by[base][k].get(dim) is not None]
    return [by[m][k][dim] - by[base][k][dim] for k in ks]


groups = [("calibrated", lambda r: r["language"] in CAL), ("other (EXPLORATORY)", lambda r: r["language"] not in CAL), ("all (pooled)", lambda r: True)] + \
         [(f"lang {lg}{'' if lg in CAL else ' (expl.)'}", (lambda lg: lambda r: r["language"] == lg)(lg)) for lg in langs]
out = {"schema": "kab-preserve-an/1", "results": str(res), "generation_s": d.get("generation_s"), "pairings": models, "skipped_pairings": d.get("skipped_pairings"),
       "languages": langs, "calibrated_present": sorted(CAL & set(langs)), "cells": {}, "paired": {}, "verdicts": {}}
L = [f"# KR5 preservation readout  {res}", f"records {len(R)}  pairings {models}  skipped {d.get('skipped_pairings')}",
     f"languages {langs}; calibrated present {out['calibrated_present']} (decide); others EXPLORATORY", "",
     "## per pairing, calibrated languages: mean PER | first-phone err | empty | cap | voice_cos  (n)"]
for m in models:
    v = [r for r in by[m].values() if r["language"] in CAL]
    c = {k: (round(sum(r[k] for r in v if r.get(k) is not None) / max(1, sum(r.get(k) is not None for r in v)), 4)) for k in DIMS}
    c["n"] = len(v); out["cells"][m] = c
    L.append(f"  {m:<16} {c['per']:.3f} | {c['first_err']:.3f} | {c['empty']:.3f} | {c['cap']:.3f} | {c['voice_cos']:.4f}  ({c['n']})")
COMP = [(m, "base+upb") for m in models if m != "base+upb"] + ([("kab+table", "base+table")] if "kab+table" in by and "base+table" in by else [])
for m, base in COMP:
    if base not in by: continue
    L.append(f"\n## {m} - {base}  (positive = worse for PER / first / empty / cap; negative = worse for voice_cos; * = CI excludes 0)")
    L.append("  " + "group".ljust(22) + "".join(k.rjust(34) for k in DIMS))
    for gname, keep in groups:
        cells = []
        for dim in DIMS:
            v = boot(diffs(m, base, keep, dim)); out["paired"][f"{m}-{base}|{gname}|{dim}"] = v
            cells.append("-" if not v else f"{v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]{'*' if v[1] > 0 or v[2] < 0 else ' '}({v[3]})")
        L.append("  " + gname.ljust(22) + "".join(c.rjust(34) for c in cells))


def verdict(m, base):
    v = out["paired"].get(f"{m}-{base}|calibrated|per")
    if not v: return {"status": "INCONCLUSIVE", "reason": f"no paired calibrated PER for {m} vs {base}"}
    mean, lo, hi, n = v
    st = "PRESERVED" if hi <= 0.03 else ("DEGRADED" if lo > 0 and mean > 0.03 else "INCONCLUSIVE")
    return {"status": st, "mean": mean, "ci95": [lo, hi], "n": n}


out["verdicts"]["primary: kab+realign vs base+upb"] = verdict("kab+realign", "base+upb")
out["verdicts"]["secondary: base+realign vs base+upb"] = verdict("base+realign", "base+upb")
out["verdicts"]["secondary: kab+table vs base+table"] = verdict("kab+table", "base+table")
out["verdicts"]["secondary: kab+realign_replay vs base+upb"] = verdict("kab+realign_replay", "base+upb") if "kab+realign_replay" in by else {"status": "NOT_RUN"}
out["rule"] = "pooled calibrated paired PER delta: upper 95% <= +0.03 PRESERVED; lower > 0 and mean > +0.03 DEGRADED; else INCONCLUSIVE"
L.append("\n## verdicts (rule: " + out["rule"] + ")")
for k, v in out["verdicts"].items(): L.append(f"  {k:<42} {v}")
L.append("\nRecogniser-based PER / first-phone; voice_cos is a coarse log-mel timbre proxy. Languages outside cs de en es fr it are exploratory. NOT VERIFIED by listening.")
Path(pre + ".txt").write_text("\n".join(L) + "\n"); json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False); print("\n".join(L))

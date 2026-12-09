#!/usr/bin/env python3
"""Characterise near-empty Tamil outputs across the B9 / B11 evaluations (CPU, existing files, read-only).

empty = no recognised phone (adapt_gate definition); also list frames <= 5 rows.
"""
import collections, json, sys
from pathlib import Path

R = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"
EVALS = {"B9": R / "B9-ta3-eval-20261203T221345Z/gen", "B11": R / "B11-ta3-eval-20261204T034926Z/gen"}
OUT = Path(sys.argv[1])

rows = []
for ev, G in EVALS.items():
    res = json.load(open(G / "results.json")); per = json.load(open(G / "per.json"))
    P = {(x["condition"].split("@")[0], x["condition"].split("@")[1], x["filename"], x["seed"]): x for x in per["items"]}
    for x in res["records"]:
        h = P.get((x["model"], x["role"], x["filename"], x["seed"]))
        rows.append({"eval": ev, "model": x["model"], "role": x["role"], "filename": x["filename"], "seed": x["seed"],
                     "language": x["language"], "speaker": x["speaker"], "ipa": x["ipa"], "frames": x["frames"],
                     "cap": x["hit_max_frames"], "hyp_len": None if h is None else len(h["hyp"]),
                     "ref_len": None if h is None else len(h["ref"]), "hyp": None if h is None else h["hyp"],
                     "file": str(G / x["file"])})

lines = []
def p(*a):
    lines.append(" ".join(str(x) for x in a))

# per eval/model: counts
for ev in EVALS:
    for m in sorted({r["model"] for r in rows if r["eval"] == ev}):
        rs = [r for r in rows if r["eval"] == ev and r["model"] == m]
        ta = [r for r in rs if r["language"] == "ta"]
        emp = [r for r in rs if r["hyp_len"] == 0]
        short = [r for r in rs if r["frames"] <= 5]
        p(f"{ev} {m}: n={len(rs)} ta={len(ta)} empty={len(emp)} (ta {sum(r['language']=='ta' for r in emp)}) "
          f"frames<=5={len(short)} cap={sum(r['cap'] for r in rs)} "
          f"empty_roles={dict(collections.Counter(r['role'] for r in emp))}")

# failing keys
fail = [r for r in rows if r["frames"] <= 5 or r["hyp_len"] == 0]
keys = sorted({(r["role"], r["filename"]) for r in fail})
p("\nfailing (role, filename) =", len(keys))
idx = collections.defaultdict(dict)
for r in rows:
    idx[(r["role"], r["filename"])][(r["eval"], r["model"], r["seed"])] = r
for k in keys:
    any_r = next(iter(idx[k].values()))
    p(f"\n== {k[0]} {k[1]} lang={any_r['language']} spk={any_r['speaker']} ref_phones={any_r['ref_len']} "
      f"ipa_chars={len(any_r['ipa'])} first='{any_r['ipa'][:12]}'")
    for kk in sorted(idx[k]):
        r = idx[k][kk]
        flag = "EMPTY" if r["hyp_len"] == 0 else ("SHORT" if r["frames"] <= 5 else "")
        p(f"   {kk[0]:4s} {kk[1]:10s} s{kk[2]} frames={r['frames']:4d} hyp_len={r['hyp_len']} {flag}")

# frames distribution of Tamil rows per model vs base (median ratio, paired)
p("\nframes distribution (Tamil rows), quantiles")
import statistics
for ev in EVALS:
    for m in sorted({r["model"] for r in rows if r["eval"] == ev}):
        fr = sorted(r["frames"] for r in rows if r["eval"] == ev and r["model"] == m and r["language"] == "ta")
        q = lambda f: fr[int(f * (len(fr) - 1))]
        p(f"{ev} {m}: min={fr[0]} q01={q(.01)} q05={q(.05)} q50={q(.5)} q95={q(.95)} max={fr[-1]} n<=2={sum(f<=2 for f in fr)} n<=10={sum(f<=10 for f in fr)}")
(OUT / "characterise.txt").write_text("\n".join(lines) + "\n")
json.dump([{k: v for k, v in r.items()} for r in fail], open(OUT / "failing_rows.json", "w"), ensure_ascii=False, indent=1)
print("\n".join(lines))

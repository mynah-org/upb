#!/usr/bin/env python3
"""Speaker-cluster FA CI for probe token files (owed §59 residual for B3b).

usage: fa_cluster_ci.py TOKENS.jsonl [TOKENS2.jsonl ...]
FA = fraction of plain (twin) tokens with judged_marked=true (probe_recompute
definition, frozen thr). Speaker-cluster bootstrap B=20000 seed 20261219
(same pinned form as probe_delta_cluster), Type-7 percentiles.
Also reports Clopper-Pearson 95% upper (iid sensitivity) — with 0 events
the cluster bootstrap is degenerate [0,0]; the CP bound is the honest
small-sample statement. Pure python.
"""
import json
import random
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

B, SEED = 20000, 20261219
PAIRS = ["q|k", "ʕ|ħ", "ħ|h", "sˤ|s"]


def pct(sorted_vals, p):
    idx = p * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def cp_upper(k, n, alpha=0.05):
    if n == 0:
        return None
    if k == 0:
        return 1 - alpha ** (1.0 / n)
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        # upper bound: P(X <= k | p=mid) = alpha
        cdf = sum(comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k + 1))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fa_ci(rows, pair):
    plain = [r for r in rows if r["pair"] == pair and r["member"] == "plain"
             and r.get("source") == "cv17"]
    by_spk = defaultdict(list)
    for r in plain:
        by_spk[r["speaker"]].append(bool(r["judged_marked"]))
    spks = sorted(by_spk)
    k = sum(sum(v) for v in by_spk.values())
    n = len(plain)
    rng = random.Random(SEED)
    boots = []
    for _ in range(B):
        kk = nn = 0
        for _i in range(len(spks)):
            v = by_spk[spks[rng.randrange(len(spks))]]
            kk += sum(v)
            nn += len(v)
        boots.append(kk / nn if nn else 0.0)
    boots.sort()
    return {"pair": pair, "events": k, "n": n, "n_speakers": len(spks),
            "fa_point": (k / n if n else None),
            "cluster_ci95": [round(pct(boots, 0.025), 4), round(pct(boots, 0.975), 4)],
            "cp_upper95_iid": round(cp_upper(k, n), 4) if n else None}


for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    print(f"== {Path(path).name} ({len(rows)} rows)")
    for pair in PAIRS:
        print(" ", json.dumps(fa_ci(rows, pair), ensure_ascii=False))

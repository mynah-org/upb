#!/usr/bin/env python3
"""Section-62 enlarged-panel q analysis (pure python, local).

usage: compute_s62.py TOKENS_DIR PANEL_POOL_TIERS_JSON OUT.json
  TOKENS_DIR: <cell>_tokens.jsonl per cell (parent23, b3b23, d3a23,
              d3b23, parent11, r1_11); missing cells skipped+recorded.
  PANEL_POOL_TIERS_JSON: {item: {"tier": written|other, "current": bool}}
Estimands (preregistered): full panel + disjoint extension,
speaker-cluster paired bootstrap (B=20000, seed 20261219 as frozen
tools); gate legs at 95% (section 59 form unchanged); the two
primary arm comparisons additionally at 97.5% simultaneous CIs
(Holm/Bonferroni, Neon #17). FA=0 uses a Clopper-Pearson bound on
n_eff as the non-degenerate fallback (both reported).
"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

TOK = Path(sys.argv[1])
TIERS = json.load(open(sys.argv[2]))
OUT = Path(sys.argv[3])
B = 20000
SEED = 20261219
CELLS = ["parent23", "b3b23", "d3a23", "d3b23", "parent11", "r1_11", "d3a11"]


def load(cell):
    p = TOK / f"{cell}_tokens.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in open(p) if json.loads(l).get("source") == "cv17"]


def auc(pos, neg):
    if not pos or not neg:
        return None
    w = 0.0
    for a in pos:
        for b in neg:
            w += 1.0 if a > b else 0.5 if a == b else 0.0
    return w / (len(pos) * len(neg))


def keyed(rows, pair, member, tier_filter=None):
    c = defaultdict(int)
    d = {}
    for r in rows:
        if r["pair"] != pair or r["member"] != member:
            continue
        if tier_filter is not None and not tier_filter(r["item"]):
            continue
        k = (r["item"], r["phone"], r["position"])
        d[(k, c[k])] = r
        c[k] += 1
    return d


def cluster_ci(diffs_by_spk, level=0.95):
    spks = sorted(diffs_by_spk)
    if not spks:
        return [None, None]
    rng = random.Random(SEED)
    means = []
    for _ in range(B):
        samp = []
        for _ in range(len(spks)):
            samp.extend(diffs_by_spk[spks[rng.randrange(len(spks))]])
        means.append(sum(samp) / len(samp))
    means.sort()
    lo = means[int((1 - level) / 2 * (B - 1))]
    hi = means[int((1 + level) / 2 * (B - 1))]
    return [lo, hi]


def cp_upper(k, n):
    """Clopper-Pearson upper 95% bound for k/n (normal-safe via incomplete beta bisection)."""
    if n == 0:
        return None
    if k == 0:
        return 1 - 0.05 ** (1.0 / n)
    # bisection on Beta(k+1, n-k) survival = 0.025... use simple numeric inversion
    lo, hi = k / n, 1.0
    from math import comb
    def cdf(p):  # P(X<=k) for Bin(n,p)
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    for _ in range(80):
        mid = (lo + hi) / 2
        if cdf(mid) > 0.025:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def paired_delta(rows_a, rows_b, pair, member, tier_filter=None):
    A, Bs = keyed(rows_a, pair, member, tier_filter), keyed(rows_b, pair, member, tier_filter)
    common = sorted(set(A) & set(Bs), key=str)
    by_spk = defaultdict(list)
    for k in common:
        assert A[k]["speaker"] == Bs[k]["speaker"], f"speaker mismatch {k}"
        by_spk[A[k]["speaker"]].append(bool(A[k]["judged_marked"]) - bool(Bs[k]["judged_marked"]))
    diffs = [d for v in by_spk.values() for d in v]
    if not diffs:
        return None
    return {
        "n_common": len(diffs), "speakers": len(by_spk),
        "delta": sum(diffs) / len(diffs),
        "ci95": cluster_ci(by_spk, 0.95),
        "ci975": cluster_ci(by_spk, 0.975),
    }


def cell_metrics(rows, tier_filter=None):
    out = {}
    for pair in ("q|k", "ʕ|ħ"):
        m = [r for r in rows if r["pair"] == pair and r["member"] == "marked"
             and (tier_filter is None or tier_filter(r["item"]))]
        pl = [r for r in rows if r["pair"] == pair and r["member"] == "plain"
              and (tier_filter is None or tier_filter(r["item"]))]
        if not m:
            continue
        fa_k = sum(r["judged_marked"] for r in pl)
        out[pair] = {
            "n_marked": len(m), "n_plain": len(pl),
            "speakers": len({r["speaker"] for r in m}),
            "recall": sum(r["judged_marked"] for r in m) / len(m),
            "fa": fa_k / len(pl) if pl else None,
            "fa_ci95_cluster": cluster_ci(
                {s: [r["judged_marked"] for r in pl if r["speaker"] == s]
                 for s in {r["speaker"] for r in pl}}, 0.95) if pl else [None, None],
            "fa_cp_upper95": cp_upper(fa_k, len(pl)) if pl else None,
            "auc": auc([r["score"] for r in m], [r["score"] for r in pl]),
        }
    return out


def main():
    data = {c: load(c) for c in CELLS}
    present = [c for c in CELLS if data[c] is not None]
    strata = {
        "full": None,
        "extension": lambda it: not TIERS.get(it, {}).get("current", False),
        "written": lambda it: TIERS.get(it, {}).get("tier") == "written",
    }
    result = {"cells_present": present, "strata": {}}
    for sname, filt in strata.items():
        result["strata"][sname] = {
            c: cell_metrics(data[c], filt) for c in present}
    # gate legs vs parent (same train-seed family), full + extension
    for sname, filt in strata.items():
        for arm, parent in (("b3b23", "parent23"), ("d3a23", "parent23"),
                            ("d3b23", "parent23"), ("r1_11", "parent11"), ("d3a11", "parent11")):
            if data.get(arm) is None or data.get(parent) is None:
                continue
            d = paired_delta(data[arm], data[parent], "q|k", "marked", filt)
            if d:
                result["strata"][sname].setdefault("deltas_vs_parent", {})[arm] = d
    # primary arm comparisons (97.5% simultaneous CIs reported)
    for sname, filt in strata.items():
        comp = {}
        if data.get("d3a23") is not None and data.get("b3b23") is not None:
            comp["dose_d3a_vs_b3b"] = paired_delta(data["d3a23"], data["b3b23"], "q|k", "marked", filt)
        if data.get("d3b23") is not None and data.get("d3a23") is not None:
            comp["context_d3b_vs_d3a"] = paired_delta(data["d3b23"], data["d3a23"], "q|k", "marked", filt)
        result["strata"][sname]["primary_comparisons"] = comp
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(result["strata"]["full"], indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()

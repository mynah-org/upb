#!/usr/bin/env python3
"""Step-4 probe-leg recompute (generated AR500 vs ARFS0, frozen thr=0).
Mirrors reviews/20261219_arprobe verdict statistics: speaker-cluster
bootstrap (B=2000, seed 12345/pair) percentile CIs for recall/twin-FA.
Paired item bootstrap for AR500-ARFS0 recall delta. Diagnostic reading
only: claim labels inherited from the codec tier (reviews/20261219_arcodec):
ʕ|ħ quotable-form, q|k provisional-form, ħ|h + sˤ|s diagnostic-only.
usage: probe_recompute.py TOKENS_AR500 TOKENS_ARFS0 OUT.json
"""
import collections
import json
import random
import sys
from pathlib import Path

PAIRS = ["q|k", "ʕ|ħ", "ħ|h", "sˤ|s"]
B = 2000


def load(p):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    return [r for r in rows if r["pair"] in PAIRS and r["source"] == "cv17"]


def rates(rows, pair):
    marked = [r for r in rows if r["pair"] == pair and r["member"] == "marked"]
    plain = [r for r in rows if r["pair"] == pair and r["member"] == "plain"]
    rec = sum(r["judged_marked"] for r in marked) / len(marked) if marked else None
    fa = sum(r["judged_marked"] for r in plain) / len(plain) if plain else None
    return marked, plain, rec, fa


def cluster_ci(rows, pair, member, rng):
    sel = [r for r in rows if r["pair"] == pair and r["member"] == member]
    by_spk = collections.defaultdict(list)
    for r in sel:
        by_spk[r["speaker"]].append(r["judged_marked"])
    spks = sorted(by_spk)
    if not spks:
        return (None, None)
    means = []
    for _ in range(B):
        vals = []
        for _ in range(len(spks)):
            vals.extend(by_spk[spks[rng.randrange(len(spks))]])
        means.append(sum(vals) / len(vals))
    means.sort()
    return (means[int(0.025 * (B - 1))], means[int(0.975 * (B - 1))])


def main():
    a_rows = load(sys.argv[1])
    b_rows = load(sys.argv[2])
    out = {"arms": {}, "pairs": {}}
    for arm, rows in (("AR500", a_rows), ("ARFS0", b_rows)):
        out["arms"][arm] = {}
        for pair in PAIRS:
            marked, plain, rec, fa = rates(rows, pair)
            rng = random.Random(12345)
            entry = {
                "n_marked": len(marked), "n_plain": len(plain),
                "speakers_marked": len({r["speaker"] for r in marked}),
                "speakers_plain": len({r["speaker"] for r in plain}),
                "recall": rec, "fa": fa,
                "recall_ci95_cluster": list(cluster_ci(rows, pair, "marked", rng)),
                "fa_ci95_cluster": list(cluster_ci(rows, pair, "plain", rng)),
            }
            out["arms"][arm][pair] = entry
    rng = random.Random(20261219)
    for pair in PAIRS:
        ma = [r for r in a_rows if r["pair"] == pair and r["member"] == "marked"]
        mb = [r for r in b_rows if r["pair"] == pair and r["member"] == "marked"]
        # paired by (item, occurrence index within item+member+pair)
        def keyed(rs):
            c = collections.Counter()
            d = {}
            for r in rs:
                k = (r["item"], r["phone"], r["position"])
                idx = c[k]; c[k] += 1
                d[(k, idx)] = r["judged_marked"]
            return d
        A, Bs = keyed(ma), keyed(mb)
        common = sorted(set(A) & set(Bs), key=str)
        diffs = [A[k] - Bs[k] for k in common]
        n = len(diffs)
        means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B)) if n else []
        ci = [means[int(0.025 * (B - 1))], means[int(0.975 * (B - 1))]] if means else [None, None]
        out["pairs"][pair] = {
            "n_marked_common": n,
            "delta_recall_AR500_minus_ARFS0": (sum(diffs) / n if n else None),
            "delta_recall_ci95_itemboot": ci,
        }
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

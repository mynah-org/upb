#!/usr/bin/env python3
"""Permutation-null check for calibrated Tamil cells (0 GPU-h).

Replicates the multiclass cell training exactly (ta_probe_multiclass
internals: sentence-hash tri-split, keep_for_cell, F features, ridge
lam=10, threshold-free AUC on the TEST partition), then permutes
RET/TWIN labels among test scores (1000x, seed 23). Plan criterion
(TA_JOINT_PROBE_PLAN.md S1): null mean > 0.5 rejects the pooled cell
(confound-centred separation); observed AUC must exceed the null's
99th percentile. Receipt JSON printed + written beside output arg.
usage: ta_permnull.py TOKENS_JSONL OUT_JSON
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ta_probe_multiclass as M

CELLS = [("stop_voiceless", "intervocalic", "h8"),
         ("stop_voiceless", "intervocalic", "h12"),
         ("approximant", "intervocalic", "h8")]


def part(rs, p):
    return [r for r in rs if M.part_of(r, "sentence") == p]


def run_cell(rows, family, ctx, arm, rng, nperm=1000):
    pool = [r for r in rows if M.keep_for_cell(r, family) and M.ctx_ok(r, ctx)]
    pos = [r for r in pool if r.get("cls") == "RET"]
    twin = [r for r in pool if r.get("cls") == "TWIN"]
    hull = [r for r in pool if r.get("cls") == "HULLPLAIN"
            and (r.get("tok") == "t" or r.get("place") == "alveolar")]
    other = [r for r in pool if r.get("cls") == "HULLPLAIN"
             and r.get("tok") in ("p", "k")]
    subs = {"TWIN": twin, "HULL": hull, "OTHER": other}
    tr_p, te_p = part(pos, 0), part(pos, 2)
    tr_sub = {k: part(v, 0) for k, v in subs.items()}
    te_sub = {k: part(v, 2) for k, v in subs.items()}
    cap = 2 * len(tr_p)
    tr_n = []
    for k in ("TWIN", "HULL", "OTHER"):
        sub = sorted(tr_sub[k], key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        tr_n.extend(sub[:cap])
    Xtr = np.array([M.F(r, arm) for r in tr_p + tr_n])
    ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
    m = M.ridge_fit(Xtr, ytr)
    sp = M.ridge_pred(m, np.array([M.F(r, arm) for r in te_p]))
    sn = M.ridge_pred(m, np.array([M.F(r, arm) for r in te_sub["TWIN"]]))
    obs = M.auc_q(sp, sn)
    pooled = np.concatenate([sp, sn])
    labels = np.array([1] * len(sp) + [0] * len(sn))
    nulls = []
    for _ in range(nperm):
        perm = rng.permutation(labels)
        nulls.append(M.auc_q(pooled[perm == 1], pooled[perm == 0]))
    nulls = np.array([x for x in nulls if x is not None])
    return {
        "family": family, "ctx": ctx, "arm": arm,
        "n_test_pos": len(te_p), "n_test_twin": len(te_sub["TWIN"]),
        "auc_observed": obs,
        "null_mean": float(nulls.mean()), "null_sd": float(nulls.std()),
        "null_p99": float(np.quantile(nulls, 0.99)),
        "exceedances": int((nulls >= obs).sum()), "nperm": int(len(nulls)),
        "pass": bool(obs > np.quantile(nulls, 0.99) and nulls.mean() <= 0.51),
    }


def main():
    tokens_p, out_p = sys.argv[1], sys.argv[2]
    wanted = {(f, a) for f, _, a in CELLS}
    rows = []
    with open(tokens_p, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if (r.get("family"), r.get("cls")) and r.get("source") == "ta" \
                    and r.get("family") in {f for f, _ in wanted}:
                rows.append(r)
    rng = np.random.default_rng(23)
    results = [run_cell(rows, f, c, a, rng) for f, c, a in CELLS]
    rec = {"script": "ta_permnull.py", "seed": 23, "cells": results}
    with open(out_p, "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False)
    for r in results:
        print("%s %s %s obs=%.4f null_mean=%.4f null_p99=%.4f exceed=%d/%d PASS=%s" % (
            r["family"], r["ctx"], r["arm"], r["auc_observed"], r["null_mean"],
            r["null_p99"], r["exceedances"], r["nperm"], r["pass"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Hidden-state marking-probe dev screen on R1 (pure numpy; no model pass).

Loads <prefix>_meta.jsonl + <prefix>_pools.npz from pt_hidden_export.py.
For each cell (atilde ɐ̃|ɐ, utilde ũ|u), pooling (span|win), layer and
shrinkage rel-lambda, fits a standardised LDA direction on one speaker half
(identity-calib hash rule) and reads AUC/BA/recall/twinFA on the other, in
BOTH directions. LDA: w = (Sw + lam*I)^-1 (mu_pos - mu_neg) on features
standardised by the fit-half mean/sd, lam = rel * mean(diag(Sw)) (fixed grid,
a priori). Threshold = best_threshold port (max sens+spec) on fit-half scores.

This is the DEVELOPMENT screen. The confirmatory choice (cell, pooling,
layer, lambda) must be frozen from this output BEFORE eval-reader scores are
computed (see confirmatory.py); the primary a-priori configuration is
layer 12 / span / rel=0.1 (Kabyle-Tamil mould) and is reported regardless.

usage: probe_fit.py PREFIX OUT.json [--csv OUT.csv]
Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ATILDE = "ɐ̃"
A = "ɐ"
UTILDE = "ũ"
U = "u"
CELLS = {"atilde": (ATILDE, A), "utilde": (UTILDE, U)}
RELS = [0.01, 0.1, 1.0]


def half_of(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def auc(pos, neg):
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rank_sum += r * sum(1 for kk in range(i, j) if allv[kk][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def best_threshold(pos, neg):
    best = (-1.0, 0.0)
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1]


def fit_lda(Xp, Xn, rel):
    """Standardised LDA direction. Returns (w, b, mu, sd) with score = w.z + b
    on z = (x-mu)/sd standardised by pooled fit-half statistics."""
    X = np.vstack([Xp, Xn]).astype("float64")
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Zp, Zn = (Xp - mu) / sd, (Xn - mu) / sd
    mp, mn = Zp.mean(0), Zn.mean(0)
    Cp = (Zp - mp).T @ (Zp - mp) / max(len(Zp) - 1, 1)
    Cn = (Zn - mn).T @ (Zn - mn) / max(len(Zn) - 1, 1)
    Sw = (Cp * (len(Zp) - 1) + Cn * (len(Zn) - 1)) / max(len(Zp) + len(Zn) - 2, 1)
    lam = rel * float(np.mean(np.diag(Sw)))
    w = np.linalg.solve(Sw + lam * np.eye(Sw.shape[0]), mp - mn)
    b = -0.5 * float(w @ (mp + mn))
    return w, b, mu, sd


def score(X, fit):
    w, b, mu, sd = fit
    return ((X.astype("float64") - mu) / sd) @ w + b


def rates(sp, sn, t):
    rec = float(np.mean(sp >= t)) if len(sp) else None
    fa = float(np.mean(sn >= t)) if len(sn) else None
    ba = (rec + 1.0 - fa) / 2.0 if rec is not None else None
    return rec, fa, ba, auc(list(sp), list(sn))


def load(prefix):
    meta = [json.loads(x) for x in open(str(prefix) + "_meta.jsonl", encoding="utf-8") if x.strip()]
    z = np.load(str(prefix) + "_pools.npz")
    return meta, z["span"].astype("float32"), z["win"].astype("float32"), [int(x) for x in z["layers"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix")
    ap.add_argument("out", type=Path)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    meta, span, win, layers = load(a.prefix)
    pools = {"span": span, "win": win}
    layers_at = {L: i for i, L in enumerate(layers)}
    halves = np.array([half_of(m["speaker"]) for m in meta])
    syms = [str(m["sym"]).replace("ː", "") for m in meta]

    results = {"schema": "ptnasal-hidden-probe-dev/1", "prefix": a.prefix,
               "n_tokens": len(meta), "layers": layers, "cells": {}}
    rows = []
    for cell, (pos_tok, neg_tok) in CELLS.items():
        is_pos = np.array([s == pos_tok for s in syms])
        is_neg = np.array([s == neg_tok for s in syms])
        results["cells"][cell] = {}
        for pool_name, arr in pools.items():
            for L in layers:
                X = arr[:, layers_at[L], :]
                for rel in RELS:
                    dirs = {}
                    for fit_h, rep_h, dname in ((0, 1, "fit0_rep1"), (1, 0, "fit1_rep0")):
                        fp = X[is_pos & (halves == fit_h)]
                        fn_ = X[is_neg & (halves == fit_h)]
                        rp = X[is_pos & (halves == rep_h)]
                        rn = X[is_neg & (halves == rep_h)]
                        if len(fp) < 20 or len(fn_) < 20 or len(rp) < 20 or len(rn) < 20:
                            dirs[dname] = None
                            continue
                        fit = fit_lda(fp, fn_, rel)
                        sp, sn = score(fp, fit), score(fn_, fit)
                        t = best_threshold(list(sp), list(sn))
                        rp_s, rn_s = score(rp, fit), score(rn, fit)
                        rec, fa, ba, A = rates(rp_s, rn_s, t)
                        dirs[dname] = {"threshold": float(t), "auc": A, "ba": ba,
                                       "recall": rec, "twin_fa": fa,
                                       "fit_pos": int(len(fp)), "fit_neg": int(len(fn_)),
                                       "rep_pos": int(len(rp)), "rep_neg": int(len(rn))}
                        rows.append({"cell": cell, "pooling": pool_name, "layer": L, "rel": rel,
                                     "direction": dname, "auc": A, "ba": ba, "recall": rec,
                                     "twin_fa": fa})
                    ok = [dirs[k] for k in dirs if dirs[k]]
                    key = f"{pool_name}_L{L}_rel{rel}"
                    results["cells"][cell][key] = {
                        "directions": dirs,
                        "min_auc": min(x["auc"] for x in ok) if ok else None,
                        "min_ba": min(x["ba"] for x in ok) if ok else None,
                    }
        # print best-by-min-auc configurations for this cell
        ranked = sorted(results["cells"][cell].items(),
                        key=lambda kv: (kv[1]["min_auc"] is not None, kv[1]["min_auc"] or -1),
                        reverse=True)
        print(f"== {cell}: top5 by min-direction AUC ==")
        for k, v in ranked[:5]:
            print(f"  {k:22s} minAUC={v['min_auc']} minBA={v['min_ba']}")
        prim = results["cells"][cell].get("span_L12_rel0.1")
        print(f"  primary span_L12_rel0.1: minAUC={prim['min_auc'] if prim else None} "
              f"minBA={prim['min_ba'] if prim else None}")

    a.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=["cell", "pooling", "layer", "rel", "direction",
                                               "auc", "ba", "recall", "twin_fa"])
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

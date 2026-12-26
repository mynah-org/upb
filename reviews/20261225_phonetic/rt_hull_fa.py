"""FA of Georgian ejective probes on codec round-trip HULL plain stops.

Trains per-place probes on REAL ka tokens (multiclass recipe), thresholds
on real DEV, then scores RT hull tokens (es plain stops through Mimi
encode->decode). Deployment-domain negative test for the measurer.
Also scores REAL hull tokens (same utterances' originals not available per
token; uses real hull token file split by hash) for comparison.

usage: rt_hull_fa.py REAL_TOKENS RT_HULL_TOKENS OUT.json
"""
import hashlib
import json
import math
import sys

import numpy as np

REAL_P, RTHULL_P, OUT = sys.argv[1:4]
PRIMARY = {"intervocalic", "initial"}
HULLPLACE = {"p": "lab", "t": "cor", "k": "vel"}


def part(fn):
    return int(hashlib.sha256(fn.encode()).hexdigest(), 16) % 3


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


real = [json.loads(l) for l in open(REAL_P) if l.strip()]
rthull = [json.loads(l) for l in open(RTHULL_P) if l.strip()]


def subset(rows, cls, place, split):
    return [r for r in rows if r["source"] == "ka" and r["cls"] == cls
            and r["place"] == place and r["ctx"] in PRIMARY and part(r["filename"]) == split]


def hull_rows(rows, place, split, ctxs):
    return [r for r in rows if r["source"] == "hull" and r["cls"] == "HULLPLAIN"
            and HULLPLACE.get(r["tok"]) == place and r["ctx"] in ctxs
            and part(r["filename"]) == split]


res = {}
for place in ["lab", "cor", "vel"]:
    tr_p = subset(real, "EJ", place, 0)
    tr_n = []
    for c in ("ASP", "VOI"):
        sub = subset(real, c, place, 0)
        sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        tr_n.extend(sub[:2 * len(tr_p)])
    Xtr = np.array([np.array(r["h16"], dtype=np.float64) for r in tr_p + tr_n])
    ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
    m = ridge_fit(Xtr, ytr)
    dv_p = subset(real, "EJ", place, 1)
    dv_a = subset(real, "ASP", place, 1)
    s_p = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_p]))
    s_a = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_a]))
    best_t, best_rec = None, -1
    for t in np.quantile(s_p, np.linspace(0.02, 0.995, 80)):
        if len(s_a) and float((s_a >= t).mean()) > 0.05:
            continue
        rec = float((s_p >= t).mean())
        if rec > best_rec:
            best_rec, best_t = rec, float(t)
    if best_t is None:
        best_t = float(np.quantile(s_p, 0.99))
    cell = {"thr": best_t}
    for label, rows, ctxs in (
            ("real_hull_primary", real, PRIMARY),
            ("real_hull_allctx", real, {"intervocalic", "initial", "other"}),
            ("rt_hull_primary", rthull, PRIMARY),
            ("rt_hull_allctx", rthull, {"intervocalic", "initial", "other"})):
        hn = hull_rows(rows, place, 2, ctxs)
        if hn:
            sn = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in hn]))
            k = int((sn >= best_t).sum())
            cell[label] = {"fa": float((sn >= best_t).mean()), "n": len(hn),
                           "wilson95": wilson(k, len(hn))}
        else:
            cell[label] = None
    res[place] = cell
    print(place, {k: (round(v["fa"], 3), v["n"]) if v else None for k, v in cell.items() if k != "thr"}, flush=True)
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1, default=str)
print("WROTE", OUT)

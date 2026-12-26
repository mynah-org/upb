"""Codec round-trip tier validation for the Georgian ejective probe.

Fits per-place EJ-vs-rest probes (negatives ASP+VOI same place) on REAL
tokens (hash-mod-3 train split), thresholds on REAL dev (FA_ASP<=.05,
max BA), evaluates on held-out REAL test and on CODEC ROUND-TRIP test tokens
(same partition, RT audio through Mimi encode->decode->extractor).
Hull FA uses real hull tokens (no RT hull captured; noted).

Gates (Neon Q1 codec tier, blocking): RT AUC-lo (bootstrap) >= 0.80,
BA >= 0.75, FA_ASP <= 0.15.

usage: ka_probe_codec.py REAL_TOKENS RT_TOKENS OUT.json
"""
import hashlib
import json
import sys

import numpy as np

REAL_P, RT_P, OUT = sys.argv[1:4]
PRIMARY_CTX = {"intervocalic", "initial"}
HULLPLACE = {"p": "lab", "t": "cor", "k": "vel"}


def part(r):
    return int(hashlib.sha256(r["filename"].encode()).hexdigest(), 16) % 3


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def auc_q(pos, neg):
    if not len(pos) or not len(neg):
        return None
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    r_sorted = ranks[order].copy()
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r_sorted[i:j + 1] = r_sorted[i:j + 1].mean()
        i = j + 1
    ranks[order] = r_sorted
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


real = load(REAL_P)
rt = load(RT_P)


def subset(rows, cls, place, split):
    return [r for r in rows if r["source"] == "ka" and r["cls"] == cls
            and r["place"] == place and r["ctx"] in PRIMARY_CTX and part(r) == split]


def hull_subset(rows, place, split):
    return [r for r in rows if r["source"] == "hull" and r["cls"] == "HULLPLAIN"
            and HULLPLACE.get(r["tok"]) == place and r["ctx"] in PRIMARY_CTX
            and part(r) == split]


def eval_set(m, thr, pos, negs_by_cls, arm):
    if not pos:
        return {"skipped": "no pos"}
    sp = ridge_pred(m, np.array([np.array(r[arm], dtype=np.float64) for r in pos]))
    out = {"n_pos": len(pos), "recall": float((sp >= thr).mean())}
    alln = []
    for k, nrs in negs_by_cls.items():
        if not nrs:
            out[f"fa_{k}"] = None
            continue
        sn = ridge_pred(m, np.array([np.array(r[arm], dtype=np.float64) for r in nrs]))
        alln.append(sn)
        out[f"fa_{k}"] = float((sn >= thr).mean())
        out[f"auc_vs_{k}"] = auc_q(sp, sn)
        out[f"n_{k}"] = len(nrs)
    if alln:
        sn = np.concatenate(alln)
        out["auc_pooled"] = auc_q(sp, sn)
        out["ba_pooled"] = 0.5 * (out["recall"] + float((sn < thr).mean()))
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(200):
            ip = rng.choice(len(sp), len(sp), replace=True)
            in_ = rng.choice(len(sn), len(sn), replace=True)
            bs.append(auc_q(sp[ip], sn[in_]))
        out["auc_lo95_boot"] = float(np.quantile(bs, 0.025))
    return out


results = {}
for arm in ["h16", "h20"]:
    results[arm] = {}
    for place in ["lab", "cor", "vel"]:
        tr_p = subset(real, "EJ", place, 0)
        tr_n = [r for c in ("ASP", "VOI") for r in subset(real, c, place, 0)]
        # balanced cap per negative class at 2x pos
        tr_n_bal = []
        for c in ("ASP", "VOI"):
            sub = [r for r in tr_n if r["cls"] == c]
            sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
            tr_n_bal.extend(sub[:2 * len(tr_p)])
        if min(len(tr_p), len(tr_n_bal)) < 20:
            results[arm][place] = {"skipped": "small train"}
            continue
        Xtr = np.array([np.array(r[arm], dtype=np.float64) for r in tr_p + tr_n_bal])
        ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n_bal))
        m = ridge_fit(Xtr, ytr)
        dv_p = subset(real, "EJ", place, 1)
        dv_a = subset(real, "ASP", place, 1)
        s_dvp = ridge_pred(m, np.array([np.array(r[arm], dtype=np.float64) for r in dv_p]))
        s_dva = ridge_pred(m, np.array([np.array(r[arm], dtype=np.float64) for r in dv_a]))
        ths = np.quantile(s_dvp, np.linspace(0.02, 0.995, 80))
        best_t, best_ba = None, -1
        for t in ths:
            if len(s_dva) and float((s_dva >= t).mean()) > 0.05:
                continue
            ba = float((s_dvp >= t).mean()) if len(s_dvp) else 0.0
            if ba > best_ba:
                best_ba, best_t = ba, float(t)
        if best_t is None:
            best_t = float(np.quantile(s_dvp, 0.99)) if len(s_dvp) else 0.5
        real_te = eval_set(m, best_t, subset(real, "EJ", place, 2),
                           {"ASP": subset(real, "ASP", place, 2),
                            "VOI": subset(real, "VOI", place, 2),
                            "HULL": hull_subset(real, place, 2)}, arm)
        rt_te = eval_set(m, best_t, subset(rt, "EJ", place, 2),
                         {"ASP": subset(rt, "ASP", place, 2),
                          "VOI": subset(rt, "VOI", place, 2),
                          "HULL": hull_subset(real, place, 2)}, arm)
        results[arm][place] = {"thr": best_t, "real_test": real_te, "rt_test": rt_te}
        print(arm, place, "real auc", real_te.get("auc_pooled"),
              "RT auc", rt_te.get("auc_pooled"), "RT lo", rt_te.get("auc_lo95_boot"),
              "RT ba", rt_te.get("ba_pooled"), "RT faASP", rt_te.get("fa_ASP"), flush=True)
with open(OUT, "w") as fh:
    json.dump(results, fh, indent=1, default=str)
print("WROTE", OUT)

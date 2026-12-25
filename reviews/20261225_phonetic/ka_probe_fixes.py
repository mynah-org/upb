"""Neon2 CPU fix pass on the Georgian ejective probe.

1. Hull FA with ALL contexts (primary-ctx hull test n was 26/9496 because
   it/es stops are mostly geminate/cluster contexts): refit per-place
   multiclass (real tokens, tri-split, dev threshold) and report hull FA
   per ctx + pooled with Wilson CIs.
2. Span-offset diagnostic: burst_rise_frame distribution within span by
   class (alignment localization sanity; acoustic arm was at chance).
3. Pooled real+RT training: fit on real-train + RT-train, threshold on
   real+RT dev, evaluate RT test FA_ASP/recall — does pooling fix the
   codec FA_ASP inflation (.107-.125 vs .05 gate)?

usage: ka_probe_fixes.py REAL_TOKENS RT_TOKENS OUT.json
"""
import hashlib
import json
import math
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


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


real = load(REAL_P)
rt = load(RT_P)
ARM = "h16"
res = {}

# --- 2. span-offset diagnostic (real tokens, primary ctx) ---
diag = {}
for cls in ("EJ", "ASP", "VOI"):
    rs = [r for r in real if r["source"] == "ka" and r["cls"] == cls
          and r["ctx"] in PRIMARY_CTX]
    # burst position as fraction of span: burst_rise_frame is in 5ms units
    # within seg; span frames = span_ms/5
    frac = []
    for r in rs:
        span_frames = r["span_ms"] / 5.0
        if span_frames > 0:
            frac.append(r["burst_rise_frame"] / span_frames)
    frac = np.array(frac)
    diag[cls] = {"n": len(frac),
                 "burst_frac_median": float(np.median(frac)) if len(frac) else None,
                 "burst_frac_iqr": [float(np.quantile(frac, 0.25)),
                                    float(np.quantile(frac, 0.75))] if len(frac) else None,
                 "span_ms_median": float(np.median([r["span_ms"] for r in rs])) if rs else None}
res["span_diag"] = diag
print("span diag:", json.dumps(diag)[:400], flush=True)


def subset(rows, cls, place, split, ctxs=PRIMARY_CTX):
    return [r for r in rows if r["source"] == "ka" and r["cls"] == cls
            and r["place"] == place and r["ctx"] in ctxs and part(r) == split]


def fit_cell(place, train_rows_list):
    """train_rows_list: list of token lists (real and/or rt) for training."""
    tr_p, tr_n_bal = [], []
    for rows in train_rows_list:
        tr_p += subset(rows, "EJ", place, 0)
    for c in ("ASP", "VOI"):
        sub = []
        for rows in train_rows_list:
            sub += subset(rows, c, place, 0)
        sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        tr_n_bal.extend(sub[:2 * len(tr_p)])
    Xtr = np.array([np.array(r[ARM], dtype=np.float64) for r in tr_p + tr_n_bal])
    ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n_bal))
    return ridge_fit(Xtr, ytr), tr_p


def dev_threshold(m, place, rows_list):
    dv_p, dv_a = [], []
    for rows in rows_list:
        dv_p += subset(rows, "EJ", place, 1)
        dv_a += subset(rows, "ASP", place, 1)
    s_p = ridge_pred(m, np.array([np.array(r[ARM], dtype=np.float64) for r in dv_p]))
    s_a = ridge_pred(m, np.array([np.array(r[ARM], dtype=np.float64) for r in dv_a]))
    best_t, best_ba = None, -1
    for t in np.quantile(s_p, np.linspace(0.02, 0.995, 80)):
        if len(s_a) and float((s_a >= t).mean()) > 0.05:
            continue
        ba = float((s_p >= t).mean())
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t if best_t is not None else float(np.quantile(s_p, 0.99))


def evaluate(m, thr, place, rows, label):
    pos = subset(rows, "EJ", place, 2)
    if not pos:
        return {"skipped": "no pos"}
    sp = ridge_pred(m, np.array([np.array(r[ARM], dtype=np.float64) for r in pos]))
    out = {"label": label, "n_pos": len(pos), "recall": float((sp >= thr).mean())}
    for c in ("ASP", "VOI"):
        nrs = subset(rows, c, place, 2)
        if nrs:
            sn = ridge_pred(m, np.array([np.array(r[ARM], dtype=np.float64) for r in nrs]))
            k = int((sn >= thr).sum())
            out[f"fa_{c}"] = {"fa": float((sn >= thr).mean()), "n": len(nrs),
                              "wilson95": wilson(k, len(nrs)),
                              "auc": auc_q(sp, sn)}
    # hull: ALL ctx, real tokens only (same for both evals)
    hn = [r for r in real if r["source"] == "hull" and r["cls"] == "HULLPLAIN"
          and HULLPLACE.get(r["tok"]) == place and part(r) == 2]
    if hn:
        sn = ridge_pred(m, np.array([np.array(r[ARM], dtype=np.float64) for r in hn]))
        k = int((sn >= thr).sum())
        out["fa_HULL_allctx"] = {"fa": float((sn >= thr).mean()), "n": len(hn),
                                 "wilson95": wilson(k, len(hn)),
                                 "auc": auc_q(sp, sn)}
        for ctx in ("intervocalic", "initial", "other"):
            hc = [r for r in hn if r["ctx"] == ctx]
            if hc:
                sc = ridge_pred(m, np.array([np.array(r[ARM], dtype=np.float64) for r in hc]))
                out[f"fa_HULL_{ctx}"] = {"fa": float((sc >= thr).mean()), "n": len(hc)}
    return out


res["cells"] = {}
for place in ["lab", "cor", "vel"]:
    m_real, _ = fit_cell(place, [real])
    thr_real = dev_threshold(m_real, place, [real])
    m_pool, _ = fit_cell(place, [real, rt])
    thr_pool = dev_threshold(m_pool, place, [real, rt])
    res["cells"][place] = {
        "real_trained": {"thr": thr_real,
                         "real_test": evaluate(m_real, thr_real, place, real, "real"),
                         "rt_test": evaluate(m_real, thr_real, place, rt, "rt")},
        "pooled_trained": {"thr": thr_pool,
                           "rt_test": evaluate(m_pool, thr_pool, place, rt, "rt_pooled")},
    }
    rt_c = res["cells"][place]
    print(place, "real-trained RT FA_ASP", rt_c["real_trained"]["rt_test"].get("fa_ASP"),
          "pooled RT FA_ASP", rt_c["pooled_trained"]["rt_test"].get("fa_ASP"),
          "pooled RT recall", rt_c["pooled_trained"]["rt_test"].get("recall"), flush=True)

with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1, default=str)
print("WROTE", OUT)

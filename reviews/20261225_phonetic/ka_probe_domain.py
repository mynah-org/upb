"""Domain-adapted ejective probe: positives RT-EJ, negatives RT + TTS-domain.

Real-trained probes fail on generated audio (TTS FA lab .40 / cor .18 /
vel .79). Acquisition readout happens on GENERATED audio, so the measurer
must be calibrated in that domain:
- positives: codec round-trip EJ tokens (ka RT extraction);
- negatives: RT ASP/VOI (same corpus, codec domain) + TTS-generated plain
  stops (PT FREECAP generations, labels from conditioning IPA plain stops)
  + TTS DE gallery stops (small n).
Split by filename-hash mod 3 (train/dev/test) across all sources.
Threshold on dev under FA constraints (RT-ASP<=.05, TTSplain<=.10).
Report per-place AUC/BA/recall + FA by negative source with Wilson CIs.
Gates (proposed, labelled): AUC>=.90, BA>=.85, FA_RTASP<=.05,
FA_TTSplain<=.10, FA_TTSde<=.20 (small-n source).

usage: ka_probe_domain.py RT_TOKENS TTS_PT_TOKENS TTS_DE_TOKENS OUT.json
"""
import hashlib
import json
import math
import os
import sys

import numpy as np

RT_P, TTSPT_P, TTSDE_P, OUT = sys.argv[1:5]
REAL_P = os.environ.get("REAL_TOKENS", "")
PRIMARY = {"intervocalic", "initial"}


def part(fn):
    return int(hashlib.sha256(fn.encode()).hexdigest(), 16) % 3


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


rt = [json.loads(l) for l in open(RT_P) if l.strip()]
real = [json.loads(l) for l in open(REAL_P) if l.strip()] if REAL_P else []
tts_pt = [json.loads(l) for l in open(TTSPT_P) if l.strip()]
tts_de = [json.loads(l) for l in open(TTSDE_P) if l.strip()]


def rt_subset(cls, place, split, pool_real=False):
    src = (rt + real) if pool_real else rt
    return [r for r in src if r["source"] == "ka" and r["cls"] == cls
            and r["place"] == place and r["ctx"] in PRIMARY
            and part(r["filename"]) == split]


def tts_subset(rows, place, split):
    return [r for r in rows if r["place"] == place and r["ctx"] in PRIMARY
            and part(r["filename"]) == split]


results = {}
for place in ["lab", "cor", "vel"]:
    tr_p = rt_subset("EJ", place, 0, pool_real=True)
    neg_srcs = {
        "RTASP": rt_subset("ASP", place, 0),
        "RTVOI": rt_subset("VOI", place, 0),
        "TTSPT": tts_subset(tts_pt, place, 0),
        "TTSDE": tts_subset(tts_de, place, 0),
    }
    # balanced: cap each negative source at 2x positives
    tr_n = []
    for k, sub in neg_srcs.items():
        sub = sorted(sub, key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        tr_n.extend(sub[:2 * len(tr_p)])
    if min(len(tr_p), len(tr_n)) < 20:
        results[place] = {"skipped": "small", "n_pos": len(tr_p), "n_neg": len(tr_n)}
        continue
    Xtr = np.array([np.array(r["h16"], dtype=np.float64) for r in tr_p + tr_n])
    ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
    m = ridge_fit(Xtr, ytr)
    # threshold on dev
    dv_p = rt_subset("EJ", place, 1, pool_real=True)
    dv_s = {k: (rt_subset("ASP", place, 1) if k == "RTASP" else
                rt_subset("VOI", place, 1) if k == "RTVOI" else
                tts_subset(tts_pt if k == "TTSPT" else tts_de, place, 1))
            for k in neg_srcs}
    s_p = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in dv_p]))
    s_dv = {k: (ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in v]))
                if v else np.array([])) for k, v in dv_s.items()}
    best_t, best_rec = None, -1
    for t in np.quantile(s_p, np.linspace(0.02, 0.995, 80)):
        fa_a = float((s_dv["RTASP"] >= t).mean()) if len(s_dv["RTASP"]) else 0.0
        fa_t = float((s_dv["TTSPT"] >= t).mean()) if len(s_dv["TTSPT"]) else 0.0
        if fa_a > 0.05 or fa_t > 0.10:
            continue
        rec = float((s_p >= t).mean())
        if rec > best_rec:
            best_rec, best_t = rec, float(t)
    if best_t is None:
        best_t = float(np.quantile(s_p, 0.99))
    # test
    te_p = rt_subset("EJ", place, 2)
    sp = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in te_p]))
    cell = {"thr": best_t, "dev_recall": best_rec, "n_pos_te": len(te_p),
            "recall_te": float((sp >= best_t).mean()) if len(te_p) else None}
    te_srcs = {
        "RTASP": rt_subset("ASP", place, 2),
        "RTVOI": rt_subset("VOI", place, 2),
        "TTSPT": tts_subset(tts_pt, place, 2),
        "TTSDE": tts_subset(tts_de, place, 2),
    }
    alln = []
    for k, nrs in te_srcs.items():
        if not nrs:
            cell[f"fa_{k}"] = None
            continue
        sn = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in nrs]))
        alln.append(sn)
        kk = int((sn >= best_t).sum())
        cell[f"fa_{k}"] = {"fa": float((sn >= best_t).mean()), "n": len(nrs),
                           "wilson95": wilson(kk, len(nrs)), "auc": auc_q(sp, sn)}
    if alln:
        sn = np.concatenate(alln)
        cell["auc_pooled"] = auc_q(sp, sn)
        cell["ba_pooled"] = 0.5 * (cell["recall_te"] + float((sn < best_t).mean()))
    results[place] = cell
    print(place, "auc", cell.get("auc_pooled"), "ba", cell.get("ba_pooled"),
          "recall", cell.get("recall_te"),
          {k: (round(v["fa"], 3) if v else None) for k, v in cell.items() if k.startswith("fa_")},
          flush=True)
with open(OUT, "w") as fh:
    json.dump(results, fh, indent=1, default=str)
print("WROTE", OUT)

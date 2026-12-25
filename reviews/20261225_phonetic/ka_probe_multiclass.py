"""Multiclass laryngeal probe validation (fix for aspiration shortcut).

Binary EJ-vs-ASP probes learn '-aspirated' (hull FA 0.86-0.93, cross-place
AUC 0.065 inverted). Correct formulation: per-place EJ-vs-rest where rest =
{ASP same place, VOI same place, HULLPLAIN same place}. Report AUC, BA at
train-Youden threshold, and FA separately on each negative subclass.
Sentence-disjoint split (filename hash parity), primary ctx only.
Arms: h16, h20, h16+acoustic. Gates: AUC>=.90, BA>=.85, FA_ASP<=.05,
FA_VOI<=.10, FA_HULL<=.10 (per place and pooled).

usage: ka_probe_multiclass.py TOKENS OUT.json
"""
import hashlib
import json
import sys

import numpy as np

TOK_P, OUT = sys.argv[1:3]
rows = [json.loads(l) for l in open(TOK_P) if l.strip()]
ACOUSTIC = ["closure_voicing", "burst_rise_frame", "post60_hf_ratio",
            "burst_hf_ratio", "seg_rms", "span_ms"]
PRIMARY_CTX = {"intervocalic", "initial"}


def F(r, arm):
    if arm == "acoustic":
        return np.array([r[k] for k in ACOUSTIC], dtype=np.float64)
    if arm == "h16+ac":
        return np.concatenate([np.array(r["h16"], dtype=np.float64),
                               [r[k] for k in ACOUSTIC]])
    return np.array(r[arm], dtype=np.float64)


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
    # rank-based with tie averaging via scipy-free argsort on merged scores
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # tie-average
    ss = s[order]
    i = 0
    r_sorted = ranks[order]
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


def _h(r):
    return int(hashlib.sha256(r["filename"].encode()).hexdigest(), 16) % 3


def is_train(r):
    return _h(r) == 0


def is_dev(r):
    return _h(r) == 1


def is_test(r):
    return _h(r) == 2


ka = [r for r in rows if r["source"] == "ka" and r["ctx"] in PRIMARY_CTX]
hull = [r for r in rows if r["source"] == "hull" and r["ctx"] in PRIMARY_CTX]
HULLPLACE = {"p": "lab", "t": "cor", "k": "vel"}


def cell(place, arm):
    pos = [r for r in ka if r["cls"] == "EJ" and r["place"] == place]
    negs = {
        "ASP": [r for r in ka if r["cls"] == "ASP" and r["place"] == place],
        "VOI": [r for r in ka if r["cls"] == "VOI" and r["place"] == place],
        "HULL": [r for r in hull if HULLPLACE.get(r["tok"]) == place],
    }
    tr_p = [r for r in pos if is_train(r)]
    te_p = [r for r in pos if is_test(r)]
    tr_n = [r for k in negs for r in negs[k] if is_train(r)]
    if min(len(tr_p), len(te_p), len(tr_n)) < 20:
        return {"place": place, "arm": arm, "skipped": "small",
                "n": [len(tr_p), len(te_p), len(tr_n)]}
    # class-balanced training: cap each negative subclass at 2x positives
    cap = 2 * len(tr_p)
    tr_n_bal = []
    for k in negs:
        sub = [r for r in negs[k] if is_train(r)]
        sub.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        tr_n_bal.extend(sub[:cap])
    Xtr = np.array([F(r, arm) for r in tr_p + tr_n_bal])
    ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n_bal))
    m = ridge_fit(Xtr, ytr)
    s_tr = ridge_pred(m, Xtr)
    # threshold: highest DEV BA subject to FA_ASP<=.05 and FA_HULL<=.10 on DEV
    dv_p = [r for r in pos if is_dev(r)]
    dv_n = {k: [r for r in v if is_dev(r)] for k, v in negs.items()}
    s_dvp = ridge_pred(m, np.array([F(r, arm) for r in dv_p])) if dv_p else np.array([])
    s_dv = {k: (ridge_pred(m, np.array([F(r, arm) for r in v])) if v else np.array([]))
            for k, v in dv_n.items()}
    dv_all = np.concatenate([s_dvp] + [v for v in s_dv.values() if len(v)]) if len(s_dvp) else np.array([])
    ths = np.quantile(dv_all, np.linspace(0.02, 0.995, 80)) if len(dv_all) else np.array([0.5])
    best_t, best_ba = None, -1
    for t in ths:
        fa_a = float((s_dv["ASP"] >= t).mean()) if len(s_dv["ASP"]) else 0.0
        fa_h = float((s_dv["HULL"] >= t).mean()) if len(s_dv["HULL"]) else 0.0
        if fa_a > 0.05 or fa_h > 0.10:
            continue
        rec = float((s_dvp >= t).mean()) if len(s_dvp) else 0.0
        neg_all = np.concatenate([v for v in s_dv.values() if len(v)]) if any(len(v) for v in s_dv.values()) else np.array([])
        spec = float((neg_all < t).mean()) if len(neg_all) else 0.0
        ba = 0.5 * (rec + spec)
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    if best_t is None:
        best_t, best_ba = float(np.quantile(dv_all, 0.99)) if len(dv_all) else 0.5, -1.0
    sp = ridge_pred(m, np.array([F(r, arm) for r in te_p]))
    out = {"place": place, "arm": arm, "thr": best_t,
           "recall_ej": float((sp >= best_t).mean()), "n_pos_te": len(te_p)}
    all_neg_scores = []
    fas = {}
    for k, nrs in negs.items():
        te_n = [r for r in nrs if is_test(r)]
        if not te_n:
            fas[k] = None
            continue
        sn = ridge_pred(m, np.array([F(r, arm) for r in te_n]))
        all_neg_scores.append(sn)
        fas[k] = {"fa": float((sn >= best_t).mean()), "n": len(te_n),
                  "auc_vs_ej": auc_q(sp, sn)}
    out["fa_by_class"] = fas
    if all_neg_scores:
        sn_all = np.concatenate(all_neg_scores)
        out["auc_pooled"] = auc_q(sp, sn_all)
        out["ba_pooled"] = 0.5 * (out["recall_ej"] + float((sn_all < best_t).mean()))
    return out


results = {}
for arm in ["h16", "h20", "h16+ac", "acoustic"]:
    arm_name = "h16_acoustic" if arm == "h16+ac" else arm
    results[arm_name] = {pl: cell(pl, arm) for pl in ["lab", "cor", "vel"]}
    for pl, c in results[arm_name].items():
        print(arm_name, pl, "auc_pool", c.get("auc_pooled"), "ba", c.get("ba_pooled"),
              "FA", {k: (round(v["fa"], 3) if v else None) for k, v in c.get("fa_by_class", {}).items()},
              flush=True)
with open(OUT, "w") as fh:
    json.dump(results, fh, indent=1, default=str)
print("WROTE", OUT)

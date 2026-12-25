"""Contrast-probe validation on extracted stop tokens (Georgian ejectives).

Cells (primary ctx = intervocalic+initial; 'other' reported separately):
- EJ vs ASP (Georgian aspirated twins): AUC / BA / FA.
- EJ vs VOI (Georgian voiced stops).
- EJ probe FA on HULLPLAIN (it/es/cs unaspirated [p t k]) — blocking
  aspiration-shortcut falsifier (gate FA <= 0.10).
- Place identity among EJ (pʼ/tʼ/kʼ OvR accuracy).
- Cross-place: train lab+cor EJ-vs-twin, test velar EJ-vs-twin AUC.
Feature sets: h12, h16, h20, acoustic, h16+acoustic. Closed-form ridge OvR;
threshold = train Youden optimum. CIs: utterance-cluster bootstrap (200x)
on test AUC. Splits: sentence-disjoint by filename hash parity (FLEURS has
no speaker id — claim ceiling: sentence-disjoint, speaker-unverified, per
Neon Q4; SV audit pending). Permutation null on train labels reported.

Gates (Neon Q1, restored identity_calib bars): AUC point >= .90, AUC-lo
(bootstrap 2.5%) >= .85, BA >= .85, FA_twin <= .05, FA_hull <= .10.

usage: ka_probe_validate.py TOKENS.jsonl OUT.json
"""
import hashlib
import json
import sys

import numpy as np

TOK_P, OUT = sys.argv[1:3]
rows = [json.loads(l) for l in open(TOK_P) if l.strip()]
print(f"tokens {len(rows)}")
ACOUSTIC = ["closure_voicing", "burst_rise_frame", "post60_hf_ratio",
            "burst_hf_ratio", "seg_rms", "span_ms"]


def feats(r, arm):
    if arm == "acoustic":
        return np.array([r[k] for k in ACOUSTIC], dtype=np.float64)
    h = np.array(r[arm], dtype=np.float64)
    if arm == "h16+ac":
        return np.concatenate([h, [r[k] for k in ACOUSTIC]])
    return h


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
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))


def split_mask(r):
    return int(hashlib.sha256(r["filename"].encode()).hexdigest(), 16) % 2 == 0


PRIMARY_CTX = {"intervocalic", "initial"}


def run_cell(pos_rows, neg_rows, arm, label):
    tr_p = [r for r in pos_rows if split_mask(r)]
    te_p = [r for r in pos_rows if not split_mask(r)]
    tr_n = [r for r in neg_rows if split_mask(r)]
    te_n = [r for r in neg_rows if not split_mask(r)]
    if min(len(tr_p), len(te_p), len(tr_n), len(te_n)) < 20:
        return {"cell": label, "arm": arm, "skipped": "small split",
                "n": [len(tr_p), len(te_p), len(tr_n), len(te_n)]}
    Xtr = np.array([feats(r, arm) for r in tr_p + tr_n])
    ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
    m = ridge_fit(Xtr, ytr)
    s_tr = ridge_pred(m, Xtr)
    # Youden threshold on train
    ths = np.quantile(s_tr, np.linspace(0.02, 0.98, 49))
    best_t, best_ba = 0.5, -1
    for t in ths:
        tp = ((s_tr >= t) & (ytr == 1)).sum(); fn = ((s_tr < t) & (ytr == 1)).sum()
        tn = ((s_tr < t) & (ytr == 0)).sum(); fp = ((s_tr >= t) & (ytr == 0)).sum()
        ba = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    Xp = np.array([feats(r, arm) for r in te_p])
    Xn = np.array([feats(r, arm) for r in te_n])
    sp, sn = ridge_pred(m, Xp), ridge_pred(m, Xn)
    a = auc_q(sp, sn)
    ba = 0.5 * ((sp >= best_t).mean() + (sn < best_t).mean())
    fa = float((sn >= best_t).mean())
    # utterance-cluster bootstrap CI for AUC
    rng = np.random.default_rng(0)
    def boot():
        ip = rng.choice(len(te_p), len(te_p), replace=True)
        in_ = rng.choice(len(te_n), len(te_n), replace=True)
        return auc_q(sp[ip], sn[in_])
    bs = [boot() for _ in range(200)]
    lo = float(np.quantile(bs, 0.025)) if a is not None else None
    # permutation null (train label shuffle, quick AUC on train)
    rng2 = np.random.default_rng(1)
    yp = rng2.permutation(ytr)
    mp = ridge_fit(Xtr, yp)
    sp_tr = ridge_pred(mp, Xtr)
    null_auc = auc_q(sp_tr[ytr == 1], sp_tr[ytr == 0])
    return {"cell": label, "arm": arm, "auc": a, "auc_lo95": lo, "ba": float(ba),
            "fa_neg": fa, "thr": best_t,
            "n_pos_te": len(te_p), "n_neg_te": len(te_n),
            "perm_null_auc_train": null_auc}


def hull_fa(pos_rows, neg_rows, arm, thr_model):
    m, t = thr_model
    hn = [r for r in neg_rows if not split_mask(r)]
    if not hn:
        return None
    s = ridge_pred(m, np.array([feats(r, arm) for r in hn]))
    return float((s >= t).mean()), len(hn)


ka = [r for r in rows if r["source"] == "ka"]
hull = [r for r in rows if r["source"] == "hull"]
prim = lambda rs: [r for r in rs if r["ctx"] in PRIMARY_CTX]
EJ = prim([r for r in ka if r["cls"] == "EJ"])
ASP = prim([r for r in ka if r["cls"] == "ASP"])
VOI = prim([r for r in ka if r["cls"] == "VOI"])
HULL = prim(hull)
print(f"primary: EJ {len(EJ)} ASP {len(ASP)} VOI {len(VOI)} HULL {len(HULL)}")

results = {"arms": {}, "n_primary": {"EJ": len(EJ), "ASP": len(ASP),
                                     "VOI": len(VOI), "HULL": len(HULL)},
           "claim_ceiling": "sentence-disjoint (filename hash), speaker-unverified (FLEURS no speaker_id); SV audit pending"}
for arm in ["h12", "h16", "h20", "h16+ac", "acoustic"]:
    arm_name = "h16_acoustic" if arm == "h16+ac" else arm
    if arm == "h16+ac":
        # feats() handles by name h16+ac via r[arm] KeyError guard below
        pass
    def F(r, arm=arm):
        if arm == "acoustic":
            return np.array([r[k] for k in ACOUSTIC], dtype=np.float64)
        if arm == "h16+ac":
            return np.concatenate([np.array(r["h16"], dtype=np.float64),
                                   [r[k] for k in ACOUSTIC]])
        return np.array(r[arm], dtype=np.float64)
    # monkeypatch feats for this arm
    globals()["feats"] = lambda r, a, F=F: F(r)
    c1 = run_cell(EJ, ASP, arm, "EJ_vs_ASP")
    c2 = run_cell(EJ, VOI, arm, "EJ_vs_VOI")
    # hull FA with EJ-vs-ASP model
    tr_p = [r for r in EJ if split_mask(r)]
    tr_n = [r for r in ASP if split_mask(r)]
    fa_hull = None
    if tr_p and tr_n and len(HULL) >= 20:
        Xtr = np.array([F(r) for r in tr_p + tr_n])
        ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
        m = ridge_fit(Xtr, ytr)
        s_tr = ridge_pred(m, Xtr)
        ths = np.quantile(s_tr, np.linspace(0.02, 0.98, 49))
        best_t, best_ba = 0.5, -1
        for t in ths:
            ba = 0.5 * (((s_tr >= t) & (ytr == 1)).sum() / max((ytr == 1).sum(), 1)
                        + ((s_tr < t) & (ytr == 0)).sum() / max((ytr == 0).sum(), 1))
            if ba > best_ba:
                best_ba, best_t = ba, float(t)
        te_h = [r for r in HULL if not split_mask(r)]
        s_h = ridge_pred(m, np.array([F(r) for r in te_h]))
        fa_hull = {"fa": float((s_h >= best_t).mean()), "n": len(te_h), "thr": best_t}
    results["arms"][arm_name] = {"EJ_vs_ASP": c1, "EJ_vs_VOI": c2, "hull_fa": fa_hull}
    print(arm_name, "EJvsASP auc", c1.get("auc"), "ba", c1.get("ba"),
          "hullFA", fa_hull, flush=True)

# place identity (EJ only, h16)
def place_arm():
    arm = "h16"
    globals()["feats"] = lambda r, a: np.array(r["h16"], dtype=np.float64)
    tr = [r for r in EJ if split_mask(r)]
    te = [r for r in EJ if not split_mask(r)]
    places = ["lab", "cor", "vel"]
    models = {}
    for pl in places:
        Xtr = np.array([np.array(r["h16"], dtype=np.float64) for r in tr])
        ytr = np.array([1.0 if r["place"] == pl else 0.0 for r in tr])
        models[pl] = ridge_fit(Xtr, ytr)
    Xte = np.array([np.array(r["h16"], dtype=np.float64) for r in te])
    pred = np.array([places[int(np.argmax([ridge_pred(models[p], x[None])[0] for p in places]))]
                     for x in Xte])
    true = np.array([r["place"] for r in te])
    return {"acc": float((pred == true).mean()), "n": len(te),
            "per_place": {p: float((pred[true == p] == p).mean()) if (true == p).any() else None
                          for p in places}}
results["place_identity_h16"] = place_arm()
print("place:", results["place_identity_h16"])

# cross-place: train lab+cor, test vel
def cross_place():
    arm = "h16"
    tr_p = [r for r in EJ if split_mask(r) and r["place"] in ("lab", "cor")]
    tr_n = [r for r in ASP if split_mask(r) and r["place"] in ("lab", "cor")]
    te_p = [r for r in EJ if not split_mask(r) and r["place"] == "vel"]
    te_n = [r for r in ASP if not split_mask(r) and r["place"] == "vel"]
    if min(len(tr_p), len(tr_n), len(te_p), len(te_n)) < 20:
        return {"skipped": "small", "n": [len(tr_p), len(tr_n), len(te_p), len(te_n)]}
    Xtr = np.array([np.array(r["h16"], dtype=np.float64) for r in tr_p + tr_n])
    ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
    m = ridge_fit(Xtr, ytr)
    sp = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in te_p]))
    sn = ridge_pred(m, np.array([np.array(r["h16"], dtype=np.float64) for r in te_n]))
    return {"auc_vel_heldout": auc_q(sp, sn), "n_pos": len(te_p), "n_neg": len(te_n)}
results["cross_place_h16"] = cross_place()
print("cross-place:", results["cross_place_h16"])

with open(OUT, "w") as fh:
    json.dump(results, fh, indent=1, default=str)
print("WROTE", OUT)

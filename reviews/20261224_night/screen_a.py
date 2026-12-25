"""Variant (a) frozen-head screen on existing TFPROBE captures (CPU).

2-channel head: p_hat progress (ridge, trained on on-track cells
base/slow/fast/pause/trunc with manip targets) + m_hat on-track
(logistic ridge, frame-level; diverged frames from text/audio
mismatch+suffix cells). Speaker-disjoint train/test (even speakers
train, same convention as m1_analysis). Gates (INDUCTION_PREREG):
- TEXT_SUFFIX_SWAP: post-divergence p_hat advance <= 0.08 (mean p_hat
  over last 10% of frames vs 0.70 target plateau);
- TEXT_MISMATCH: m_hat terminal AUC >= 0.90 (Neon rule: >=0.80 and
  +0.15 over length baseline already shown by forensics), max p_hat
  over frames <= 0.20 median;
- frame-level m_hat AUC on diverged frames.
Arms: linear z; linear z+L12+L20; MLP(z+L12+L20) for m_hat.
usage: screen_a.py ROOT MANIFEST_PT OUT.json
"""
import importlib.util, json, os, sys
import numpy as np

spec = importlib.util.spec_from_file_location("m1a", "/tmp/m1_analysis.py")
m1a = importlib.util.module_from_spec(spec); spec.loader.exec_module(m1a)

ROOT, MAN_PT, OUT = sys.argv[1:4]
man = {}
for l in open(MAN_PT):
    if l.strip():
        r = json.loads(l)
        if r.get("filename"): man[r["filename"]] = r

CELLS_ON = ["ptbase", "ptslow", "ptfast", "ptpause", "pttrunc"]
CELLS_DIV = ["pttextmismatch", "ptmismatch", "pttextsuffix", "ptsuffix"]
data = {}
for c in CELLS_ON + CELLS_DIV + ["pttextextend"]:
    data[c] = m1a.cell_arrays(ROOT, c, man)
base = data["ptbase"]
tr_spk = m1a.speaker_split(base)
def split(rows):
    return ([r for r in rows if str(r["speaker"]) in tr_spk],
            [r for r in rows if str(r["speaker"]) not in tr_spk])

def diverged_mask(r):
    if r["kind"] == "mismatch":
        return np.ones(len(r["p"]), dtype=bool)
    if r["kind"] == "suffix":
        return (r["p"] >= 0.7 - 1e-9) & (np.arange(len(r["p"])) >= int(0.7 * r["T"]))
    return np.zeros(len(r["p"]), dtype=bool)

def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym

def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w

def auc(pos, neg):
    if not pos or not neg: return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))

def feats_of(r, taps):
    return np.concatenate([r["feats"][t] for t in taps], axis=1)

ARMS = {"lin_z": (["z"], "lin"), "lin_zL12L20": (["z", "L12", "L20"], "lin"),
        "mlp_zL12L20": (["z", "L12", "L20"], "mlp")}
results = {"arms": {}}
for arm, (taps, kind) in ARMS.items():
    # p_hat ridge on on-track train
    Xtr = np.concatenate([feats_of(r, taps) for c in CELLS_ON for r in split(data[c])[0]])
    ytr = np.concatenate([r["p"] for c in CELLS_ON for r in split(data[c])[0]])
    p_model = ridge_fit(Xtr, ytr)
    # m_hat training data
    Xm_, ym_ = [], []
    for c in CELLS_ON:
        for r in split(data[c])[0]:
            Xm_.append(feats_of(r, taps)); ym_.append(np.zeros(len(r["p"])))
    for c in CELLS_DIV:
        for r in split(data[c])[0]:
            dm = diverged_mask(r)
            Xm_.append(feats_of(r, taps)); ym_.append(dm.astype(np.float64))
    Xm_ = np.concatenate(Xm_); ym_ = np.concatenate(ym_)
    if kind == "lin":
        m_model = ridge_fit(Xm_, ym_)
        def m_pred(X): return ridge_pred(m_model, X)
    else:
        import torch, torch.nn as nn
        torch.set_num_threads(4)
        mu, sd = Xm_.mean(0), Xm_.std(0) + 1e-6
        Xn = ((Xm_ - mu) / sd).astype(np.float32)
        net = nn.Sequential(nn.Linear(Xn.shape[1], 128), nn.GELU(), nn.Linear(128, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        Xt = torch.from_numpy(Xn); yt = torch.from_numpy(ym_.astype(np.float32))
        g = torch.Generator().manual_seed(0); n = len(Xt)
        for ep in range(40):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, 8192):
                idx = perm[i:i+8192]
                opt.zero_grad()
                loss = torch.nn.functional.huber_loss(net(Xt[idx]).squeeze(-1), yt[idx], delta=0.2)
                loss.backward(); opt.step()
        def m_pred(X):
            with torch.no_grad():
                return net(torch.from_numpy(((X - mu) / sd).astype(np.float32))).squeeze(-1).numpy()
    res = {}
    # held-out evaluations
    base_te = split(base)[1]
    base_p_term = []
    base_m_term = []
    for r in base_te:
        X = feats_of(r, taps)
        base_p_term.append(float(ridge_pred(p_model, X)[-1]))
        base_m_term.append(float(m_pred(X)[-1]))
    for c in CELLS_DIV + ["pttextextend"]:
        _, te = split(data[c])
        if not te: continue
        p_terms, m_terms, advances, maxps = [], [], [], []
        frame_pos, frame_neg = [], []
        for r in te:
            X = feats_of(r, taps)
            pp = ridge_pred(p_model, X); mm = m_pred(X)
            p_terms.append(float(pp[-1])); m_terms.append(float(mm[-1]))
            maxps.append(float(np.max(pp)))
            if r["kind"] == "suffix":
                k = max(1, len(pp) // 10)
                advances.append(float(np.mean(pp[-k:]) - 0.70))
            dm = diverged_mask(r)
            if dm.any(): frame_pos.extend(mm[dm].tolist())
            frame_neg.extend(mm[~dm].tolist())
        entry = {"terminal_m_auc_vs_base": auc(m_terms, base_m_term),
                 "terminal_p_median": float(np.median(p_terms)),
                 "max_p_median": float(np.median(maxps)),
                 "frame_m_auc": auc(frame_pos, frame_neg)}
        if advances: entry["postdiv_advance_mean"] = float(np.mean(advances))
        res[c] = entry
    results["arms"][arm] = res
    print(arm, json.dumps(res)[:600])
json.dump(results, open(OUT, "w"), indent=1)
print("wrote", OUT)

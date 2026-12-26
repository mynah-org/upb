"""M3 soft-DP v2: terminal-completeness functionals on RT posteriors.

Same heads/items as m3_softdp.py. For each item computes, for the true
target and the TRUNC25 target:
  (a) mean-per-frame best-path score (v1 functional; expected ~chance),
  (b) mean-per-target-token score along the Viterbi path (sum of
      emissions at frames assigned to each token, averaged over tokens;
      truncation removes the tail tokens' terms),
  (c) terminal LR: (b) for full target minus (b) for truncated target
      is NOT the discriminator; instead we use the tail-residual:
      emissions of the LAST 25% frames under the full-target path vs
      under the truncated-target path (both paths computed; the tail
      frames' best explanation differs only if remaining content
      explains them better than surface class of the earlier token).
Metric: paired AUC full-vs-TRUNC25 per functional (higher full = detect).

usage: m3_softdp2.py SIDECAR_NPZ OUT.json [seed]
"""
import json
import sys

import numpy as np

SIDECAR, OUT = sys.argv[1], sys.argv[2]

VOWELS = {"a", "e", "i", "o", "u", "ɐ", "ə", "ɨ", "ɯ", "ʊ", "ɪ", "ʌ", "æ", "ɒ", "ɛ", "ɔ", "ɑ"}
STOPS = {"p", "t", "k", "b", "d", "ɡ", "pʰ", "tʰ", "kʰ"}
FRICS = {"f", "v", "s", "z", "ʃ", "ʒ", "x", "χ", "h", "ɾ̃"}
AFFR = {"tʃ", "dʒ", "ts", "dz"}
LIQ = {"l", "ɾ", "r", "ʁ", "j", "w", "ʎ", "ɲ"}
NAS = {"m", "n", "ŋ", "ɲ"}
CLASSES = ["VOW", "VOWNAS", "NAS", "STOP", "FRIC", "LIQ", "OTHER"]
CIDX = {c: i for i, c in enumerate(CLASSES)}


def broad(tok):
    if "̃" in tok and tok.replace("̃", "") in VOWELS:
        return "VOWNAS"
    if tok.replace("̃", "") in VOWELS:
        return "VOW"
    if tok in NAS:
        return "NAS"
    if tok in STOPS:
        return "STOP"
    if tok in AFFR:
        return "FRIC"
    if tok in FRICS:
        return "FRIC"
    if tok in LIQ:
        return "LIQ"
    return "OTHER"


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0)
    Xc = X - Xm
    ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]),
                        Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def viterbi_path(logp, target_idx):
    """Return (state_per_frame, total) best path; stay/advance DP."""
    T = logp.shape[0]
    K = len(target_idx)
    if K == 0 or T < K:
        return None, None
    emit = logp[np.arange(T)[:, None], target_idx[None, :]]
    NEG = -1e18
    dp = np.full((T, K), NEG)
    ptr = np.zeros((T, K), dtype=np.int32)
    dp[0, 0] = emit[0, 0]
    for t in range(1, T):
        prev = dp[t - 1]
        adv = np.concatenate([[NEG], prev[:-1]])
        take_adv = adv > prev
        dp[t] = np.where(take_adv, adv, prev) + emit[t]
        ptr[t] = np.where(take_adv, 1, 0)
    if dp[T - 1, K - 1] <= NEG / 2:
        return None, None
    states = np.zeros(T, dtype=np.int32)
    k = K - 1
    for t in range(T - 1, -1, -1):
        states[t] = k
        if t > 0 and ptr[t, k] == 1:
            k -= 1
    return states, float(dp[T - 1, K - 1])


def functionals(logp, seq_idx):
    """Return dict of functionals for one target sequence."""
    states, total = viterbi_path(logp, seq_idx)
    if states is None:
        return None
    T = len(states)
    emit_chosen = logp[np.arange(T), seq_idx[states]]
    K = len(seq_idx)
    # per-token sums
    tok_sum = np.zeros(K)
    tok_cnt = np.zeros(K, dtype=int)
    np.add.at(tok_sum, states, emit_chosen)
    np.add.at(tok_cnt, states, 1)
    per_token = float((tok_sum / np.maximum(tok_cnt, 1)).mean())
    # tail residual: last 25% of frames, mean emission under this path
    t0 = int(T * 0.75)
    tail = float(emit_chosen[t0:].mean()) if T > t0 else 0.0
    return {"per_frame": float(total / T), "per_token": per_token,
            "tail25": tail}


def auc_pair(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not len(a) or not len(b):
        return None
    s = np.concatenate([a, b])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    rp = ranks[:len(a)].sum()
    return float((rp - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def main():
    d = np.load(SIDECAR, allow_pickle=True)
    X = d["X"].astype(np.float64)
    y = d["y"]
    spk = d["spk"]
    meta = d["item_meta"]
    speakers = sorted(set(spk.tolist()))
    tr_spk = set(speakers[::2])
    is_tr = np.array([s in tr_spk for s in spk])
    raw = []
    for c in CLASSES[:-1]:
        m = ridge_fit(X[is_tr], (y[is_tr] == c).astype(np.float64))
        s_tr = ridge_pred(m, X[is_tr])
        sd = s_tr.std() if s_tr.std() > 0 else 1.0
        raw.append((ridge_pred(m, X) - s_tr.mean()) / sd)
    S = np.stack(raw, axis=1)
    S = np.concatenate([S, np.zeros((len(X), 1))], axis=1)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    logp_all = np.log(P + 1e-12)

    items = []
    for (s0, e0, fn, toks) in meta:
        if str(spk[s0]) in tr_spk:
            continue
        seq = [broad(t) for t in toks]
        if len(seq) >= 4 and (e0 - s0) >= len(seq):
            items.append((int(s0), int(e0), seq))

    F = ["per_frame", "per_token", "tail25"]
    full = {f: [] for f in F}
    trunc = {f: [] for f in F}
    for (s0, e0, seq) in items:
        lp = logp_all[s0:e0]
        ktr = max(1, int(round(len(seq) * 0.75)))
        ff = functionals(lp, np.array([CIDX[c] for c in seq]))
        ft = functionals(lp, np.array([CIDX[c] for c in seq[:ktr]]))
        if ff is None or ft is None:
            continue
        for f in F:
            full[f].append(ff[f])
            trunc[f].append(ft[f])
    res = {"n_items": len(full["per_frame"]), "functionals": {}}
    for f in F:
        res["functionals"][f] = {
            "auc_full_vs_trunc25": auc_pair(full[f], trunc[f]),
            "median_gap_full_minus_trunc": float(
                np.median(np.array(full[f]) - np.array(trunc[f])))}
    print(json.dumps(res["functionals"], indent=1))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()

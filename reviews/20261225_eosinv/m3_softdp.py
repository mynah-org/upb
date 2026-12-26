"""M3 soft-DP prototype on REAL_RT posteriors (screen, not a controller).

Per-frame broad-class scores from ridge heads (trained speaker-disjoint,
same split rule as m3_phone_emission) are converted to log-posteriors
over {VOW, VOWNAS, NAS, STOP, FRIC, LIQ, OTHER}. A Viterbi DP aligns the
target broad-class sequence (from toks_orig) to the frame sequence with
stay/advance transitions. Manipulations of the target sequence
(TRUNC25, SUFFIX_SWAP, WRONG_TARGET, REVERSED) must score lower than the
true target; paired AUC per manipulation over test items.

usage: m3_softdp.py SIDECAR_NPZ OUT.json [seed]
"""
import json
import sys

import numpy as np

SIDECAR, OUT = sys.argv[1], sys.argv[2]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 7
rng = np.random.default_rng(SEED)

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


def viterbi_score(logp, target_idx):
    """Best-path mean log prob aligning target_idx (len K) to T frames."""
    T = logp.shape[0]
    K = len(target_idx)
    if K == 0 or T < K:
        return None
    emit = logp[np.arange(T)[:, None], target_idx[None, :]]  # T x K
    NEG = -1e18
    dp = np.full((T, K), NEG)
    dp[0, 0] = emit[0, 0]
    for t in range(1, T):
        prev = dp[t - 1]
        # stay: same k; advance: k-1 -> k (only from previous frame)
        cand = np.maximum(prev, np.concatenate([[NEG], prev[:-1]]))
        dp[t] = cand + emit[t]
    best = dp[T - 1, K - 1]
    if best <= NEG / 2:
        return None
    return float(best / T)


def auc_pair(a, b):
    a = np.asarray([x for x in a if x is not None], dtype=np.float64)
    b = np.asarray([x for x in b if x is not None], dtype=np.float64)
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
    # per-class ridge scores -> divide by class std on train -> softmax
    raw = []
    for c in CLASSES[:-1]:
        m = ridge_fit(X[is_tr], (y[is_tr] == c).astype(np.float64))
        s_tr = ridge_pred(m, X[is_tr])
        sd = s_tr.std() if s_tr.std() > 0 else 1.0
        mu = s_tr.mean()
        raw.append((ridge_pred(m, X) - mu) / sd)
    S = np.stack(raw, axis=1)  # N x 6
    other = np.zeros((len(X), 1))
    S = np.concatenate([S, other], axis=1)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    logp_all = np.log(P + 1e-12)

    # test items only (speaker test split), target seqs from toks_orig
    items = []
    for (s0, e0, fn, toks) in meta:
        if str(spk[s0]) in tr_spk:
            continue
        seq = [broad(t) for t in toks]
        # compress consecutive duplicates (DP advances per token; repeats
        # of same broad class from distinct phones kept: they are distinct
        # positions, fine for stay/advance)
        if len(seq) >= 4 and (e0 - s0) >= len(seq):
            items.append((int(s0), int(e0), seq))
    print("test items", len(items), flush=True)

    def manip(seq, kind, donor):
        if kind == "TRUNC25":
            k = max(1, int(round(len(seq) * 0.75)))
            return seq[:k]
        if kind == "SUFFIX_SWAP":
            k = len(seq) // 2
            suf = donor[len(donor) // 2:]
            return seq[:k] + suf[:len(seq) - k]
        if kind == "WRONG_TARGET":
            return list(donor)
        if kind == "REVERSED":
            return seq[::-1]
        return list(seq)

    kinds = ["TRUNC25", "SUFFIX_SWAP", "WRONG_TARGET", "REVERSED"]
    scores = {k: [] for k in kinds}
    true_scores = []
    seqs = [it[2] for it in items]
    for ii, (s0, e0, seq) in enumerate(items):
        lp = logp_all[s0:e0]
        tidx = np.array([CIDX[c] for c in seq])
        ts = viterbi_score(lp, tidx)
        if ts is None:
            continue
        true_scores.append(ts)
        # length-matched donor for WRONG_TARGET
        cand = [sq for sq in seqs if abs(len(sq) - len(seq)) <= 2 and sq is not seq]
        donor = cand[rng.integers(len(cand))] if cand else seqs[0]
        for kind in kinds:
            mseq = manip(seq, kind, donor)
            ms = viterbi_score(lp, np.array([CIDX[c] for c in mseq]))
            scores[kind].append(ms)
    res = {"n_items": len(true_scores),
           "auc_true_vs_manipulated": {},
           "median_true_score": float(np.median(true_scores)) if true_scores else None}
    for kind in kinds:
        ok = [(t, m) for t, m in zip(true_scores, scores[kind]) if m is not None]
        res["auc_true_vs_manipulated"][kind] = auc_pair(
            [t for t, _ in ok], [m for _, m in ok])
        res["auc_true_vs_manipulated"][kind + "_paired_n"] = len(ok)
        res["auc_true_vs_manipulated"][kind + "_median_gap"] = (
            float(np.median([t - m for t, m in ok])) if ok else None)
    print(json.dumps(res["auc_true_vs_manipulated"], indent=1))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()

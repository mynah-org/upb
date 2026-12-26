"""M3 completeness-head screen: discriminative full-vs-truncated target
classification on GENERATED latents (FREECAP/pt), GEN-trained emission
heads, speaker-disjoint. Tests whether learned path features beat the
alignment-likelihood functionals (TRUNC25 AUC .52-.62, S72-08).

Features per (frames, target) pair from the Viterbi path: per-token
emission mean/q10/std/min, tail-token and tail-frame emission means,
argmax-agreement fraction. No length/K features (manipulation-trivial).
Manipulation: TRUNC25 (drop last 25% of target tokens). Paired AUC of
classifier score(full) vs score(truncated) on held-out speakers.

usage: m3_complete_head.py FREECAP_PT_DIR ORACLE_JSON OUT.json
"""
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

FREE_DIR, ORACLE_P, OUT = sys.argv[1:4]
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


def auc_q(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not len(a) or not len(b):
        return None
    s = np.concatenate([a, b])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    rs = ranks[order].copy()
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            rs[i:j + 1] = rs[i:j + 1].mean()
        i = j + 1
    ranks[order] = rs
    rp = ranks[:len(a)].sum()
    return float((rp - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def windows(z):
    T = len(z)
    F = np.zeros((T, 96), dtype=np.float32)
    if T >= 3:
        F[1:-1] = np.concatenate([z[:-2], z[1:-1], z[2:]], axis=1)
        F[0] = np.concatenate([z[0], z[0], z[1]], axis=0)
        F[-1] = np.concatenate([z[-2], z[-1], z[-1]], axis=0)
    return F


def viterbi_path(logp, target_idx):
    T = logp.shape[0]
    K = len(target_idx)
    if K == 0 or T < K:
        return None
    emit = logp[np.arange(T)[:, None], target_idx[None, :]]
    NEG = -1e18
    dp = np.full((T, K), NEG)
    ptr = np.zeros((T, K), dtype=np.int32)
    dp[0, 0] = emit[0, 0]
    for t in range(1, T):
        prev = dp[t - 1]
        adv = np.concatenate([[NEG], prev[:-1]])
        take = adv > prev
        dp[t] = np.where(take, adv, prev) + emit[t]
        ptr[t] = np.where(take, 1, 0)
    if dp[T - 1, K - 1] <= NEG / 2:
        return None
    states = np.zeros(T, dtype=np.int32)
    k = K - 1
    for t in range(T - 1, -1, -1):
        states[t] = k
        if t > 0 and ptr[t, k] == 1:
            k -= 1
    return states


def path_features(logp, seq_idx):
    states = viterbi_path(logp, seq_idx)
    if states is None:
        return None
    T = len(states)
    K = len(seq_idx)
    emit_chosen = logp[np.arange(T), seq_idx[states]]
    tok_sum = np.zeros(K)
    tok_cnt = np.zeros(K, dtype=int)
    np.add.at(tok_sum, states, emit_chosen)
    np.add.at(tok_cnt, states, 1)
    per_tok = tok_sum / np.maximum(tok_cnt, 1)
    argmax = np.argmax(logp, axis=1)
    agree = float(np.mean(argmax == seq_idx[states]))
    t0 = int(T * 0.75)
    k0 = int(K * 0.75)
    return np.array([
        per_tok.mean(), np.quantile(per_tok, 0.1), per_tok.std(),
        per_tok.min(), per_tok[k0:].mean() if K > k0 else per_tok.mean(),
        emit_chosen[t0:].mean() if T > t0 else emit_chosen.mean(),
        emit_chosen.mean(), agree,
        float(np.mean(per_tok < -2.0)), float(np.mean(per_tok < -1.0)),
    ], dtype=np.float64)


def main():
    home = Path.home()
    sys.path.insert(0, str(home / "stit-integration/src"))
    from stit.ctc_tail import expected_phones
    oracle = json.load(open(ORACLE_P))
    orow = {r["filename"]: r for r in oracle["rows"]}
    man = {}
    for l in open(os.path.join(FREE_DIR, "ev", "eval_manifest.jsonl")):
        if l.strip():
            r = json.loads(l)
            man[r["filename"]] = r
    traces = [json.loads(l) for l in open(os.path.join(FREE_DIR, "ev", "eos_traces.jsonl")) if l.strip()]
    npzs = sorted(glob.glob(os.path.join(FREE_DIR, "tf", "probe", "item_*.npz")))
    vocab_p = next(Path(p) for p in glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*/vocab.json")))
    vocab = json.loads(vocab_p.read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    from kab_probe import NEUTRAL

    items = []  # (speaker, X_frames, y_labels, toks_orig_filtered)
    for i, p in enumerate(npzs):
        if i >= len(traces):
            break
        fn = traces[i].get("filename")
        o = orow.get(fn)
        if o is None or not o.get("nat_align"):
            continue
        ends = o["nat_align"]["end_frame_by_phone"]
        row = man.get(fn)
        if row is None:
            continue
        toks = [t for w in (row.get("ipa") or "").split() for t in expected_phones(w)]
        toks_a = [t.replace("̃", "") for t in toks]
        keep = [j for j, t in enumerate(toks_a) if t in voc or t.replace("ː", "") in NEUTRAL]
        toks_orig = [toks[j] for j in keep]
        dz = np.load(p)
        if "Z" not in dz.files:
            continue
        Z = dz["Z"].astype(np.float32)
        z0 = Z[:, 0, :] if Z.ndim == 3 else Z
        T = len(z0)
        lab = np.full(T, "OTHER", dtype=object)
        prev_end = -1
        for idx_s, fend in ends.items():
            idx = int(idx_s)
            if idx >= len(toks_orig):
                continue
            cf0 = int((prev_end + 1) / 4)
            cf1 = int(int(fend) / 4)
            if cf1 - cf0 >= 3:
                cf0 += 1
                cf1 -= 1
            if cf1 >= cf0:
                lab[max(0, cf0):min(T, cf1 + 1)] = broad(toks_orig[idx])
            prev_end = int(fend)
        spk = str(row.get("speaker") or row.get("voice") or fn)
        items.append((spk, windows(z0), lab, toks_orig))
    speakers = sorted({s for s, _, _, _ in items})
    tr_spk = set(speakers[::2])
    print("items", len(items), "speakers", len(speakers), flush=True)

    # GEN emission heads on train speakers only
    Xtr = np.concatenate([x for s, x, _, _ in items if s in tr_spk]).astype(np.float64)
    ytr = np.concatenate([y for s, _, y, _ in items if s in tr_spk])
    models = {}
    for c in CLASSES[:-1]:
        models[c] = ridge_fit(Xtr, (ytr == c).astype(np.float64))

    def logp_of(X):
        raw = []
        for c in CLASSES[:-1]:
            m = models[c]
            s_tr = ridge_pred(m, Xtr)
            sd = s_tr.std() if s_tr.std() > 0 else 1.0
            raw.append((ridge_pred(m, X.astype(np.float64)) - s_tr.mean()) / sd)
        S = np.stack(raw, axis=1)
        S = np.concatenate([S, np.zeros((len(X), 1))], axis=1)
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        return np.log(P + 1e-12)

    # features: train rows (full=1, trunc=0) from train speakers
    def feats_for(item_list):
        rows, ys = [], []
        for (spk, X, lab, toks_orig) in item_list:
            seq = [broad(t) for t in toks_orig]
            if len(seq) < 4:
                continue
            lp = logp_of(X)
            f_full = path_features(lp, np.array([CIDX[c] for c in seq]))
            ktr = max(1, int(round(len(seq) * 0.75)))
            f_tr = path_features(lp, np.array([CIDX[c] for c in seq[:ktr]]))
            if f_full is None or f_tr is None:
                continue
            rows.append(f_full); ys.append(1.0)
            rows.append(f_tr); ys.append(0.0)
        return np.array(rows), np.array(ys)

    Xf_tr, yf_tr = feats_for([it for it in items if it[0] in tr_spk])
    clf = ridge_fit(Xf_tr, yf_tr, lam=1.0)
    # paired test: score(full)-score(trunc) AUC via scores distribution
    te_items = [it for it in items if it[0] not in tr_spk]
    s_full, s_trunc = [], []
    for (spk, X, lab, toks_orig) in te_items:
        seq = [broad(t) for t in toks_orig]
        if len(seq) < 4:
            continue
        lp = logp_of(X)
        f_full = path_features(lp, np.array([CIDX[c] for c in seq]))
        ktr = max(1, int(round(len(seq) * 0.75)))
        f_tr = path_features(lp, np.array([CIDX[c] for c in seq[:ktr]]))
        if f_full is None or f_tr is None:
            continue
        s_full.append(float(ridge_pred(clf, f_full[None])[0]))
        s_trunc.append(float(ridge_pred(clf, f_tr[None])[0]))
    res = {"n_test_items": len(s_full),
           "auc_paired_full_vs_trunc25": auc_q(s_full, s_trunc),
           "frac_full_gt_trunc": float(np.mean(np.array(s_full) > np.array(s_trunc))) if s_full else None,
           "median_score_gap": float(np.median(np.array(s_full) - np.array(s_trunc))) if s_full else None,
           "note": "GEN-domain discriminative screen; synthetic manipulations; not a serving verifier"}
    print(json.dumps(res, indent=1))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()

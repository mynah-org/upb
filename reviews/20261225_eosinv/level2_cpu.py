"""Level-II feasibility L0/L1 CPU arms (preregistered design, frozen subset).

Features: REAL_RT normalized Mimi latents (pt196 anchor items), windows
[z(t-1),z(t),z(t+1)] (96-d). Targets from words[] v3 (valid pt rows):
- y_emit: frame inside a word interval (eroded 1 frame).
- y_rem0: 0 words remaining (t >= last word end) vs >=2 words remaining
  (words after t >= 2), evaluated ELAPSED-MATCHED: frames paired at equal
  elapsed frame t across utterances (clock baseline = 0.5 by construction;
  also report global AUC + f(t) baseline AUC).
Arms: L0 linear ridge; L1 MLP (sklearn-free small torch MLP, CPU).
Splits: speaker-disjoint (even speakers train; pt196 speaker field).
Gates (LEVEL2_FEASIBILITY_PREREG): elapsed-matched AUC >= .80 (lo>=.75),
emit AUC >= .80. Claim ceiling: learnability only, no EOS efficacy.

usage: level2_cpu.py RT196_DIR MANIFEST WORDS_V3 FREECAP_Z_DIR OUT.json
(FREECAP_Z_DIR optional segment for free-running transfer if given as 5th arg dir with tf/probe; pass "" to skip.)
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

RT_DIR, MAN_P, WORDS_P, OUT = sys.argv[1:5]
FREE_DIR = sys.argv[5] if len(sys.argv) > 5 else ""
FPS = 12.5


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


def boot_lo(pos, neg, seed=0, n=200):
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        ip = rng.choice(len(pos), len(pos), replace=True)
        in_ = rng.choice(len(neg), len(neg), replace=True)
        bs.append(auc_q(pos[ip], neg[in_]))
    return float(np.quantile(bs, 0.025))


def main():
    man = {}
    for l in open(MAN_P):
        if l.strip():
            r = json.loads(l)
            man[r["filename"]] = r
    words_by_fn = {}
    for l in open(WORDS_P):
        if l.strip():
            r = json.loads(l)
            if r.get("language") == "pt" and r.get("valid") and r.get("words"):
                words_by_fn[r["filename"]] = r["words"]
    traces = [json.loads(l) for l in open(os.path.join(os.path.dirname(RT_DIR.rstrip("/")), "pt196_traces.jsonl")) if l.strip()] \
        if os.path.exists(os.path.join(os.path.dirname(RT_DIR.rstrip("/")), "pt196_traces.jsonl")) else None
    if traces is None:
        # fall back: manifest order
        traces = [{"filename": fn} for fn in sorted(man.keys())]
    npzs = sorted(glob.glob(os.path.join(RT_DIR, "item_*.npz")))
    print(f"rt {len(npzs)} traces {len(traces)} words {len(words_by_fn)}")

    def build(rows_iter):
        X, Y = [], []
        meta = []
        for feats_z, words, spk, fn in rows_iter:
            z = feats_z
            T = len(z)
            if T < 3:
                continue
            F = np.zeros((T, 96), dtype=np.float32)
            F[1:-1] = np.concatenate([z[:-2], z[1:-1], z[2:]], axis=1)
            F[0] = np.concatenate([z[0], z[0], z[1]], axis=0)
            F[-1] = np.concatenate([z[-2], z[-1], z[-1]], axis=0)
            ends = np.array([w["end"] * FPS for w in words])
            starts = np.array([w["start"] * FPS for w in words])
            for t in range(T):
                emit = int(np.any((starts + 1 <= t) & (t < ends - 1)))
                rem = int((starts > t).sum())
                y_rem0 = 1 if rem == 0 else (2 if rem >= 2 else -1)
                X.append(F[t])
                Y.append((emit, y_rem0, t))
                meta.append((spk, fn))
        return np.array(X, dtype=np.float64), Y, meta

    def rt_rows():
        for i, p in enumerate(npzs):
            if i >= len(traces):
                break
            fn = traces[i].get("filename")
            if fn not in words_by_fn or fn not in man:
                continue
            z = np.load(p)["Z_rt"].astype(np.float32)
            yield z, words_by_fn[fn], str(man[fn].get("speaker")), fn

    X, Y, meta = build(rt_rows())
    spk = np.array([m[0] for m in meta])
    speakers = sorted(set(spk.tolist()))
    tr_spk = set(speakers[::2])
    is_tr = np.array([s in tr_spk for s in spk])
    y_emit = np.array([y[0] for y in Y])
    y_rem = np.array([y[1] for y in Y])
    t_el = np.array([y[2] for y in Y])
    print(f"frames {len(X)} train {is_tr.sum()} speakers {len(speakers)} "
          f"emit+ {int(y_emit.sum())} rem0 {int((y_rem==1).sum())} rem2p {int((y_rem==2).sum())}")

    def elapsed_matched_auc(scores, mask_te):
        # within-t AUCs averaged (pairs only at equal elapsed t; clock = 0.5)
        te_idx = np.where(mask_te)[0]
        by_t = {}
        for i in te_idx:
            by_t.setdefault(int(t_el[i]), []).append(i)
        aucs, wts, npos, nneg = [], [], 0, 0
        for t, idxs in by_t.items():
            pos = [scores[i] for i in idxs if y_rem[i] == 1]
            neg = [scores[i] for i in idxs if y_rem[i] == 2]
            if pos and neg:
                aucs.append(auc_q(np.array(pos), np.array(neg)))
                wts.append(len(pos) * len(neg))
                npos += len(pos); nneg += len(neg)
        if not aucs:
            return None, 0, 0
        return float(np.average(aucs, weights=wts)), npos, nneg

    results = {"n_frames": int(len(X)), "n_speakers": len(speakers)}
    for arm in ("L0lin", "L1mlp"):
        # targets: emit + rem0-vs-rest (train on emit; rem scored via emit head? separate heads)
        heads = {}
        for tname, y in (("emit", y_emit.astype(np.float64)),
                         ("rem0", (y_rem == 1).astype(np.float64))):
            Xtr, ytr = X[is_tr], y[is_tr]
            if tname == "rem0":
                keep = (ytr >= 0) | (y[is_tr] == 1)
                # train rem0 on frames with y_rem in {1,2,-1->0}: use binary rem0 vs others in train
                pass
            if arm == "L0lin":
                m = ridge_fit(Xtr, ytr)
                heads[tname] = lambda Xq, m=m: ridge_pred(m, Xq)
            else:
                import torch
                import torch.nn as nn
                torch.set_num_threads(4)
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
                Xn = ((Xtr - mu) / sd).astype(np.float32)
                net = nn.Sequential(nn.Linear(96, 128), nn.GELU(), nn.Linear(128, 1))
                opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
                Xt = torch.from_numpy(Xn)
                yt = torch.from_numpy(ytr.astype(np.float32))
                g = torch.Generator().manual_seed(0)
                n = len(Xt)
                for ep in range(30):
                    perm = torch.randperm(n, generator=g)
                    for s0 in range(0, n, 8192):
                        idx = perm[s0:s0 + 8192]
                        opt.zero_grad()
                        loss = torch.nn.functional.huber_loss(net(Xt[idx]).squeeze(-1), yt[idx], delta=0.2)
                        loss.backward(); opt.step()

                def mk(net=net, mu=mu, sd=sd):
                    def f(Xq):
                        with torch.no_grad():
                            return net(torch.from_numpy(((Xq - mu) / sd).astype(np.float32))).squeeze(-1).numpy()
                    return f
                heads[tname] = mk()
        te = ~is_tr
        s_emit = heads["emit"](X)
        s_rem = heads["rem0"](X)
        em = auc_q(s_emit[te & (y_emit == 1)], s_emit[te & (y_emit == 0)])
        # rem0 global AUC (rem0 vs rem>=2 only, test frames)
        m_te = te & (y_rem != -1)
        rem_global = auc_q(s_rem[m_te & (y_rem == 1)], s_rem[m_te & (y_rem == 2)])
        em_auc, npos, nneg = elapsed_matched_auc(s_rem, te)
        # clock baseline on elapsed-matched is 0.5 by construction; global clock AUC:
        clock_global = auc_q(t_el[m_te & (y_rem == 1)], t_el[m_te & (y_rem == 2)])
        # bootstrap lo for elapsed-matched (resample utterances approx via frames)
        pos_s = s_rem[te & (y_rem == 1)]
        neg_s = s_rem[te & (y_rem == 2)]
        lo = boot_lo(pos_s, neg_s) if len(pos_s) > 5 and len(neg_s) > 5 else None
        results[arm] = {
            "emit_auc_te": em,
            "rem_global_auc_te": rem_global,
            "rem_elapsed_matched_auc": em_auc,
            "rem_elapsed_n": [npos, nneg],
            "rem_global_lo95": lo,
            "clock_global_auc": clock_global,
        }
        print(arm, json.dumps(results[arm])[:300], flush=True)
    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()

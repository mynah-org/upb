"""M0 null analyses for the D4 384-head scan (worker CPU, LAN window).

Modes:
  cache  : stream TFATTN cell npz files once; write per-item per-head
           term10 at bins [0.6, 0.8, 0.9, 0.99] for BASE/TRUNC cells to a
           compact npz cache (bounded RAM: one item in memory at a time).
  analyze: from cache, compute scan384-style scores (collapse + diverge)
           on split halves (Spearman reliability, top-K overlap), a
           label-permutation null for diverge, and layer-band shares.

usage: d4_null.py cache <base_cell> <trunc_cell> <cache_out.npz>
       d4_null.py analyze <cache.npz> <out.json> [--perms 200] [--seed 0]
"""
import json
import os
import sys

import numpy as np

BINS = [0.6, 0.8, 0.9, 0.99]
LAYERS, HEADS = 24, 16


def _cell_items(cell):
    tfdir = os.path.join(cell, "tf")
    rows = [json.loads(l) for l in open(os.path.join(tfdir, "tf_traces.jsonl"))]
    out = []
    for idx, r in enumerate(rows):
        f = os.path.join(tfdir, "attn", f"item_{idx:05d}.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        cs = d["call_shapes"]
        gen = np.nonzero((cs[:, 0] == 2) & (cs[:, 1] == 16))[0]
        nsteps = len(gen) // LAYERS
        stop = int(r.get("stop_frame") or nsteps)
        if nsteps == 0 or stop <= 0:
            continue
        kv0 = int(cs[gen[0], 2])
        feat = np.zeros((len(BINS), LAYERS, HEADS), dtype=np.float32)
        for bi, b in enumerate(BINS):
            s = min(nsteps - 1, int(b * stop))
            grp = gen[s * LAYERS:(s + 1) * LAYERS]
            for li in range(LAYERS):
                W = d[f"w{int(grp[li]):05d}"]
                feat[bi, li] = W.mean(axis=0)[:, max(0, kv0 - 10):kv0].sum(axis=1)
        out.append(feat)
    return np.stack(out) if out else np.zeros((0, len(BINS), LAYERS, HEADS), np.float32)


def do_cache(base_cell, trunc_cell, out_path):
    B = _cell_items(base_cell)
    T = _cell_items(trunc_cell)
    n = min(len(B), len(T))
    np.savez_compressed(out_path, base=B[:n], trunc=T[:n],
                        bins=np.array(BINS))
    print(f"cached n={n} -> {out_path}")


def _scores(B, T):
    collapse = B[:, 2].mean(axis=0) - B[:, 3].mean(axis=0)          # 0.9 - 0.99
    diverge = np.abs(T[:, 0].mean(axis=0) - B[:, 0].mean(axis=0)) + \
        np.abs(T[:, 1].mean(axis=0) - B[:, 1].mean(axis=0))
    diverge = diverge / 2.0
    return np.abs(collapse) + diverge, collapse, diverge


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def do_analyze(cache_path, out_path, perms=200, seed=0):
    d = np.load(cache_path)
    B, T = d["base"], d["trunc"]
    n = len(B)
    rng = np.random.default_rng(seed)
    score, collapse, diverge = _scores(B, T)
    half = n // 2
    sA, _, _ = _scores(B[:half], T[:half])
    sB, _, _ = _scores(B[half:], T[half:])
    flat = lambda x: x.ravel()
    spear = _spearman(flat(sA), flat(sB))
    def topk(s, k):
        return set(np.argsort(s.ravel())[::-1][:k].tolist())
    overlaps = {f"K{k}": len(topk(sA, k) & topk(sB, k)) / k for k in (16, 32, 64)}
    union64 = np.array(sorted(topk(sA, 64) | topk(sB, 64)))
    spear_top = _spearman(flat(sA)[union64], flat(sB)[union64])
    # Per-component nulls (selection-free): sign-flip for collapse (within-BASE
    # bin0.9-bin0.99 per item), per-item cell-swap for diverge (BASE<->TRUNC).
    coll_items = B[:, 2] - B[:, 3]                      # [n, L, H]
    obs_coll = np.abs(coll_items.mean(axis=0))
    flips = rng.choice([-1.0, 1.0], size=(200, n, 1, 1))
    null_coll = np.abs((coll_items[None] * flips).mean(axis=1))   # [200,L,H]
    coll_p = (null_coll >= obs_coll[None]).mean(axis=0)           # [L,H]
    div_obs = diverge
    null_div_top16 = []
    for _ in range(perms):
        sw = rng.random(n) < 0.5
        Bp = np.where(sw[:, None, None, None], T, B)
        Tp = np.where(sw[:, None, None, None], B, T)
        _, _, dv = _scores(Bp, Tp)
        null_div_top16.append(float(np.sort(np.abs(dv).ravel())[::-1][:16].mean()))
    null_div_top16 = np.array(null_div_top16)
    obs_div_top16 = float(np.sort(np.abs(div_obs).ravel())[::-1][:16].mean())
    div_p = float((null_div_top16 >= obs_div_top16).mean()) if len(null_div_top16) else None
    # permutation null: shuffle TRUNC/BASE assignment per item index pair
    null_max = []
    obs_top = float(np.sort(score.ravel())[::-1][:16].mean())
    for _ in range(perms):
        perm = rng.permutation(n)
        Tp, Bp = T[perm], B[perm]
        # diverge under permuted pairing is not the right null for cell labels;
        # instead permute items between cells: pool both, random split
        poolB = np.concatenate([B, T], axis=0)
        idx = rng.permutation(2 * n)
        Bn, Tn = poolB[idx[:n]], poolB[idx[n:]]
        sn, _, _ = _scores(Bn, Tn)
        null_max.append(float(np.sort(sn.ravel())[::-1][:16].mean()))
    null_max = np.array(null_max)
    p_top16 = float((null_max >= obs_top).mean())
    bands = {}
    tot = float(score.sum())
    for name, (lo, hi) in {"L0-5": (0, 6), "L6-11": (6, 12),
                           "L12-17": (12, 18), "L18-23": (18, 24)}.items():
        bands[name] = float(score[lo:hi].sum() / tot) if tot > 0 else 0.0
    res = {"n_items": int(n), "split_half_spearman_all384": spear,
           "split_half_spearman_top64union": spear_top,
           "collapse_signflip_p_top16median": float(np.median(
               np.sort(coll_p.ravel())[:16])),
           "diverge_swap_perm_p_top16": div_p,
           "chance_overlap_K16": 16 / 384.0,
           "topk_overlap": overlaps,
           "obs_top16_mean_score": obs_top,
           "null_top16_mean": float(null_max.mean()),
           "null_top16_p95": float(np.quantile(null_max, 0.95)),
           "perm_p_top16": p_top16, "band_shares": bands,
           "cum_top16_share": float(np.sort(score.ravel())[::-1][:16].sum() / tot) if tot else 0.0}
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cache":
        do_cache(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "analyze":
        perms = int(sys.argv[sys.argv.index("--perms") + 1]) if "--perms" in sys.argv else 200
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
        do_analyze(sys.argv[2], sys.argv[3], perms, seed)
    else:
        raise SystemExit(f"unknown mode {mode}")

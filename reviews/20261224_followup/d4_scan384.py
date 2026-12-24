"""D4 Step-0 scan (Neon P0.3): all 384 heads on existing tf_attn dumps.

Per head, descriptive metrics (means over items):
- collapse: term10 mass at trajectory bin 0.9 minus bin 0.99 (BASE cell).
- track_r: pooled correlation between prefix center-of-mass (normalized by
  prefix length) at sampled steps and trajectory fraction x=step/stop (BASE).
- diverge: mean |TRUNC term10 - BASE term10| over trajectory bins {0.6, 0.8}.
Score = |collapse| + |diverge|. Reports ranked table and cumulative signal
share at K=16/32/64/128 (sparsity curve). No causal claim.

usage: python3 d4_scan384.py <base_cell> <slow_cell> <trunc_cell> <out.json>
cell dirs contain tf/tf_traces.jsonl + tf/attn/item_*.npz (tf_attn saver format).
"""
import json
import os
import sys

import numpy as np

BINS = [0.2, 0.4, 0.6, 0.8, 0.9, 0.99]
LAYERS, HEADS = 24, 16
base_cell, slow_cell, trunc_cell, out_path = sys.argv[1:5]


def cell_bins(cell, slow=False):
    """Returns term10[bin,layer,head] mean, bin counts, and (for BASE) pooled
    (com_norm, x) samples per head collected as sums for correlation."""
    tfdir = os.path.join(cell, "tf")
    rows = [json.loads(l) for l in open(os.path.join(tfdir, "tf_traces.jsonl"))]
    tsum = np.zeros((len(BINS), LAYERS, HEADS))
    tcnt = np.zeros((len(BINS), LAYERS, HEADS))
    # correlation accumulators per head: n, sx, sy, sxx, syy, sxy (com=x, traj=y-> use com as y)
    n = np.zeros((LAYERS, HEADS)); sx = np.zeros_like(n); sy = np.zeros_like(n)
    sxx = np.zeros_like(n); syy = np.zeros_like(n); sxy = np.zeros_like(n)
    for idx, r in enumerate(rows):
        f = os.path.join(tfdir, "attn", f"item_{idx:05d}.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        cs = d["call_shapes"]
        mask = (cs[:, 0] == 2) & (cs[:, 1] == 16)
        gen = np.nonzero(mask)[0]
        nsteps = len(gen) // LAYERS
        stop = int(r.get("stop_frame") or nsteps)
        gt = int(r.get("gt_len") or stop)
        if nsteps == 0 or stop <= 0 or gt <= 0:
            continue
        kv0 = int(cs[gen[0], 2])
        want = {}
        for bi, b in enumerate(BINS):
            s = min(nsteps - 1, int(b * stop))
            want.setdefault(s, []).append(bi)
        pos = np.arange(kv0)
        for s, bis in want.items():
            grp = gen[s * LAYERS:(s + 1) * LAYERS]
            xt = s / stop
            for li in range(LAYERS):
                W = d[f"w{int(grp[li]):05d}"]          # [2,16,kv]
                wm = W.mean(axis=0)                       # [16,kv]
                t10 = wm[:, max(0, kv0 - 10):kv0].sum(axis=1)   # [16]
                for bi in bis:
                    tsum[bi, li] += t10
                    tcnt[bi, li] += 1
                if not slow:
                    com = (wm[:, :kv0] * pos).sum(axis=1) / np.maximum(wm[:, :kv0].sum(axis=1), 1e-12) / max(kv0 - 1, 1)
                    n[li] += 1; sx[li] += xt; sy[li] += com
                    sxx[li] += xt * xt; syy[li] += com * com; sxy[li] += xt * com
    with np.errstate(invalid="ignore", divide="ignore"):
        tmean = np.where(tcnt > 0, tsum / np.maximum(tcnt, 1), np.nan)
        denom = np.sqrt(np.maximum(sxx - sx * sx / np.maximum(n, 1), 0) *
                        np.maximum(syy - sy * sy / np.maximum(n, 1), 0))
        track_r = np.where((n > 10) & (denom > 0),
                           (sxy - sx * sy / np.maximum(n, 1)) / np.maximum(denom, 1e-12), np.nan)
    return tmean, tcnt[:, 0, 0], track_r


tb, nb, track_r = cell_bins(base_cell)
ts, ns, _ = cell_bins(slow_cell, slow=True)
tt, nt, _ = cell_bins(trunc_cell)
bidx = {b: i for i, b in enumerate(BINS)}
collapse = tb[bidx[0.9]] - tb[bidx[0.99]]                       # [L,H]
diverge = np.nanmean(np.abs(tt[[bidx[0.6], bidx[0.8]]] - tb[[bidx[0.6], bidx[0.8]]]), axis=0)
score = np.abs(collapse) + np.abs(diverge)
flat = np.argsort(score, axis=None)[::-1]
total = float(np.nansum(score))
cum = np.cumsum(score.ravel()[flat]) / total if total > 0 else np.zeros(384)
heads = []
for rank, fidx in enumerate(flat):
    li, hi = np.unravel_index(fidx, score.shape)
    heads.append({
        "rank": rank + 1, "layer": int(li), "head": int(hi),
        "collapse": float(collapse[li, hi]), "diverge_trunc": float(diverge[li, hi]),
        "track_r": float(track_r[li, hi]) if np.isfinite(track_r[li, hi]) else None,
        "score": float(score[li, hi]),
        "term10_bins_base": [float(tb[i, li, hi]) for i in range(len(BINS))],
    })
res = {
    "bin_counts_base": [int(x) for x in nb], "bin_counts_slow": [int(x) for x in ns],
    "bin_counts_trunc": [int(x) for x in nt],
    "cum_share": {f"K{k}": float(cum[k - 1]) for k in (16, 32, 64, 128)},
    "n_heads_score_gt_0.05": int((score > 0.05).sum()),
    "n_heads_score_gt_0.10": int((score > 0.10).sum()),
    "top20": heads[:20],
}
json.dump(res, open(out_path, "w"), indent=1)
print(f"items(base/slow/trunc bins0)={nb[0]:.0f}/{ns[0]:.0f}/{nt[0]:.0f}")
print("cum_share:", {k: round(v, 3) for k, v in res["cum_share"].items()})
print(f"heads>0.05: {res['n_heads_score_gt_0.05']}  >0.10: {res['n_heads_score_gt_0.10']}")
for h in heads[:15]:
    print(f"  L{h['layer']}H{h['head']} score={h['score']:.3f} collapse={h['collapse']:+.3f} "
          f"diverge={h['diverge_trunc']:.3f} track_r={h['track_r'] if h['track_r'] is None else round(h['track_r'], 3)}")
print("DONE", out_path)

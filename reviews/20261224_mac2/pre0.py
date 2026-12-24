"""PRE-0 (BD_PREREG): progress decoding from 384-head term10 attention
summaries (TFATTN-S71B dump, D3A3000, PT panel). CPU only, numpy ridge.

Features per item/cell: term10 per head (384) at stop-relative bins
[0.6, 0.8, 0.9, 0.99] (same extraction as d4_null._cell_items).
Question: does the attention-summary vector track CONTENT progress or
CLOCK? Train ridge bin->progress on BASE items (split-half by item),
then apply zero-shot to RATE_SLOW and TRUNC_ONLY items:
- content-tracking: SLOW at its own bin b reads ~b (same content point);
  TRUNC at bin b reads ~b * (content fraction) < b.
- clock-tracking: SLOW at clock fraction b reads ~b/1.25 bins of BASE;
  TRUNC reads ~b (clock cannot know content is missing).
Targets are stop-relative bins by construction (feature extraction
anchors at each cell's stop frame) — this tests whether the SUMMARY
content at matched content-points matches across warp, which is the
warp-equivariance question. It cannot test PAUSE_INSERT/SUFFIX_SWAP
(absent from this dump) — stated limits per BD_PREREG PRE-0.

usage: pre0.py <ptbase> <ptslow> <pttrunc> <out.json>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d4_null import _cell_items, BINS  # noqa: E402

import numpy as np


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0)
    Xc = X - Xm
    ym = y.mean()
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xc.T @ (y - ym))
    return w, Xm, ym


def apply(model, X):
    w, Xm, ym = model
    return ym + (X - Xm) @ w


def main():
    base_dir, slow_dir, trunc_dir, out_path = sys.argv[1:5]
    B = _cell_items(base_dir)      # (n, 4, 24, 16)
    S = _cell_items(slow_dir)
    T = _cell_items(trunc_dir)
    n = min(len(B), len(S), len(T))
    B, S, T = B[:n], S[:n], T[:n]
    def flat(A):
        return A.reshape(n, len(BINS), -1)
    Bf, Sf, Tf = flat(B), flat(S), flat(T)
    y = np.array(BINS)
    # item split-half: train even items, test odd (and swap, averaged)
    res = {}
    for name, A in (("BASE", Bf), ("RATE_SLOW", Sf), ("TRUNC_ONLY", Tf)):
        maes = []
        for tr, te in ((np.arange(0, n, 2), np.arange(1, n, 2)),
                       (np.arange(1, n, 2), np.arange(0, n, 2))):
            model = ridge_fit(Bf[tr].reshape(-1, Bf.shape[2]),
                              np.tile(y, len(tr)))
            pred = apply(model, A[te].reshape(-1, A.shape[2])).reshape(len(te), -1)
            maes.append(np.abs(pred - y[None, :]))
        mae = np.concatenate(maes, 0)
        res[name] = {
            "mae_by_bin": {str(b): float(mae[:, i].mean())
                           for i, b in enumerate(BINS)},
            "mae_mean": float(mae.mean()),
            "pred_mean_by_bin": {str(b): float(np.concatenate(
                [apply(ridge_fit(Bf[np.arange(0, n, 2)].reshape(-1, Bf.shape[2]),
                                  np.tile(y, len(np.arange(0, n, 2)))),
                       A[np.arange(1, n, 2)].reshape(-1, A.shape[2])).reshape(-1, 4)[:, i],
                 apply(ridge_fit(Bf[np.arange(1, n, 2)].reshape(-1, Bf.shape[2]),
                                  np.tile(y, len(np.arange(1, n, 2)))),
                       A[np.arange(0, n, 2)].reshape(-1, A.shape[2])).reshape(-1, 4)[:, i]]).mean())
                for i, b in enumerate(BINS)},
        }
    # clock reference: predicting bin from bin itself under warp.
    # SLOW clock-hypothesis expectation for bin b: content reached at
    # absolute fraction b of the ORIGINAL duration = b/1.25.
    res["clock_expectation_RATE_SLOW"] = {str(b): float(b / 1.25) for b in BINS}
    res["n_items"] = int(n)
    res["bins"] = BINS
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""D4 aligned-step curves for candidate heads.

term10 mass for heads (L1H9, L23H3, L0H5, L1H13) vs NORMALIZED progress
x = step / stop_frame (trajectory fraction to EOS firing), binned.
Content-progress view for SLOW additionally uses x_c = step/(1.25*gt_len).
Descriptive; resolves the fraction-vs-content alignment confound of the
nominal-step per-head readout.

usage: python3 d4_aligned.py <cell> [<cell> ...]
"""
import json
import os
import statistics as st
import sys

import numpy as np

HEADS = [(1, 9), (23, 3), (0, 5), (1, 13), (21, 13), (0, 6), (11, 13)]
BINS = [0.2, 0.4, 0.6, 0.8, 0.9, 0.99]


def cell_curves(cell):
    tfdir = os.path.join(cell, "tf")
    rows = [json.loads(l) for l in open(os.path.join(tfdir, "tf_traces.jsonl"))]
    # curves[head][bin] -> list of term10 values (trajectory fraction)
    curves = {h: {b: [] for b in BINS} for h in HEADS}
    curves_c = {h: {b: [] for b in BINS} for h in HEADS}
    name = cell.rstrip("/").split("/")[-1]
    slow = "slow" in name
    for idx, r in enumerate(rows):
        f = os.path.join(tfdir, "attn", f"item_{idx:05d}.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        cs = d["call_shapes"]
        mask = (cs[:, 0] == 2) & (cs[:, 1] == 16)
        gen = np.nonzero(mask)[0]
        nsteps = len(gen) // 24
        stop = int(r.get("stop_frame") or nsteps)
        gt = int(r.get("gt_len") or stop)
        if nsteps == 0 or stop <= 0:
            continue
        kv0 = int(cs[gen[0], 2])
        want_steps = set()
        for b in BINS:
            s = min(nsteps - 1, int(b * stop))
            want_steps.add(s)
            if slow:
                want_steps.add(min(nsteps - 1, int(b * 1.25 * gt)))
        for s in sorted(want_steps):
            grp = gen[s * 24:(s + 1) * 24]
            for (li, hi) in HEADS:
                W = d[f"w{int(grp[li]):05d}"]  # [2,16,kv]
                t10 = float(W[:, hi, max(0, kv0 - 10):kv0].sum(axis=1).mean())
                xt = s / stop
                for b in BINS:
                    if abs(xt - b) < 0.03:
                        curves[(li, hi)][b].append(t10)
                if slow:
                    xc = s / (1.25 * gt) if gt else 0
                    for b in BINS:
                        if abs(xc - b) < 0.03:
                            curves_c[(li, hi)][b].append(t10)
    return curves, curves_c


for cell in sys.argv[1:]:
    name = cell.rstrip("/").split("/")[-1]
    curves, curves_c = cell_curves(cell)
    print(f"\n== {name} (trajectory fraction step/stop) term10 mean ==")
    for h in HEADS:
        vals = [f"{st.mean(curves[h][b]):.2f}(n{len(curves[h][b])})"
                if curves[h][b] else "  -  " for b in BINS]
        print(f"  L{h[0]}H{h[1]}: " + " ".join(vals))
    if "slow" in name:
        print(f"== {name} (content fraction step/(1.25*gt)) ==")
        for h in HEADS:
            vals = [f"{st.mean(curves_c[h][b]):.2f}(n{len(curves_c[h][b])})"
                    if curves_c[h][b] else "  -  " for b in BINS]
            print(f"  L{h[0]}H{h[1]}: " + " ".join(vals))
print("DONE")

"""D4 per-head analysis: at content-end step (~gt_len), per (layer, head)
attention mass on terminal-10 prefix positions and whole prefix,
averaged over items per cell. Reports largest BASE-vs-TRUNC and
BASE-vs-SLOW differences. Descriptive.

usage: python3 d4_perhead.py <items.jsonl> <cell> [<cell> ...]
cell contains tf/tf_traces.jsonl + tf/attn/item_*.npz
(content-end step index = min(n_gen_steps-1, gt_len))
"""
import json
import os
import statistics as st
import sys

import numpy as np

items_path = sys.argv[1]
cells = sys.argv[2:]


def cell_stats(cell):
    tfdir = os.path.join(cell, "tf")
    rows = [json.loads(l) for l in open(os.path.join(tfdir, "tf_traces.jsonl"))]
    term_acc = np.zeros((24, 16))
    pref_acc = np.zeros((24, 16))
    n = 0
    for idx, r in enumerate(rows):
        f = os.path.join(tfdir, "attn", f"item_{idx:05d}.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        cs = d["call_shapes"]
        mask = (cs[:, 0] == 2) & (cs[:, 1] == 16)
        gen = np.nonzero(mask)[0]
        nsteps = len(gen) // 24
        if nsteps == 0:
            continue
        gt = int(r.get("gt_len") or 0)
        s = min(nsteps - 1, gt)
        grp = gen[s * 24:(s + 1) * 24]
        kv0 = int(cs[gen[0], 2])
        for li, g in enumerate(grp):
            W = d[f"w{int(g):05d}"]  # [2,16,kv]
            wm = W.mean(axis=0)      # [16,kv] CFG branches averaged
            term_acc[li] += wm[:, max(0, kv0 - 10):kv0].sum(axis=1)
            pref_acc[li] += wm[:, :kv0].sum(axis=1)
        n += 1
    return term_acc / max(n, 1), pref_acc / max(n, 1), n


stats = {}
for c in cells:
    name = c.rstrip("/").split("/")[-1]
    t, p, n = cell_stats(c)
    stats[name] = (t, p)
    print(f"{name}: items={n} mean term10={t.mean():.3f} mean prefix={p.mean():.3f}")

names = list(stats)
if len(names) >= 2:
    base = names[0]
    for other in names[1:]:
        for lbl, arr_i in (("term10", 0), ("prefix", 1)):
            diff = stats[other][arr_i] - stats[base][arr_i]
            flat = np.argsort(np.abs(diff), axis=None)[-5:][::-1]
            print(f"\n{other} - {base} ({lbl}) largest |diff| (layer,head,diff):")
            for fidx in flat:
                li, hi = np.unravel_index(fidx, diff.shape)
                print(f"  L{li} H{hi}: {diff[li, hi]:+.3f} "
                      f"(base {stats[base][arr_i][li, hi]:.3f} -> {stats[other][arr_i][li, hi]:.3f})")
print("DONE")

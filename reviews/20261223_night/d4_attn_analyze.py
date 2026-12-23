"""D4 attention analysis (descriptive): per generation step, attention mass
over prefix regions from tf_attn per-call npz captures.

Generation calls have shape (2, 16, kv) with exactly 24 calls per kv_len
(one per layer, execution order); kv_len = prefix_len + step. Batch index
0/1 are the two CFG branches (reported separately). Regions within the
prefix: [0, prefix) whole prefix; (prefix-nphon, prefix) phoneme tail
where nphon = len(ipa tokens of the item). No region claim beyond the
token layout documented in tf_attn saver; results are descriptive.

Usage: python3 d4_attn_analyze.py <cell_dir> [<cell_dir> ...]
Each cell_dir contains tf/tf_traces.jsonl and tf/attn/item_*.npz.
Items jsonl path via --items (same for all cells).
Output: JSON per cell to stdout.
"""
import json
import os
import sys

import numpy as np

items_path = None
cells = []
it = iter(sys.argv[1:])
for a in it:
    if a == "--items":
        items_path = next(it)
    else:
        cells.append(a)
assert items_path and cells, "need --items and >=1 cell dir"

items = {}
for line in open(items_path):
    r = json.loads(line)
    items[r.get("filename") or r.get("id")] = r


def analyze_cell(cell):
    tfdir = os.path.join(cell, "tf")
    rows = [json.loads(l) for l in open(os.path.join(tfdir, "tf_traces.jsonl"))]
    out = {"cell": cell, "n_items": len(rows), "items": []}
    for idx, r in enumerate(rows):
        f = os.path.join(tfdir, "attn", f"item_{idx:05d}.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        cs = d["call_shapes"]
        mask = (cs[:, 0] == 2) & (cs[:, 1] == 16)
        gen_idx = np.nonzero(mask)[0]
        kv0 = int(cs[gen_idx[0], 2]) if len(gen_idx) else 0
        item = items.get(r["filename"], {})
        ipa = item.get("ipa") or item.get("phonemes") or ""
        nphon = len(ipa.split()) if isinstance(ipa, str) else len(ipa or [])
        steps = []
        for s0 in range(0, len(gen_idx) - 23, 24):
            grp = gen_idx[s0:s0 + 24]
            kv = int(cs[grp[0], 2])
            if len({int(cs[g, 2]) for g in grp}) != 1:
                break
            # mean over layers+heads per batch branch: (2, kv)
            W = np.stack([d[f"w{int(g):05d}"] for g in grp]).mean(axis=(0, 1))
            pref = W[:, :kv0]
            mass_prefix = float(pref.sum(axis=1).mean())
            tail = W[:, max(0, kv0 - max(1, nphon)):kv0]
            mass_tail = float(tail.sum(axis=1).mean()) if tail.size else 0.0
            term = W[:, max(0, kv0 - 10):kv0]
            mass_term10 = float(term.sum(axis=1).mean())
            mass_recent = float(W[:, max(kv0, kv - 25):kv].sum(axis=1).mean()) if kv > kv0 else 0.0
            steps.append({"step": s0 // 24, "kv": kv, "mass_prefix": mass_prefix,
                          "mass_phontail": mass_tail, "mass_term10": mass_term10,
                          "mass_recent25": mass_recent,
                          "mass_prefix_b0": float(pref[0].sum()),
                          "mass_prefix_b1": float(pref[1].sum())})
        out["items"].append({"filename": r["filename"], "gt_len": r.get("gt_len"),
                             "stop_frame": r.get("stop_frame"), "prefix_len": kv0,
                             "nphon": nphon, "steps": steps})
    return out


res = [analyze_cell(c) for c in cells]
json.dump(res, sys.stdout)
print()

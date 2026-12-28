#!/usr/bin/env python3
"""Factorial branch-z decomposition readout.

Per diag npz: verify (a) logit affine identity guided == null + cfg*(cond-null)
with cfg from filename, (b) offline recompute W.z_cond+b == eos_cond and
W.z_null+b == eos_null within fp16 tolerance (needs checkpoint on worker).
Readouts per item: stop frame/length, first threshold-crossing frame per
branch (thr=-1.0 serving), branch logit values around guided stop.
usage (worker cpu.sh): analyze_fact.py DIAG_DIR CKPT OUT.json [THR]
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)
diag, ckpt_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
THR = float(sys.argv[4]) if len(sys.argv) > 4 else -1.0
sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
W = sd["flow_lm.out_eos.weight"].float()[0]
b = float(sd["flow_lm.out_eos.bias"][0])


def first_cross(x, thr):
    idx = np.nonzero(np.asarray(x) > thr)[0]
    return int(idx[0]) if len(idx) else None


items = []
for p in sorted(glob.glob(str(Path(diag) / "*.npz"))):
    d = np.load(p)
    name = Path(p).stem
    m = re.search(r"__cfg([\d.]+)__", name)
    cfg = float(m.group(1)) if m else 2.0
    eos = d["eos"].astype(np.float64)
    ec = d["eos_cond"].astype(np.float64)
    en = d["eos_null"].astype(np.float64)
    zc = torch.from_numpy(d["z_cond"].astype(np.float32))
    zn = torch.from_numpy(d["z_null"].astype(np.float32))
    rec_c = (zc @ W + b).numpy()
    rec_n = (zn @ W + b).numpy()
    affine = en + cfg * (ec - en)
    n = min(len(eos), len(ec), len(en))
    item = {
        "item": name, "cfg": cfg, "frames": int(n),
        "affine_maxdiff": float(np.abs(affine[:n] - eos[:n]).max()) if n else None,
        "recompute_cond_maxdiff": float(np.abs(rec_c[:n] - ec[:n]).max()) if n else None,
        "recompute_null_maxdiff": float(np.abs(rec_n[:n] - en[:n]).max()) if n else None,
        "cross_guided": first_cross(eos, THR),
        "cross_cond": first_cross(ec, THR),
        "cross_null": first_cross(en, THR),
        "at_stop_minus3": {
            "guided": [round(float(x), 2) for x in eos[max(0, n - 3):n]],
            "cond": [round(float(x), 2) for x in ec[max(0, n - 3):n]],
            "null": [round(float(x), 2) for x in en[max(0, n - 3):n]]},
        "midpoint": {
            "guided": round(float(eos[n // 2]), 2) if n else None,
            "cond": round(float(ec[n // 2]), 2) if n else None,
            "null": round(float(en[n // 2]), 2) if n else None},
        "ended": bool(d["ended"]) if "ended" in d.files else None,
    }
    items.append(item)
    print(name, "frames", n, "affine", item["affine_maxdiff"],
          "rec_c", item["recompute_cond_maxdiff"], "rec_n", item["recompute_null_maxdiff"],
          "cross g/c/n", item["cross_guided"], item["cross_cond"], item["cross_null"])
out = {"thr": THR, "n_items": len(items), "items": items}
json.dump(out, open(out_path, "w"), indent=1, sort_keys=True)
print("wrote", out_path)

#!/usr/bin/env python3
"""Is the SSL-alignment wrapper at weight 0 the plain trainer? Compare a wrapped weight-0 checkpoint with the
plain run's checkpoint of the same step, on the tensors both have (the wrapper adds `repa_proj.*`).
EQUIVALENT: same sampler state and every common tensor within 1e-4 (two identical plain runs differ by <= 1e-6;
a resumed run with a different noise stream differed by 4 - 6e-4). Otherwise DIFFERENT: the plain run is then a
matched-recipe reference, not the weight-0 arm. usage: zero_compare.py PLAIN.pt WRAPPED.pt OUT.json"""
import json
import sys

import torch

a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[1:3])
rep = {"step": [int(a["step"]), int(b["step"])], "groups": {}}
worst = 0.0
for g in ("model", "cpe", "ema"):
    x, y = a.get(g) or {}, b.get(g) or {}
    common = sorted(set(x) & set(y))
    diff = max((float((x[k].float() - y[k].float()).abs().max()) for k in common), default=0.0)
    rep["groups"][g] = {"common": len(common), "only_plain": sorted(set(x) - set(y))[:8], "only_wrapped": sorted(set(y) - set(x))[:8],
                        "max_abs_diff": diff}
    worst = max(worst, diff)
    if set(x) - set(y):
        worst = float("inf")
rep["sampler_equal"] = a["sampler_order"] == b["sampler_order"] and a["sampler_pos"] == b["sampler_pos"]
rep["max_abs_diff"] = worst
rep["status"] = "EQUIVALENT" if rep["step"][0] == rep["step"][1] and rep["sampler_equal"] and worst < 1e-4 else "DIFFERENT"
json.dump(rep, open(sys.argv[3], "w"), indent=1)
print(json.dumps(rep))

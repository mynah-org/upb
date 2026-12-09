#!/usr/bin/env python3
"""Exact-resume check: compare every tensor of two full checkpoints. usage: compare_checkpoints.py A.pt B.pt OUT.json"""
import json
import sys

import torch

a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[1:3])
report = {"step": [int(a["step"]), int(b["step"])], "groups": {}}
worst = 0.0
for group in ("model", "cpe", "ema"):
    x, y = a.get(group) or {}, b.get(group) or {}
    diff = max((float((x[k].float().cpu() - y[k].float().cpu()).abs().max()) for k in x), default=0.0) if set(x) == set(y) else float("inf")
    report["groups"][group] = {"tensors": len(x), "max_abs_diff": diff}
    worst = max(worst, diff)
report["sampler_equal"] = a["sampler_order"] == b["sampler_order"] and a["sampler_pos"] == b["sampler_pos"]
report["max_abs_diff"] = worst
report["status"] = "EXACT" if worst == 0.0 and report["sampler_equal"] else ("CLOSE" if worst < 1e-4 and report["sampler_equal"] else "DIVERGED")
json.dump(report, open(sys.argv[3], "w"), indent=2)
print(json.dumps(report))

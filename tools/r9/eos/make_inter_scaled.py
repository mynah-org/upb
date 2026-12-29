#!/usr/bin/env python3
"""Derived checkpoint for one diagnostic: the hybrid encoder's interaction residual scaled by a constant.

Review finding (2026-12-09): the encoder drops the interaction residual per position in training (p = 0.3) without
rescaling, so in evaluation the residual is present at every position, 1 / 0.7 times its training-time mean. Each
position saw the full residual 70 % of the time, so this is a joint shift, not an unseen input; whether it matters
for the raw-weight stopping failures is what the evaluation of this derived checkpoint measures. The source
checkpoint is read, never written; the output is a new file marked as derived. Not a model candidate.

usage: make_inter_scaled.py SOURCE.pt OUT.pt SCALE
"""
import sys
from pathlib import Path

import torch

src, dst, scale = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
if dst.exists():
    sys.exit(f"{dst} exists: not overwritten")
ck = torch.load(src, map_location="cpu", weights_only=False)
keys = [k for k in ck["cpe"] if k.startswith("inter_out.")]
if not keys:
    sys.exit("the checkpoint's encoder has no interaction output layer (not a hybrid arm)")
for k in keys:
    ck["cpe"][k] = ck["cpe"][k] * scale
for k in list((ck.get("ema") or {})):
    if k.startswith("cpe.inter_out."):
        ck["ema"][k] = ck["ema"][k] * scale
ck["derived"] = {"from": str(src), "change": f"cpe.inter_out.* multiplied by {scale}", "purpose": "diagnostic only"}
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.with_name(dst.name + ".tmp")
torch.save(ck, tmp)
tmp.rename(dst)
print("scaled", keys, "by", scale, "->", dst)

#!/usr/bin/env python3
"""The EOS head of a checkpoint's weight set, in the fit tool's format, optionally with a constant added to the bias
(a head that DIFFERS from the checkpoint's, for the derivation self-test: with an identical head a tool that replaced
nothing would pass). usage: extract_head.py CHECKPOINT.pt raw|ema OUT.pt [BIAS_ADD]"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from derive_eos_ckpt import KEYS  # noqa: E402

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
group, kw, kb = KEYS[sys.argv[2]]
if os.path.exists(sys.argv[3]):
    raise SystemExit(f"{sys.argv[3]} exists")
add = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
torch.save({"weight": ck[group][kw].detach().reshape(-1).clone(), "bias": ck[group][kb].detach().reshape(-1).clone() + add}, sys.argv[3])
print("head", tuple(ck[group][kw].shape), "bias add", add)

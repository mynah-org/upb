#!/usr/bin/env python3
"""Encoder-output separation of each marked phone from its plain twin (CPU): cosine between the two vectors in V_V
contexts (a, i, u), with the nearest other phone and the inventory median for scale. A cosine near 1 means the
encoder hands the backbone almost the same vector for both members: no contrast can be realised downstream, and an
analogy test is passed trivially. usage: twin_separation.py LABEL=CHECKPOINT=LANGUAGE [...]  (raw weights)"""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analogy_audit as A
from upbn.encoder import build_encoder
for label, path, lang in [((x.split("=", 2) + [""])[0], (x.split("=", 2) + [""])[1], (x.split("=", 2) + ["", ""])[2] or None) for x in sys.argv[1:]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    enc = build_encoder(ck["cpe_config"], dict(ck["cpe"])).eval()
    vec = A.vectors(enc, lang)
    v = {ph: A.mean_vec(vec, ["VCV_a", "VCV_i", "VCV_u"], ph) for ph in A.INVENTORY}
    v = {k: x for k, x in v.items() if x is not None}
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(v[a], v[b], dim=0))
    out = []
    for c, d in A.EMPH + [("k", "q"), ("h", "ħ")]:
        if c not in v or d not in v: continue
        others = sorted((cos(c, o) for o in v if o not in (c, d)), reverse=True)
        out.append(f"{c}:{d} cos {cos(c, d):.3f} (next nearest to {c}: {others[0]:.3f}, median {others[len(others)//2]:.3f})")
    print(label, ck["cpe_config"]["arm"], "| " + " | ".join(out))

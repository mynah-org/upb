#!/usr/bin/env python3
"""Does the front normalisation attenuate the base consonant when a modifier is added? Read-only probe of TRAINED
checkpoints (CPU; one checkpoint in memory at a time). Hypothesis N-1 of the independent adversarial review of
2026-12-13: in the hybrid encoder the modifier is added to the core BEFORE `front_norm`, so a modifier whose norm is
comparable to the core's rescales the core's share of the normalised vector — a mechanism for the observed trade-off
between modifier marking and base identity. The review measured it on an INITIALISED encoder; this measures what
training made of it. It says nothing about acoustics: it is a statement about encoder geometry only.

For every checkpoint, weight set (raw, ema) and (base, marked) pair, in the null language and word-medial:
  core_norm          ||core(base)||                      (additive lane; identical for base and marked by construction)
  mod_norm           ||mod_scale * gate ⊙ modifier||      of the marked segment, with the gate values of its active bits
  inter_norm_*       ||interaction term|| of base and marked
  ratio_mod_core     mod_norm / core_norm
  cos_pre            cos(front(marked), front(base))            before the normalisation
  cos_post           cos(front_norm(front(marked)), front_norm(front(base)))
  proj_post          <front_norm(marked), unit(front_norm(base))> / ||front_norm(base)||   (share of the base direction kept)
  cos_out            the same cosine after the whole encoder on the one-segment sequence (context blocks, output norm)
  strength sweep     cos_post and proj_post with the modifier term scaled by s in SWEEP (s = 1 is the trained model)
usage: front_norm_probe.py OUT.json NAME=CHECKPOINT.pt [NAME=CHECKPOINT.pt ...] [--pairs z:zˤ,s:sˤ,...]"""
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from upbn import schema_v3 as v3  # noqa: E402
from upbn.acquire3 import fresh_encoder  # noqa: E402

PAIRS = "z:zˤ,s:sˤ,d:dˤ,t:tˤ,ð:ðˤ,r:rˤ,k:q,h:ħ"
SWEEP = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def parts(enc, seg: str):
    """core, modifier term, interaction term and gate of one segment (null language, word-medial, eval mode)."""
    x = torch.tensor([[v3.segment_feature_vector(seg, False, False)]], dtype=torch.float32)
    a, b = v3.LANES["modifier"]
    core = enc.additive(torch.cat([x[..., :a], x[..., b:]], dim=-1))
    gate = torch.sigmoid(enc.mod_gate(core)) * x[..., a:b]
    mod = enc.mod_scale * (gate @ enc.modifier)
    inter = enc.inter_out(F.gelu(enc.inter_in(x), approximate="tanh"))
    active = [(v3.FEATURE_NAMES[a + i], round(float(gate[0, 0, i]), 4)) for i in range(b - a) if float(x[0, 0, a + i]) != 0]
    return core[0, 0], mod[0, 0], inter[0, 0], active, x


def cos(u, v):
    return float(F.cosine_similarity(u[None], v[None]).item())


def whole(enc, x):
    """The encoder's output for a one-segment sequence in the null language."""
    pack = {"features": x, "seg_mask": torch.ones(1, 1, dtype=torch.bool), "lang_ids": torch.zeros(1, dtype=torch.long)}
    return enc(pack)[0, 0]


def probe(enc, pairs):
    out = []
    with torch.no_grad():
        for base, marked in pairs:
            cb, mb, ib, _, xb = parts(enc, base)
            cm, mm, im, active, xm = parts(enc, marked)
            fb, fm = cb + mb + ib, cm + mm + im
            nb, nm = enc.front_norm(fb), enc.front_norm(fm)
            row = {"pair": f"{base}|{marked}", "same_core": bool(torch.allclose(cb, cm)), "core_cos_base_vs_marked": round(cos(cb, cm), 4),
                   "core_norm": round(float(cm.norm()), 4), "mod_norm": round(float(mm.norm()), 4), "base_mod_norm": round(float(mb.norm()), 4),
                   "inter_norm_base": round(float(ib.norm()), 4), "inter_norm_marked": round(float(im.norm()), 4),
                   "ratio_mod_core": round(float(mm.norm() / cm.norm().clamp_min(1e-9)), 4), "gates": active,
                   "cos_core_mod": round(cos(cm, mm), 4) if float(mm.norm()) > 0 else None,
                   "cos_pre": round(cos(fm, fb), 4), "cos_post": round(cos(nm, nb), 4),
                   "proj_post": round(float((nm @ nb) / (nb @ nb)), 4), "cos_out": round(cos(whole(enc, xm), whole(enc, xb)), 4), "sweep": {}}
            for s in SWEEP:
                ns = enc.front_norm(cm + s * mm + im)
                row["sweep"][f"{s:g}"] = {"cos_post": round(cos(ns, nb), 4), "proj_post": round(float((ns @ nb) / (nb @ nb)), 4)}
            out.append(row)
    return out


def main(argv):
    pairs_arg = PAIRS
    if "--pairs" in argv:
        i = argv.index("--pairs"); pairs_arg = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    pairs = [tuple(p.split(":")) for p in pairs_arg.split(",")]
    res = {"schema": "upb-front-norm-probe/1", "pairs": pairs_arg, "scope": "encoder geometry of trained checkpoints, null language, one segment; not acoustics", "checkpoints": {}}
    for item in argv[1:]:
        name, path = item.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        entry = {"path": os.path.basename(os.path.dirname(os.path.dirname(path))) + "/…/" + os.path.basename(path), "step": ck.get("step"), "arm": ck["cpe_config"].get("arm"), "weights": {}}
        if ck["cpe_config"].get("arm") not in ("hybrid_v3", "hybrid_v3_shuffled"):
            entry["skipped"] = "not a hybrid encoder: it has no modifier lane"
        else:
            states = {"raw": dict(ck["cpe"])}
            if ck.get("ema"):
                st = dict(ck["cpe"])
                for k, t in ck["ema"].items():
                    group, n = k.split(".", 1)
                    if group != "model":
                        st[n] = t.detach().cpu().to(st[n].dtype)
                states["ema"] = st
            for which, st in states.items():
                enc = fresh_encoder(ck["cpe_config"], st).eval()
                entry["weights"][which] = {"mod_scale": round(float(enc.mod_scale), 4), "out_gain": round(float(enc.out_gain), 4), "pairs": probe(enc, pairs)}
        res["checkpoints"][name] = entry
        del ck
    tmp = argv[0] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    os.replace(tmp, argv[0])
    for name, e in res["checkpoints"].items():
        for which, w in e.get("weights", {}).items():
            for r in w["pairs"]:
                print(f"{name:14} {which:3} {r['pair']:6} core {r['core_norm']:7.3f} mod {r['mod_norm']:7.3f} ratio {r['ratio_mod_core']:5.2f} cos_pre {r['cos_pre']:.3f} cos_post {r['cos_post']:.3f} proj {r['proj_post']:.3f} cos_out {r['cos_out']:.3f} gates {r['gates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

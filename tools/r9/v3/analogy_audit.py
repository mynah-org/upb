#!/usr/bin/env python3
"""Leakage audit of the encoder analogy result on the pharyngealisation offset (CPU).

The first reading (analogy_emphatic.py) used quadruples a:b :: c:d with the same carrier vowels on both sides. This
audit asks whether that result survives a stricter construction and what it is worth:

  held-out target   for each target pair (c, d) the offset is the mean of (b - a) over the OTHER pairs only; d and
                    its plain twin never enter the offset.
  independent       the offset is estimated in one set of contexts and applied in a disjoint one (carrier vowel
  contexts          and position: V_V with a / i, against u; and against word-initial and word-final position).
  denominators      every rate is printed as hits / targets.
  null controls     nearest   no offset at all: is d simply the nearest phone to c? (then the analogy adds nothing)
                    voicing   the offset of another feature (voiced - voiceless), same procedure
                    random    offsets between random phone pairs of the inventory (seeded, 500 draws)
  construction      the same statistics for a freshly initialised encoder of the same configuration: what the
                    featurisation gives before any training.

Scope of the claim: geometry of the encoder OUTPUT only. Nothing here says the backbone turns such a vector into
the right sound; acoustic compositionality is measured by generation on held-out combinations, not here.

usage: analogy_audit.py CHECKPOINT OUT.json [--weights raw|ema] [--language L] [--heldout ðˤ]"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upbn.encoder import build_encoder  # noqa: E402

EMPH = [("z", "zˤ"), ("s", "sˤ"), ("t", "tˤ"), ("ð", "ðˤ"), ("r", "rˤ")]
VOICING = [("p", "b"), ("t", "d"), ("k", "ɡ"), ("f", "v"), ("s", "z"), ("ʃ", "ʒ")]
INVENTORY = sorted({x for p in EMPH + VOICING for x in p} | set(
    "m n ŋ ɲ l j w h x ɣ θ ɾ ʔ q ħ ʕ ʁ χ c ɟ ʎ".split()) | {"t͡ʃ", "d͡ʒ", "t͡s", "d͡z"})
CONTEXTS = {"VCV_a": ("a{p}a", 1), "VCV_i": ("i{p}i", 1), "VCV_u": ("u{p}u", 1), "initial_a": ("{p}a", 0), "final_a": ("a{p}", 1),
            "initial_u": ("{p}u", 0), "final_i": ("i{p}", 1)}
SPLITS = [("carrier", ["VCV_a", "VCV_i"], ["VCV_u"]), ("position_initial", ["VCV_a", "VCV_i"], ["initial_u"]),
          ("position_final", ["VCV_a", "VCV_u"], ["final_i"]), ("same_context", ["VCV_a", "VCV_i", "VCV_u"], ["VCV_a", "VCV_i", "VCV_u"])]


def vectors(enc, lang) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {c: {} for c in CONTEXTS}
    with torch.no_grad():
        for ctx, (tpl, idx) in CONTEXTS.items():
            for ph in INVENTORY:
                pk = enc.featurize_texts([tpl.format(p=ph)], [lang], device=torch.device("cpu"), unknown_language="null")
                if int(pk["lengths"][0]) != len(tpl.replace("{p}", "x")):
                    continue                                   # the segmenter did not keep the phone as one segment
                out[ctx][ph] = enc(pk)[0, idx].float()
    return out


def mean_vec(vec, ctxs, ph):
    xs = [vec[c][ph] for c in ctxs if ph in vec[c]]
    return torch.stack(xs).mean(0) if len(xs) == len(ctxs) else None


def rank_of(target: str, query: torch.Tensor, cand: dict[str, torch.Tensor], exclude: set[str]) -> int | None:
    names = [n for n in cand if n not in exclude]
    if target not in names:
        return None
    sims = torch.nn.functional.cosine_similarity(torch.stack([cand[n] for n in names]), query[None], dim=-1)
    order = [names[i] for i in sims.argsort(descending=True).tolist()]
    return 1 + order.index(target)


def evaluate(vec, fit_ctx, test_ctx, pairs, rng) -> dict:
    """Leave-one-pair-out: offsets from `fit_ctx`, queries and candidates from `test_ctx`."""
    cand = {ph: mean_vec(vec, test_ctx, ph) for ph in INVENTORY}
    cand = {k: v for k, v in cand.items() if v is not None}
    fit = {ph: mean_vec(vec, fit_ctx, ph) for ph in INVENTORY}
    rows = []
    for c, d in pairs:
        others = [(a, b) for a, b in pairs if (a, b) != (c, d) and fit.get(a) is not None and fit.get(b) is not None]
        if c not in cand or d not in cand or len(others) < 2:
            rows.append({"target": d, "status": "not_measured"})
            continue
        off = torch.stack([fit[b] - fit[a] for a, b in others]).mean(0)
        voic = [(a, b) for a, b in VOICING if fit.get(a) is not None and fit.get(b) is not None and c not in (a, b)]
        v_off = torch.stack([fit[b] - fit[a] for a, b in voic]).mean(0)
        v_off = v_off * off.norm() / v_off.norm().clamp_min(1e-9)
        pool = [p for p in fit if fit[p] is not None and p not in (c, d)]
        rnd = []
        for _ in range(500):
            a, b = rng.sample(pool, 2)
            r_off = fit[b] - fit[a]
            r_off = r_off * off.norm() / r_off.norm().clamp_min(1e-9)
            rnd.append(rank_of(d, cand[c] + r_off, cand, {c}) == 1)
        rows.append({"target": d, "status": "measured", "others": len(others), "candidates": len(cand) - 1,
                     "rank": rank_of(d, cand[c] + off, cand, {c}), "rank_no_offset": rank_of(d, cand[c], cand, {c}),
                     "rank_voicing_offset": rank_of(d, cand[c] + v_off, cand, {c}),
                     "random_offset_top1": sum(rnd) / len(rnd),
                     "offset_cos_to_true": float(torch.nn.functional.cosine_similarity(off, cand[d] - cand[c], dim=0))})
    m = [r for r in rows if r["status"] == "measured"]
    frac = lambda k: f"{sum(r[k] == 1 for r in m)}/{len(m)}"  # noqa: E731
    return {"targets": len(rows), "measured": len(m), "top1": frac("rank"), "top1_no_offset": frac("rank_no_offset"),
            "top1_voicing_offset": frac("rank_voicing_offset"),
            "top1_random_offset_mean": sum(r["random_offset_top1"] for r in m) / max(len(m), 1), "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--weights", choices=("raw", "ema"), default="raw")
    p.add_argument("--language", default="")
    p.add_argument("--heldout", default="")
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    state = dict(ck["cpe"])
    if a.weights == "ema":
        if not ck.get("ema"):
            raise SystemExit("--weights ema: the checkpoint has no EMA")
        for k, t in ck["ema"].items():
            if k.startswith("cpe."):
                state[k[4:]] = t.detach().cpu().to(state[k[4:]].dtype)
    lang = a.language or None
    result = {"schema": "upb-analogy-audit/1", "checkpoint": str(a.checkpoint), "step": int(ck["step"]), "weights": a.weights,
              "arm": ck["cpe_config"]["arm"], "language": lang, "inventory": len(INVENTORY), "heldout": a.heldout or None,
              "training_exclusion": {k: ck["config"].get(k) for k in ("excluded_segments", "donor_rows_removed_excluded", "exclude_donor_segments")},
              "encoders": {}}
    torch.manual_seed(1234)
    variants = {"trained": build_encoder(ck["cpe_config"], state).eval(), "fresh_init": build_encoder(ck["cpe_config"]).eval()}
    for name, enc in variants.items():
        vec = vectors(enc, lang)
        result["encoders"][name] = {"phones_per_context": {c: len(v) for c, v in vec.items()}, "splits": {}}
        for split, fit_ctx, test_ctx in SPLITS:
            result["encoders"][name]["splits"][split] = evaluate(vec, fit_ctx, test_ctx, EMPH, random.Random(7))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    for name, e in result["encoders"].items():
        for split, s in e["splits"].items():
            held = next((r for r in s["rows"] if r["target"] == a.heldout and r["status"] == "measured"), None)
            print(f"{result['arm']:18s} {name:10s} {split:17s} top1 {s['top1']}  no-offset {s['top1_no_offset']}  voicing {s['top1_voicing_offset']}"
                  f"  random {s['top1_random_offset_mean']:.3f}" + (f"  heldout {a.heldout}: rank {held['rank']} (no offset {held['rank_no_offset']})/{held['candidates']}" if held else ""))
    print("exclusion", result["training_exclusion"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Phonetic analogies in the UPB encoder output (CPU diagnostic; recovered proposal, 2026-12-09).

Earlier test: an analogy LOSS on the factorised table of the previous interface was rejected (P5b). That was an
intervention on one implementation; whether a jointly trained encoder ends up with parallel feature offsets was
never measured. This measures it and compares it with the shuffled-feature arm, which has the same capacity and
training but no usable feature geometry: any analogy score the shuffled arm reaches is not composition.

Each phone X is encoded in the fixed carriers `a X a`, `i X i`, `u X u` (the encoder is contextual); the vector of
X is the mean centre-position output. For a proportional quadruple a : b :: c : d (voicing, nasality, place,
manner pairs listed below):

  offset_cos   cosine between (b - a) and (d - c)
  rank         rank of the true d among all inventory phones (a, b, c excluded) by cosine to c + (b - a)
  top1         share of quadruples with rank 1

Null: the same statistics over random quadruples of the same inventory (seeded). Quadruples that involve a
phone listed in --flag are reported separately (a phone held out from training: does the encoder place the
unseen phone where the offsets of seen phones predict?).

Reading rule, fixed here: analogy structure is PRESENT when top1 >= 0.5 and mean offset_cos exceeds the 95th
percentile of the null; it counts as evidence of composition only if the shuffled arm, measured the same way,
is not PRESENT. usage: analogy.py CHECKPOINT OUT.json [--weights raw|ema] [--language L] [--flag ɡ,ɲ]"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn.encoder import build_encoder  # noqa: E402

PAIRS = {
    "voicing": [("p", "b"), ("t", "d"), ("k", "ɡ"), ("f", "v"), ("s", "z"), ("ʃ", "ʒ"), ("t͡ʃ", "d͡ʒ")],
    "nasal": [("b", "m"), ("d", "n"), ("ɡ", "ŋ"), ("ɟ", "ɲ")],
    "stop_to_fricative": [("p", "f"), ("t", "s"), ("b", "v"), ("d", "z")],
    "labial_to_alveolar": [("p", "t"), ("b", "d"), ("m", "n"), ("f", "s"), ("v", "z")],
    "alveolar_to_velar": [("t", "k"), ("d", "ɡ"), ("n", "ŋ")],
}
EXTRA = ["l", "r", "j", "w", "h", "x", "ɣ", "c", "ɾ", "θ", "ð", "ʔ", "t͡s", "d͡z", "ɲ", "ʎ"]
CARRIERS = ("a", "i", "u")


def quadruples() -> list[tuple[str, str, str, str, str]]:
    out = []
    for kind, pairs in PAIRS.items():
        for i, (a, b) in enumerate(pairs):
            for j, (c, d) in enumerate(pairs):
                if i != j:
                    out.append((kind, a, b, c, d))
    return out


def score(vec: dict[str, torch.Tensor], quads) -> list[dict]:
    names = sorted(vec)
    mat = torch.nn.functional.normalize(torch.stack([vec[n] for n in names]), dim=-1)
    rows = []
    for kind, a, b, c, d in quads:
        if not all(x in vec for x in (a, b, c, d)):
            continue
        off1, off2 = vec[b] - vec[a], vec[d] - vec[c]
        pred = torch.nn.functional.normalize(vec[c] + off1, dim=-1)
        sims = mat @ pred
        cand = [(float(sims[i]), n) for i, n in enumerate(names) if n not in (a, b, c)]
        cand.sort(reverse=True)
        rows.append({"kind": kind, "quad": [a, b, c, d],
                     "offset_cos": float(torch.nn.functional.cosine_similarity(off1, off2, dim=0)),
                     "rank": 1 + [n for _, n in cand].index(d), "nearest": cand[0][1]})
    return rows


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "offset_cos": sum(r["offset_cos"] for r in rows) / len(rows),
            "top1": sum(r["rank"] == 1 for r in rows) / len(rows),
            "median_rank": sorted(r["rank"] for r in rows)[len(rows) // 2]}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", choices=("raw", "ema"), default="raw")
    p.add_argument("--language", default="", help="registered language for the FiLM; empty = null language")
    p.add_argument("--flag", default="")
    p.add_argument("--null-draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261209)
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    state = dict(ck["cpe"])
    if a.weights == "ema":
        for k, t in (ck.get("ema") or {}).items():
            if k.startswith("cpe."):
                state[k[4:]] = t.detach().cpu().to(state[k[4:]].dtype)
    enc = build_encoder(ck["cpe_config"], state).eval()
    lang = a.language or None
    phones = sorted({x for pairs in PAIRS.values() for pair in pairs for x in pair} | set(EXTRA))
    vec, unknown = {}, {}
    with torch.no_grad():
        for ph in phones:
            acc = []
            for v in CARRIERS:
                pk = enc.featurize_texts([f"{v}{ph}{v}"], [lang], device=torch.device("cpu"), unknown_language="null")
                if int(pk["lengths"][0]) != 3:
                    acc = []
                    break
                unknown[ph] = int(pk["stats"]["unknown_symbol"]) + int(pk["stats"]["atomic_unknown"])
                acc.append(enc(pk)[0, 1].float())
            if acc:
                vec[ph] = torch.stack(acc).mean(0)
    rows = score(vec, quadruples())
    rng = random.Random(a.seed)
    names = sorted(vec)
    null = score(vec, [("null", *rng.sample(names, 4)) for _ in range(a.null_draws)])
    null_cos = sorted(r["offset_cos"] for r in null)
    p95 = null_cos[int(0.95 * (len(null_cos) - 1))]
    flags = [x for x in a.flag.split(",") if x]
    seen = [r for r in rows if not set(r["quad"]) & set(flags)]
    held = [r for r in rows if set(r["quad"]) & set(flags)]
    s_all = summary(seen)
    result = {"schema": "upb-native-analogy/1", "checkpoint": str(a.checkpoint), "step": int(ck["step"]),
              "arm": ck["cpe_config"]["arm"], "weights": a.weights, "language": lang, "phones": len(vec),
              "phones_with_unknown_symbols": sorted(k for k, v in unknown.items() if v),
              "seen": s_all, "flagged": {"phones": flags, **summary(held)},
              "by_kind": {k: summary([r for r in seen if r["kind"] == k]) for k in PAIRS},
              "null": {**summary(null), "offset_cos_p95": p95},
              "verdict": "PRESENT" if s_all.get("n") and s_all["top1"] >= 0.5 and s_all["offset_cos"] > p95 else "ABSENT",
              "flagged_rows": held, "rows": seen}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("arm", "step", "phones", "seen", "flagged", "null", "verdict")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

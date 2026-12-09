#!/usr/bin/env python3
"""Gradient anatomy of donor admission on a UPB-native parent (diagnostic, no training, nothing is saved but JSON).

Question (recovered proposals: gradient-conflict analysis / selective optimisation, 2026-12-09): where in the
backbone does the donor want to change the parent, and does that change oppose what the replay rows want?
The acquisition arms use an a-priori trainable scope (layers 0-3, 8-15); this measures whether the data agree.

For N draws, four gradients of the acquisition loss (same loss as `acquire.py`, no dropout) are taken at the
parent's weights: two independent donor batches and two independent replay batches. Per parameter group:

  cos_dr        cosine between the MEAN donor and the MEAN replay gradient (the direction SGD would follow)
  cos_dr_batch  mean per-draw cosine donor vs replay, with a normal 95 % interval over draws
  cos_dd, cos_rr  per-draw cosine between two batches of the SAME task: the noise reference. A donor-replay
                cosine is read against these, never alone (independent mini-batch gradients are nearly
                orthogonal in a 10M-parameter layer whatever the task).
  donor_share   share of the mean donor gradient energy in this layer (over the 24 transformer layers)
  donor_snr     |mean donor gradient|^2 / mean |batch gradient|^2: how consistent the donor signal is

Decision rule, fixed here before any measurement:
  data scope  = the K transformer layers with the largest donor_share (K = size of the a-priori scope);
  SCOPE_DIFFERS when the data scope and the a-priori scope differ in at least 3 layers -> the matched arm A6
                (same recipe as A2K, data scope) is worth running; otherwise SCOPE_CONFIRMED and A6 is skipped;
  CONFLICT    when at least 3 layers have cos_dr < -0.10 with |cos_dr| above twice the same-task noise
                (mean |cos_dd|, |cos_rr| of that layer) -> a projection arm is justified; otherwise NO_CONFLICT
                and projection would be idle (as the 2026-12-05 smoke on the earlier backbone found).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import schema_v3 as v3  # noqa: E402
from upbn import train as T  # noqa: E402
from upbn.encoder import build_encoder  # noqa: E402


def parse_layers(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def decide(layers: dict[int, dict], prior: list[int]) -> dict:
    """Pure decision over the per-layer statistics (unit-tested without torch)."""
    k = len(prior)
    ranked = sorted(layers, key=lambda i: -layers[i]["donor_share"])
    data_scope = sorted(ranked[:k])
    differ = len(set(data_scope) - set(prior))
    conflict = sorted(i for i, s in layers.items()
                      if s["cos_dr"] < -0.10 and abs(s["cos_dr"]) > 2 * max(abs(s["cos_dd"]), abs(s["cos_rr"])))
    return {"prior_scope": sorted(prior), "data_scope": data_scope, "layers_differing": differ,
            "scope": "SCOPE_DIFFERS" if differ >= 3 else "SCOPE_CONFIRMED",
            "conflict_layers": conflict, "conflict": "CONFLICT" if len(conflict) >= 3 else "NO_CONFLICT",
            "data_scope_spec": ",".join(str(i) for i in data_scope)}


def group_of(name: str) -> str:
    if name.startswith("flow_lm.transformer.layers."):
        return "layer_%02d" % int(name.split(".")[3])
    for key in ("flow_lm.flow_net", "flow_lm.out_eos", "flow_lm.input_linear", "flow_lm.speaker_proj_weight"):
        if name.startswith(key):
            return key.split(".", 1)[1]
    return "other_backbone"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--parent-weights", choices=("raw", "ema"), default="raw")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--donor-manifest", type=Path, required=True)
    p.add_argument("--donor-language", required=True)
    p.add_argument("--init-language-from", default="")
    p.add_argument("--replay-manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior-layers", default="0-3,8-15")
    p.add_argument("--draws", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rows", type=int, default=400, help="rows cached per side")
    p.add_argument("--flow-batch-multiplier", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "results.json").exists():
        raise SystemExit(f"refusing to overwrite {a.out / 'results.json'}")
    device = torch.device(a.device)
    random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    sys.path.insert(0, str(T.CPE_ROOT / "bin")); sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest

    ck = torch.load(a.parent, map_location="cpu", weights_only=False)
    if ck.get("schema") != T.CHECKPOINT_SCHEMA:
        raise SystemExit(f"{a.parent} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
    model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
    if a.parent_weights == "ema":
        for k, t in ck["ema"].items():
            group, name = k.split(".", 1)
            tgt = model_state if group == "model" else cpe_state
            tgt[name] = t.detach().cpu().to(tgt[name].dtype)
    model.load_state_dict(model_state, strict=True)
    enc = build_encoder(ck["cpe_config"], cpe_state).to(device)
    replay_langs = set(enc.cfg.languages)          # the parent's own languages, read before the donor is added
    parent_info = {"path": str(a.parent), "sha256": T.sha256(a.parent), "step": int(ck["step"]),
                   "weights": a.parent_weights, "arm": ck["cpe_config"]["arm"]}
    del ck

    key = lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest()  # noqa: E731
    donor_raw = sorted((r for r in read_manifest(a.donor_manifest, 0, []) if str(r.get("language")) == a.donor_language),
                       key=key)[:a.rows]
    replay_raw = sorted(T.filtered(read_manifest(a.replay_manifest, 0, []), replay_langs), key=key)[:a.rows]
    donor_raw, _ = assign_independent_prompts(donor_raw, donor_raw, a.seed)
    replay_raw, _ = assign_independent_prompts(replay_raw, replay_raw, a.seed + 2)
    init = [x.strip() for x in a.init_language_from.split(",") if x.strip()]
    enc.add_language(a.donor_language, init_from=init or None,
                     profile=v3.profile_from_rows(a.donor_language, [r["ipa"] for r in donor_raw]))

    from pocket_tts.data.audio_utils import convert_audio
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer, convert_audio=convert_audio,
                    device=device, max_s=a.max_seconds, prompt_s=a.prompt_seconds)
    donor, _ = cache(donor_raw)
    replay, _ = cache(replay_raw)
    for it in donor + replay:
        pk = enc.featurize_texts([it["ipa"]], [it.get("language")], device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        it["pack"] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}

    for q in mimi.parameters():
        q.requires_grad_(False)
    for q in model.parameters():
        q.requires_grad_(True)
    model.flow_lm.conditioner.embed.weight.requires_grad_(False)
    names, params, groups = [], [], []
    for n, q in model.named_parameters():
        if q.requires_grad:
            names.append(n); params.append(q); groups.append(group_of(n))
    for n, q in enc.named_parameters():
        names.append("cpe." + n); params.append(q); groups.append("upb_encoder")
    gnames = sorted(set(groups))
    gi = [gnames.index(g) for g in groups]
    model.train(); enc.train()

    def grad(rows):
        loss, _ = T.native_loss(model, enc, T.collate(rows, device), text_dropout=0.0, voice_dropout=0.0,
                                fbm=a.flow_batch_multiplier, eos_weight=0.1)
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        return [g.detach().float() if g is not None else None for g in gs], float(loss.detach())

    def per_group(x, y):
        out = torch.zeros(len(gnames), dtype=torch.float64)
        for i, (u, v) in enumerate(zip(x, y)):
            if u is not None and v is not None:
                out[gi[i]] += float((u * v).sum())
        return out

    def cos(xy, xx, yy):
        return xy / (xx.sqrt() * yy.sqrt()).clamp_min(1e-30)

    mean_d = [torch.zeros_like(q, dtype=torch.float32) for q in params]
    mean_r = [torch.zeros_like(q, dtype=torch.float32) for q in params]
    acc = {k: [] for k in ("dr", "dd", "rr")}
    sq_d = torch.zeros(len(gnames), dtype=torch.float64)
    sq_r = torch.zeros(len(gnames), dtype=torch.float64)
    losses = {"donor": [], "replay": []}
    t0 = time.time()
    for _ in range(a.draws):
        d1, l1 = grad(random.sample(donor, a.batch_size))
        d2, l2 = grad(random.sample(donor, a.batch_size))
        r1, l3 = grad(random.sample(replay, a.batch_size))
        r2, l4 = grad(random.sample(replay, a.batch_size))
        losses["donor"] += [l1, l2]; losses["replay"] += [l3, l4]
        n = {k: per_group(v, v) for k, v in (("d1", d1), ("d2", d2), ("r1", r1), ("r2", r2))}
        acc["dd"].append(cos(per_group(d1, d2), n["d1"], n["d2"]))
        acc["rr"].append(cos(per_group(r1, r2), n["r1"], n["r2"]))
        acc["dr"].append((cos(per_group(d1, r1), n["d1"], n["r1"]) + cos(per_group(d2, r2), n["d2"], n["r2"])) / 2)
        sq_d += (n["d1"] + n["d2"]) / 2; sq_r += (n["r1"] + n["r2"]) / 2
        for i in range(len(params)):
            for src, dst in ((d1, mean_d), (d2, mean_d), (r1, mean_r), (r2, mean_r)):
                if src[i] is not None:
                    dst[i] += src[i] / (2 * a.draws)
        del d1, d2, r1, r2
    md, mr, mdr = per_group(mean_d, mean_d), per_group(mean_r, mean_r), per_group(mean_d, mean_r)
    cos_mean = cos(mdr, md, mr)
    stat = {k: torch.stack(v) for k, v in acc.items()}
    layer_ids = [i for i, g in enumerate(gnames) if g.startswith("layer_")]
    layer_energy = sum(float(md[i]) for i in layer_ids)
    table = {}
    for i, g in enumerate(gnames):
        ci = 1.96 * float(stat["dr"][:, i].std()) / math.sqrt(a.draws)
        table[g] = {"cos_dr": float(cos_mean[i]), "cos_dr_batch": float(stat["dr"][:, i].mean()), "cos_dr_batch_ci95": ci,
                    "cos_dd": float(stat["dd"][:, i].mean()), "cos_rr": float(stat["rr"][:, i].mean()),
                    "donor_mean_grad_norm": math.sqrt(float(md[i])), "replay_mean_grad_norm": math.sqrt(float(mr[i])),
                    "donor_share": (float(md[i]) / layer_energy) if i in layer_ids else None,
                    "donor_snr": float(md[i]) / max(float(sq_d[i]) / a.draws, 1e-30),
                    "replay_snr": float(mr[i]) / max(float(sq_r[i]) / a.draws, 1e-30)}
    layers = {int(g[6:]): table[g] for g in gnames if g.startswith("layer_")}
    result = {"schema": "upb-native-grad-conflict/1", "status": "COMPLETE", "parent": parent_info,
              "decision": decide(layers, parse_layers(a.prior_layers)), "groups": table,
              "config": {"draws": a.draws, "batch_size": a.batch_size, "donor_rows": len(donor), "replay_rows": len(replay),
                         "flow_batch_multiplier": a.flow_batch_multiplier, "seed": a.seed,
                         "donor_language": a.donor_language, "replay_languages": sorted(replay_langs)},
              "mean_loss": {k: sum(v) / len(v) for k, v in losses.items()}, "elapsed_s": time.time() - t0,
              "sources": {n: T.sha256(HERE / n) for n in ("grad_conflict.py", "train.py", "encoder.py")}}
    (a.out / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"status": "COMPLETE", "decision": result["decision"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

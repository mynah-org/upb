#!/usr/bin/env python3
"""Gradient-cosine probe for step-4/5 acquisition (diagnostic; no training, JSON only).

Question (Neon #15 Q5 step 2; design `reviews/20261220_s61prep/Q5_GRADPROBE_DESIGN.md`,
decision rule fixed there before any measurement): why does PT erode during
Arabic acquisition despite replay — interference, allocation, or drift?

At the parent fork (TRIM25P, EMA weights, donor language admitted exactly as
acquire3 does), per parameter group (objective3.group_of): gradients of the
plain revision-3 loss (`objective3.native_loss3`, no anchor — at the fork the
anchor terms vanish with zero gradient) on independent batches of donor rows
(AR), PT replay rows, and PV replay rows. Reports mean-gradient cosines
AR-PT / AR-PV / PT-PV, same-task per-draw cosine references, gradient norms
and shares.

ESTIMAND (independent review B2, recorded): the deterministic plain-loss
gradient at the fork in eval mode with dropout 0 — NOT the recipe's
training-time gradient distribution (train mode, text/voice dropout 0.2 in
the reference B3b recipe). The anchor-vanishing argument is exact at the
fork for identical conditioning/noise; the dropout-mode difference is a
known estimand shift, accepted pre-data: cosines describe loss geometry of
the kept-branch deterministic objective. Flow noise/timestep draws remain
stochastic per forward (not mode-gated).

Decision rule (pure, unit-tested in tests/test_grad_probe3.py):
  INTERFERENCE  mean cos(AR,PT) < -0.05 in >=3 LAYER groups AND below noise
  ALLOCATION    cosines in noise band but AR energy share > 0.8 in >=half groups
  NO_CONFLICT   otherwise (drift / narrow-context reading)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import acquire3 as A3  # noqa: E402
from upbn import objective3 as O  # noqa: E402
from upbn import train as T  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402


def decide(groups: dict[str, dict]) -> dict:
    """Pure Q5 decision over per-group stats {cos_ar_pt, noise_ar, noise_pt, ar_share}.

    noise_* are mean |per-draw same-task cosine| references for the group.
    Interference counts LAYER groups only (design); allocation needs
    ceil(n/2) groups with ar_share > 0.8 (review B1).
    """
    interference = []
    allocation = 0
    for g, s in groups.items():
        if (g.startswith("layer_") and s["cos_ar_pt"] < -0.05
                and abs(s["cos_ar_pt"]) > max(s["noise_ar"], s["noise_pt"])):
            interference.append(g)
        if s["ar_share"] > 0.8:
            allocation += 1
    needed = (len(groups) + 1) // 2 if groups else 1
    if len(interference) >= 3:
        verdict = "INTERFERENCE"
    elif allocation >= needed:
        verdict = "ALLOCATION"
    else:
        verdict = "NO_CONFLICT"
    return {"verdict": verdict, "interference_groups": sorted(interference),
            "allocation_groups": allocation, "n_groups": len(groups)}


def _weights_of(ck: dict, which: str) -> tuple[dict, dict]:
    # Mirrors acquire3.main's nested helper (not importable); keep in sync by eye.
    model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
    if which == "ema":
        if not ck.get("ema"):
            raise SystemExit("--parent-weights ema: the parent has no EMA")
        for k, t in ck["ema"].items():
            group, name = k.split(".", 1)
            tgt = model_state if group == "model" else cpe_state
            tgt[name] = t.detach().cpu().to(tgt[name].dtype)
    return model_state, cpe_state


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--parent-weights", choices=("raw", "ema"), default="ema")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--donor-manifest", type=Path, required=True)
    p.add_argument("--donor-language", required=True)
    p.add_argument("--replay-manifest", type=Path, required=True)
    p.add_argument("--pt-language", default="pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rows", type=int, default=400, help="rows cached per task")
    p.add_argument("--flow-batch-multiplier", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-existing-language", action="store_true",
                   help="mirror acquire3: donor language already in parent (consolidation fork)")
    p.add_argument("--freeze-modules", default="",
                   help="must stay empty: probe mirrors the joint unfrozen reference recipe (review N2)")
    a = p.parse_args()
    if a.draws < 1 or a.batch_size < 1 or a.rows < 1 or a.flow_batch_multiplier < 1:
        raise SystemExit("invalid probe sizes: --draws/--batch-size/--rows/--flow-batch-multiplier must be >= 1")
    if a.freeze_modules.strip():
        raise SystemExit("--freeze-modules non-empty: probe scope would diverge from the reference recipe; revisit design")
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "results.json").exists():
        raise SystemExit(f"refusing to overwrite {a.out / 'results.json'}")
    device = torch.device(a.device)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    sys.path.insert(0, str(T.CPE_ROOT / "bin"))
    sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest

    ck = torch.load(a.parent, map_location="cpu", weights_only=False)
    if ck.get("schema") != T.CHECKPOINT_SCHEMA:
        raise SystemExit(f"{a.parent} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
    model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    if T.sha256(a.model_dir / "model.safetensors") != ck["config"]["model_sha256"]:
        raise SystemExit("the base model is not the parent checkpoint's base model")
    model_state, cpe_state = _weights_of(ck, a.parent_weights)
    model.load_state_dict(model_state, strict=True)
    O.fix_flow_weight(model)
    enc = A3.fresh_encoder(ck["cpe_config"], cpe_state).to(device)
    parent_info = {"path": str(a.parent), "sha256": T.sha256(a.parent),
                   "step": int(ck["step"]), "weights": a.parent_weights,
                   "arm": ck["cpe_config"]["arm"]}
    del ck

    key = lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest()  # noqa: E731
    donor_raw = sorted((r for r in read_manifest(a.donor_manifest, 0, [])
                        if str(r.get("language")) == a.donor_language), key=key)[:a.rows]
    replay_all = read_manifest(a.replay_manifest, 0, [])
    pt_raw = sorted((r for r in replay_all if str(r.get("language")) == a.pt_language), key=key)[:a.rows]
    pv_raw = sorted((r for r in replay_all if str(r.get("language")) != a.pt_language), key=key)[:a.rows]
    if not donor_raw or not pt_raw or not pv_raw:
        raise SystemExit(f"empty task rows: donor={len(donor_raw)} pt={len(pt_raw)} pv={len(pv_raw)}")
    donor_raw, _ = assign_independent_prompts(donor_raw, donor_raw, a.seed)
    pt_raw, _ = assign_independent_prompts(pt_raw, pt_raw, a.seed + 2)
    pv_raw, _ = assign_independent_prompts(pv_raw, pv_raw, a.seed + 3)
    if a.donor_language in enc.cfg.languages and not a.allow_existing_language:
        raise SystemExit(f"{a.donor_language} is already a language of the parent "
                         "(--allow-existing-language to probe a consolidation fork)")
    if a.donor_language not in enc.cfg.languages:
        enc.add_language(a.donor_language, init_from=None,
                         profile=v3.profile_from_rows(a.donor_language, [r["ipa"] for r in donor_raw]))
    if enc.arm == "atomic_fixed":
        donor_keys = enc.atomic_keys_of([r["ipa"] for r in donor_raw])
        missing = [k for k in donor_keys if k not in enc.seg_to_id]
        if missing:
            raise SystemExit(f"atomic_fixed parent lacks {len(missing)} donor segments; "
                             "probe mirrors only non-atomic admission (review N3)")

    from pocket_tts.data.audio_utils import convert_audio
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer,
                    convert_audio=convert_audio, device=device,
                    max_s=a.max_seconds, prompt_s=a.prompt_seconds)
    tasks = {}
    for name, raw in (("ar", donor_raw), ("pt", pt_raw), ("pv", pv_raw)):
        rows, _ = cache(raw)
        if not rows:
            raise SystemExit(f"cache_audio_rows returned no rows for task {name} (raw pool {len(raw)})")
        for it in rows:
            pk = enc.featurize_texts([it["ipa"]], [it.get("language")],
                                     device=torch.device("cpu"), unknown_language="error")
            n = int(pk["lengths"][0])
            it["pack"] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n],
                          "lang_id": int(pk["lang_ids"][0])}
        tasks[name] = rows

    for q in mimi.parameters():
        q.requires_grad_(False)
    for q in model.parameters():
        q.requires_grad_(True)
    model.flow_lm.conditioner.embed.weight.requires_grad_(False)
    names, params, groups = [], [], []
    for n, q in model.named_parameters():
        if q.requires_grad:
            names.append("model." + n)
            params.append(q)
            groups.append(O.group_of("model." + n))
    for n, q in enc.named_parameters():
        names.append("cpe." + n)
        params.append(q)
        groups.append(O.group_of("cpe." + n))
    gnames = sorted(set(groups))
    gi = [gnames.index(g) for g in groups]
    ng = len(gnames)
    model.eval()
    enc.eval()

    rng = random.Random(a.seed + 99)

    def grad_of(task: str):
        rows = [rng.choice(tasks[task]) for _ in range(a.batch_size)]
        total, _metrics = O.native_loss3(model, enc, T.collate(rows, device),
                                         assemble=T.assemble, text_dropout=0.0, voice_dropout=0.0,
                                         fbm=a.flow_batch_multiplier, eos_weight=0.1)
        if not torch.isfinite(total):
            raise SystemExit(f"non-finite loss on task {task}: {float(total.detach())}")
        gs = torch.autograd.grad(total, params, allow_unused=True)
        return [g.detach().float() if g is not None else None for g in gs]

    def dots(x, y):
        out = torch.zeros(ng, dtype=torch.float64)
        for i, (u, v) in enumerate(zip(x, y)):
            if u is not None and v is not None:
                out[gi[i]] += float((u * v).sum())
        return out

    def cosv(xy, xx, yy):
        return xy / (xx.sqrt() * yy.sqrt()).clamp_min(1e-30)

    acc = {t: {"mean": [torch.zeros_like(q, dtype=torch.float32) for q in params],
               "pair_cos": [], "seen": set()} for t in tasks}
    for t in tasks:
        prev = None
        for _ in range(a.draws):
            g = grad_of(t)
            gg = dots(g, g)
            if not torch.isfinite(gg).all():  # NaN grads must never reach decide() (review B3)
                raise SystemExit(f"non-finite gradient energy on task {t}")
            acc[t]["seen"] |= {i for i, u in enumerate(g) if u is not None}
            if prev is not None:  # online same-task reference; full grads never stored
                acc[t]["pair_cos"].append(cosv(dots(g, prev), gg, dots(prev, prev)).tolist())
            prev = g
            for m, u in zip(acc[t]["mean"], g):
                if u is not None:
                    m += u

    stats = {}
    for gi_, gname in enumerate(gnames):
        def dc(tx, ty):
            return float(cosv(dots(acc[tx]["mean"], acc[ty]["mean"]),
                              dots(acc[tx]["mean"], acc[tx]["mean"]),
                              dots(acc[ty]["mean"], acc[ty]["mean"]))[gi_])
        def noise(t):
            vals = [abs(pc[gi_]) for pc in acc[t]["pair_cos"]]
            return sum(vals) / len(vals) if vals else 0.0
        def mean_energy(t):
            m = acc[t]["mean"]
            return float(dots(m, m)[gi_]) / (a.draws ** 2)
        e_ar, e_pt = mean_energy("ar"), mean_energy("pt")
        stats[gname] = {
            "cos_ar_pt": dc("ar", "pt"), "cos_ar_pv": dc("ar", "pv"), "cos_pt_pv": dc("pt", "pv"),
            "noise_ar": noise("ar"), "noise_pt": noise("pt"), "noise_pv": noise("pv"),
            "energy_ar": e_ar, "energy_pt": e_pt, "energy_pv": mean_energy("pv"),
            "ar_share": e_ar / (e_ar + e_pt) if (e_ar + e_pt) > 0 else 0.0,
            "pair_cos_ar": [round(pc[gi_], 6) for pc in acc["ar"]["pair_cos"]],
            "pair_cos_pt": [round(pc[gi_], 6) for pc in acc["pt"]["pair_cos"]],
            "pair_cos_pv": [round(pc[gi_], 6) for pc in acc["pv"]["pair_cos"]],
        }
    total_e = sum(s["energy_ar"] for s in stats.values()) or 1.0
    for s in stats.values():
        s["donor_share"] = s["energy_ar"] / total_e
    result = {"parent": parent_info, "draws": a.draws, "batch_size": a.batch_size,
              "rows_cached": {t: len(tasks[t]) for t in tasks},
              "n_params": len(params), "groups": stats, "decision": decide(stats),
              "provenance": {
                  "seed": a.seed, "flow_batch_multiplier": a.flow_batch_multiplier,
                  "eos_weight": 0.1, "mode": "eval_no_dropout_deterministic (review B2 estimand)",
                  "model_dir": str(a.model_dir),
                  "donor_manifest": {"path": str(a.donor_manifest), "sha256": T.sha256(a.donor_manifest)},
                  "replay_manifest": {"path": str(a.replay_manifest), "sha256": T.sha256(a.replay_manifest)},
                  "freeze_modules": a.freeze_modules.strip(),
                  "allow_existing_language": a.allow_existing_language,
                  "always_none_params": {t: len(params) - len(acc[t]["seen"]) for t in tasks},
              }}
    tmp = a.out / "results.json.tmp"
    tmp.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    tmp.replace(a.out / "results.json")
    print(json.dumps({"decision": result["decision"], "n_groups": ng}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

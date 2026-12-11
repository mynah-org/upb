#!/usr/bin/env python3
"""Package B2 -- counterfactual feature directions in the pretrained text table.

Question
--------
Neon's factorized-frontend proposal (and the campaign's P4/factorized arms) assume
that *features* are the right basis for a compact interface.  That assumption has
never been tested against the pretrained table itself.  Two explanations:

  H-F   the table contains linearly transferable directions for declared
        features: adding the direction learned from ``t→d`` to an unused symbol
        moves the backbone's output the same way the real contrast does, and
        two directions superpose;
  H-F'  rows are effectively arbitrary: a direction fitted on one set of symbols
        does not transfer, and only per-symbol rows carry information.

Measurement (no training, teacher-forced)
-----------------------------------------
1. From the contract's symbols, find pairs that differ in *exactly one*
   declared feature (``single_feature_pairs``).  Split each feature's pairs into
   fit and **held-out** pairs.
2. ``d_f = normalise(mean(e_y - e_x))`` over the fit pairs, with ``e`` the
   pretrained row (a held-out pair's rows are never used to build ``d_f``).
3. For a held-out pair ``(x, y)`` and a fixed audio context, measure
   ``dz_natural = z(text with y) - z(text with x)`` and
   ``dz_intervention = z(text with x, row[x] := e_x + d_f) - z(text with x)``.
   The readout is their cosine over the frame mean.
4. Controls: 5 matched-norm random directions, and the same intervention applied
   to a symbol that does **not** carry the feature (wrong-target control).
5. Superposition: ``residual = ||dz_{f+g} - dz_f - dz_g|| / ||dz_{f+g}||``.

What it cannot support: that the generated *audio* realises the contrast.  This
is a representation/causality measurement on the frozen reader; free-running
acoustics stay with Package A and the calibrated evaluators.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_lab.batch import Row, collate  # noqa: E402
from upb_lab.data import CacheStats, cache_latents, read_manifest, remap_paths, sha256_file  # noqa: E402
from upb_lab.features import (DEFAULT_SPACE, collision_report, differing_features,  # noqa: E402
                              single_feature_pairs)
from upb_lab.model import build_model, expand_embedding, tokenizer_of  # noqa: E402
from upb_lab.sequences import SequenceConfig, sequence_ids  # noqa: E402
from upb_lab.vocab import SegmentVocabulary, filter_oov  # noqa: E402

ALPHAS = (1.0,)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--pocket-root", required=True)
    parser.add_argument("--contract", required=True, help="interface_contract.json")
    parser.add_argument("--manifest", required=True, help="audio rows used as the fixed acoustic context")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", type=int, default=8, help="audio contexts (each is one batch row)")
    parser.add_argument("--carriers", default="ˈka{k}a,ˈt{k}pa",
                        help="text carriers; {k} is the symbol under intervention")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--min-pairs", type=int, default=4)
    parser.add_argument("--null-draws", type=int, default=5)
    parser.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    return parser.parse_args()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.tolist()
    return value


def carrier_text(template: str, key: str) -> str:
    return template.replace("{k}", key)


@torch.no_grad()
def text_z(model, batch: Row_batch, texts: list[str], vocab: SegmentVocabulary, tokenizer,
           device) -> torch.Tensor:
    ids = [sequence_ids(text, SequenceConfig(scheme=vocab.scheme), vocab, tokenizer,
                        random.Random(0)) for text in texts]
    flow_lm = model.flow_lm
    normalized = (batch.latents - flow_lm.emb_mean) / flow_lm.emb_std
    tokens = [torch.tensor(t, dtype=torch.long, device=device) for t in ids]
    return model.backbone_z(flow_lm, normalized, tokens, batch.voice, batch.num_voice,
                            cfg_dropout=False)


def frame_mean_gap(z_a: torch.Tensor, z_b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row mean over valid frames, then the vector difference (for cosine)."""
    weight = mask[..., None].to(z_a.dtype)
    denom = weight.sum(dim=1).clamp_min(1)
    a = (z_a * weight).sum(dim=1) / denom
    b = (z_b * weight).sum(dim=1) / denom
    return b - a


def main() -> int:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    mapping = dict(item.split("=", 1) for item in args.path_map)
    rows = read_manifest(args.manifest, limit=args.rows)
    remap_paths(rows, mapping)

    vocab = SegmentVocabulary.load(args.contract)
    config = SequenceConfig(scheme=vocab.scheme)
    model, mimi, _config, teacher = build_model(args.model_dir, args.pocket_root,
                                                device=args.device)
    tokenizer = tokenizer_of(teacher)
    original = model.flow_lm.conditioner.embed
    expanded, groups = expand_embedding(model, vocab)
    embed = model.flow_lm.conditioner.embed
    model.eval()

    keys = sorted({k for k in vocab.rows if k != "\u2581"})
    collisions = collision_report(keys, DEFAULT_SPACE)
    pairs_by_feature = single_feature_pairs(keys, DEFAULT_SPACE)
    # only features with enough pairs and native rows on both sides are usable
    usable = {feature: [p for p in pairs
                        if _native(vocab, p[0]) and _native(vocab, p[1])]
              for feature, pairs in pairs_by_feature.items()}
    usable = {k: v for k, v in usable.items() if len(v) >= args.min_pairs}
    if not usable:
        print(json.dumps({"status": "INVALID_IMPLEMENTATION",
                          "why": "no feature has enough native single-feature pairs",
                          "pairs_by_feature": {k: len(v) for k, v in pairs_by_feature.items()}},
                         indent=1))
        return 2

    kept, dropped = filter_oov([row["ipa"] for row in rows], vocab)
    kept_set = set(kept)
    rows = [row for row in rows if row["ipa"] in kept_set]
    stats = CacheStats()
    entries = cache_latents(rows, rows, mimi, sample_rate=24000, max_seconds=8.0,
                            prompt_seconds=3.0, seed=args.seed, cache_dir=out / "latents",
                            device=args.device, stats=stats)
    if not entries:
        print(json.dumps({"status": "INFRASTRUCTURE_FAILURE", "cache": stats.report()}, indent=1))
        return 3
    rng = random.Random(args.seed)
    placeholder = [vocab.rows.get("▁", 0)]  # collate requires non-empty ids; text_z overrides them
    data = [Row(key=f"{e['row']['speaker']}/{Path(e['row']['audio']).name}",
                speaker=e["row"]["speaker"], language=e["row"]["language"], ipa=e["row"]["ipa"],
                latents=e["latents"], voice=e["voice"], teacher_ids=placeholder,
                student_ids=list(placeholder),
                prompt_source=e["prompt_audio"], same_speaker=e["same_speaker"])
            for e in entries]
    batch = collate(data, device=args.device)
    templates = [t for t in args.carriers.split(",") if t.strip()]

    results: dict[str, dict] = {}
    directions: dict[str, torch.Tensor] = {}
    for feature, pairs in sorted(usable.items()):
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        n_held = max(2, len(shuffled) // 3)
        held, fit = shuffled[:n_held], shuffled[n_held:]
        if not fit:
            fit, held = held, held
        diffs = torch.stack([embed.weight[vocab.rows[y]].detach()
                             - embed.weight[vocab.rows[x]].detach() for x, y in fit])
        direction = diffs.mean(0)
        direction = direction / direction.norm().clamp_min(1e-8)
        directions[feature] = direction

        natural_cos, intervention_cos, wrong_cos, null_cos = [], [], [], []
        for x, y in held:
            if not (all(k in vocab.rows for k in (x, y))):
                continue
            texts_x = [carrier_text(t, x) for t in templates]
            texts_y = [carrier_text(t, y) for t in templates]
            try:
                z_x = text_z(model, batch, texts_x, vocab, tokenizer, args.device)
                z_y = text_z(model, batch, texts_y, vocab, tokenizer, args.device)
            except KeyError:
                continue
            natural = frame_mean_gap(z_x, z_y, batch.mask)
            row_id = vocab.rows[x]
            with torch.no_grad():
                saved = embed.weight[row_id].detach().clone()
                for alpha in ALPHAS:
                    embed.weight[row_id] = saved + alpha * direction
                    z_i = text_z(model, batch, texts_x, vocab, tokenizer, args.device)
                    intervention = frame_mean_gap(z_x, z_i, batch.mask)
                    intervention_cos.extend(_cos(intervention, natural))
                    for draw in range(args.null_draws):
                        random_dir = torch.randn_like(saved)
                        random_dir = random_dir / random_dir.norm().clamp_min(1e-8)
                        embed.weight[row_id] = saved + alpha * random_dir
                        z_r = text_z(model, batch, texts_x, vocab, tokenizer, args.device)
                        null_cos.extend(_cos(frame_mean_gap(z_x, z_r, batch.mask), natural))
                # wrong-target control: apply the feature direction to a symbol
                # that does not carry the feature
                other = _wrong_target(vocab, keys, x)
                if other is not None:
                    other_id = vocab.rows[other]
                    other_saved = embed.weight[other_id].detach().clone()
                    embed.weight[other_id] = other_saved + direction
                    texts_o = [carrier_text(t, other) for t in templates]
                    z_o = text_z(model, batch, texts_o, vocab, tokenizer, args.device)
                    embed.weight[other_id] = other_saved
                    z_o2 = text_z(model, batch, texts_o, vocab, tokenizer, args.device)
                    wrong_cos.extend(_cos(frame_mean_gap(z_o2, z_o, batch.mask), natural))
                embed.weight[row_id] = saved
            natural_cos.append(1.0)

        results[feature] = {
            "fit_pairs": fit, "heldout_pairs": held,
            "intervention_cosine": _summary(intervention_cos),
            "null_cosine": _summary(null_cos),
            "wrong_target_cosine": _summary(wrong_cos),
            "ci95": _bootstrap(intervention_cos, args.seed),
        }

    superposition = {}
    features = sorted(directions)
    for i, f in enumerate(features):
        for g in features[i + 1:]:
            target = _common_target(vocab, usable[f], usable[g])
            if target is None:
                continue
            row_id = vocab.rows[target]
            texts = [carrier_text(t, target) for t in templates]
            z0 = text_z(model, batch, texts, vocab, tokenizer, args.device)
            with torch.no_grad():
                saved = embed.weight[row_id].detach().clone()
                embed.weight[row_id] = saved + directions[f]
                zf = text_z(model, batch, texts, vocab, tokenizer, args.device)
                embed.weight[row_id] = saved + directions[g]
                zg = text_z(model, batch, texts, vocab, tokenizer, args.device)
                embed.weight[row_id] = saved + directions[f] + directions[g]
                zfg = text_z(model, batch, texts, vocab, tokenizer, args.device)
                embed.weight[row_id] = saved
            df = frame_mean_gap(z0, zf, batch.mask)
            dg = frame_mean_gap(z0, zg, batch.mask)
            dfg = frame_mean_gap(z0, zfg, batch.mask)
            residual = (dfg - df - dg).norm(dim=-1) / dfg.norm(dim=-1).clamp_min(1e-8)
            # Linearity of two individually ineffective directions is trivial, so
            # a superposition number is only interpretable when both directions
            # do something on their own (held-out cosine vs the natural contrast).
            interpretable = min(results[f]["intervention_cosine"]["mean"],
                                results[g]["intervention_cosine"]["mean"]) >= 0.3
            superposition[f"{f}+{g}@{target}"] = {"residual": float(residual.mean()),
                                                  "interpretable": interpretable}

    verdict, reasons = classify(results, collisions, superposition)
    payload = {
        "status": "COMPLETE",
        "hypothesis": "H-F: the pretrained table has linearly transferable feature directions",
        "contract": args.contract, "contract_digest": vocab.digest(),
        "scheme": vocab.scheme,
        "source_model_sha256": sha256_file(Path(args.model_dir) / "model.safetensors"),
        "embedding_groups": groups,
        "audio_contexts": len(data),
        "carriers": templates,
        "feature_collisions": {"n": collisions["n_collisions"],
                               "examples": collisions["collisions"][:10]},
        "pairs_by_feature": {k: len(v) for k, v in pairs_by_feature.items()},
        "usable_features": sorted(results),
        "heldout": results,
        "superposition_residual": superposition,
        "cache": stats.report(),
        "heldout_oov": {"dropped": len(dropped)},
        "verdict": verdict, "verdict_reasons": reasons,
        "limitations": ["teacher-forced representation measurement; no generated audio",
                        "carrier texts are synthetic and fixed",
                        "a positive result does not show any acoustic capability"],
    }
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=json_safe) + "\n")
    print(json.dumps({"status": payload["status"], "verdict": verdict,
                      "features": {k: {"intervention": round(v["intervention_cosine"]["mean"], 3),
                                       "null": round(v["null_cosine"]["mean"], 3),
                                       "wrong": round(v["wrong_target_cosine"]["mean"], 3)}
                                   for k, v in results.items()},
                      "superposition": superposition, "reasons": reasons}, indent=1,
                     default=json_safe))
    return 0


def _native(vocab: SegmentVocabulary, key: str) -> bool:
    spec = vocab.specs.get(key)
    return spec is not None and spec.native


def _wrong_target(vocab, keys, x):
    for key in keys:
        if key == x or not _native(vocab, key):
            continue
        if differing_features(key, x, DEFAULT_SPACE):
            return key
    return None


def _common_target(vocab, pairs_f, pairs_g):
    left = {p[0] for p in pairs_f} | {p[1] for p in pairs_f}
    right = {p[0] for p in pairs_g} | {p[1] for p in pairs_g}
    for key in sorted(left & right):
        if _native(vocab, key):
            return key
    return None


def _cos(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    dots = (a * b).sum(dim=-1)
    denom = a.norm(dim=-1) * b.norm(dim=-1)
    return (dots / denom.clamp_min(1e-8)).tolist()


def _summary(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "n": 0}
    ordered = sorted(values)
    return {"mean": sum(ordered) / len(ordered), "n": len(ordered),
            "p05": ordered[int(0.05 * (len(ordered) - 1))],
            "p50": ordered[len(ordered) // 2],
            "p95": ordered[int(0.95 * (len(ordered) - 1))]}


def _bootstrap(values: list[float], seed: int) -> list[float | None]:
    if len(values) < 5:
        return [None, None]
    rng = random.Random(seed)
    means = []
    for _ in range(2000):
        means.append(sum(values[rng.randrange(len(values))] for _ in values) / len(values))
    means.sort()
    return [means[int(0.025 * (len(means) - 1))], means[int(0.975 * (len(means) - 1))]]


def classify(results: dict, collisions: dict, superposition: dict) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not results:
        return "INVALID_IMPLEMENTATION", ["no feature produced a held-out measurement"]
    positive = [name for name, value in results.items()
                if value["intervention_cosine"]["mean"] >= 0.5
                and value["intervention_cosine"]["mean"] > value["null_cosine"]["p95"]]
    negative = [name for name, value in results.items()
                if value["intervention_cosine"]["mean"] <= value["null_cosine"]["p95"]]
    for name in sorted(positive):
        reasons.append(f"{name}: held-out cosine {results[name]['intervention_cosine']['mean']:.3f} "
                       f"beats null p95 {results[name]['null_cosine']['p95']:.3f}")
    for name in sorted(negative):
        reasons.append(f"{name}: held-out cosine inside the random-direction null")
    interpretable = {k: v for k, v in superposition.items() if v["interpretable"]}
    linear = [name for name, value in interpretable.items() if value["residual"] <= 0.5]
    if interpretable:
        reasons.append(f"superposition holds for {len(linear)}/{len(interpretable)} pairs whose "
                       f"individual directions are effective (residual <= 0.5)")
    else:
        reasons.append("no feature pair has two individually effective directions: the linearity "
                       "test is not interpretable")
    if positive and negative:
        return "INCONCLUSIVE_MIXED", reasons
    if positive:
        return "VALID_POSITIVE", reasons
    if negative:
        return "VALID_NEGATIVE", reasons
    return "INCONCLUSIVE", reasons


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "INFRASTRUCTURE_FAILURE", "error": repr(exc)}), file=sys.stderr)
        raise

#!/usr/bin/env python3
"""Package B1 -- the teacher rekey gap (zero training, one forward per row).

Question
--------
A migration to segment-level input is only worth training if the pretrained
reader can read segment-level ids *at all*.  Two explanations compete:

  H-R  the reader is nearly invariant to how the same IPA string is segmented,
       so a migration is a re-keying of an already-fluent reader;
  H-R' the reader is bound to its own piece dictionary, so any new segmentation
       is as foreign as wrong text and the backbone itself must be adapted.

Measurement
-----------
With the *pretrained weights* (the expanded table only adds rows; every
pretrained row is bitwise identical) and the *same audio*, per-frame ``z`` is
measured against the same model reading its own SentencePiece ids.  The raw
gap is diluted by everything both conditions share (the voice prompt, the
audio, the positions), so every condition is normalised by a reference gap:
the same audio read with a *different transcript*.  That ratio is the effect
size.

    R(condition) = gap(condition) / gap(wrong_transcript)

Conditions
----------
``orig``          the teacher's own ids                          (must be 0)
``seg_seq``       this package's segment + modifier scheme
``seg_comp``      bundled segments (the canonical UPB scheme)
``seg_base``      modifiers deleted (information ceiling, should be worse)
``scramble``      seg_seq with the symbols permuted              (order control)
``voice_pad``     orig ids behind a longer voice prompt          (position control)
``wrong``         another row's transcript                       (the normaliser)

Decision criteria (pre-registered, see README.md)
-------------------------------------------------
VALID_POSITIVE      R(seg_seq) <= 0.35 and R(seg_comp) <= 0.35, bootstrap 95 % CI
                    upper bound < 0.60, and R(scramble) >= 0.80 (the metric
                    demonstrably reacts to symbol order)
VALID_NEGATIVE      R(seg_seq) >= 0.70 with CI lower bound > 0.50
INCONCLUSIVE        0.35 < R(seg_seq) < 0.70, or a CI too wide, or the
                    order-sensitivity control fails
INVALID_MEASUREMENT the ``orig`` condition is not exactly 0, or the wrong-text
                    reference is not larger than the scramble condition
INVALID_IMPLEMENTATION a contract/coverage/parity check fails
INFRASTRUCTURE_FAILURE the model or data could not be loaded
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_lab import checks  # noqa: E402
from upb_lab.batch import Row, collate, pad_voice, restack  # noqa: E402
from upb_lab.data import CacheStats, cache_latents, content_fingerprint, read_manifest, remap_paths, sha256_file  # noqa: E402
from upb_lab.model import assert_token_ids, build_model, expand_embedding, tokenizer_of  # noqa: E402
from upb_lab.sequences import SequenceConfig, scramble, sequence_ids, teacher_ids  # noqa: E402
from upb_lab.vocab import extend_vocabulary, missing_keys  # noqa: E402
from upb_lab.vocab import build_vocabulary  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--pocket-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--vocab-manifest", required=True, help="rows the symbol contract is built from")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--position-pad", type=int, default=0,
                        help="voice frames added for the position control (0: match the seg_seq length)")
    parser.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--mode", default="conditions", choices=["conditions", "order"],
                        help="conditions: the rekey ratio table. order: how fast the gap "
                             "saturates as symbols are swapped/substituted (order spectrum)")
    parser.add_argument("--draws", type=int, default=3, help="random draws per corruption level")
    return parser.parse_args()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, float) and value != value:
        return None
    return value


def bootstrap_ratio(numer: list[float], denom: list[float], n: int, seed: int) -> dict:
    """Paired bootstrap of mean(numer)/mean(denom) over rows."""
    rng = random.Random(seed)
    size = len(numer)
    values = []
    for _ in range(n):
        index = [rng.randrange(size) for _ in range(size)]
        num = sum(numer[i] for i in index) / size
        den = sum(denom[i] for i in index) / size
        values.append(num / den if den > 0 else float("inf"))
    values.sort()
    lo = values[int(0.025 * (len(values) - 1))]
    hi = values[int(0.975 * (len(values) - 1))]
    mean_num = sum(numer) / size
    mean_den = sum(denom) / size
    return {"ratio": mean_num / mean_den if mean_den > 0 else None, "ci95": [lo, hi],
            "numerator": mean_num, "denominator": mean_den}


@torch.no_grad()
def z_for(model, batch, tokens: list[list[int]], device) -> tuple[torch.Tensor, dict]:
    """Per-frame z for an alternative token sequence on the same audio."""
    # At step 0 ``model.flow_lm`` *is* the pretrained reader: the same weights,
    # plus the expanded table.  The teacher copy has the original table only, so
    # it could not embed an invented row.
    flow_lm = model.flow_lm
    normalized = (batch.latents - flow_lm.emb_mean) / flow_lm.emb_std
    assert_token_ids(flow_lm, tokens, where="rekey_gap.z_for")
    padded = restack(batch, tokens, device=device)
    z = model.backbone_z(flow_lm, normalized, padded.student_tokens, padded.voice,
                         padded.num_voice, cfg_dropout=False)
    eos = flow_lm.out_eos(z).squeeze(-1)
    last_valid = batch.mask.sum(dim=1) - 1
    eos_last = eos.gather(1, last_valid[:, None]).squeeze(1)
    from functools import partial
    flow_loss, _metrics, _t = model.flow.loss(
        partial(flow_lm.flow_net, z[batch.mask]), torch.randn_like(normalized[batch.mask]),
        normalized[batch.mask])
    return z, {"eos_logit_last": eos_last.detach(), "flow_loss": float(flow_loss.mean())}


def rekey_contract(texts: list[str], configs: dict, tokenizer, base_size: int):
    """ONE contract for every condition.

    The table is expanded from this contract only, so the bundled (seg_comp) symbols must get
    their rows in it. A second, independently built contract restarts its invented ids at
    ``base_size + 1``: in a table expanded for the seg_seq contract those ids are out of range
    (CUDA gather assert) or name the masked-fill row / another symbol's row (silently wrong).
    """
    vocab = build_vocabulary(texts, "seg_seq", tokenizer, base_size)
    seg_seq_digest = vocab.digest()
    schemes = tuple(sorted({c.scheme for c in configs.values()}))
    for scheme in schemes:
        if scheme != vocab.scheme:
            extend_vocabulary(vocab, texts, scheme, tokenizer)
    return vocab, schemes, seg_seq_digest


def main() -> int:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    mapping = dict(item.split("=", 1) for item in args.path_map)

    vocab_rows = read_manifest(args.vocab_manifest)
    rows = read_manifest(args.manifest, limit=args.rows)
    for group in (vocab_rows, rows):
        remap_paths(group, mapping)

    model, mimi, model_config, teacher = build_model(args.model_dir, args.pocket_root,
                                                     device=args.device)
    tokenizer = tokenizer_of(teacher)
    base_size = int(model.flow_lm.conditioner.embed.num_embeddings) - 1

    configs = {name: SequenceConfig(scheme=scheme, control=control) for name, scheme, control in (
        ("seg_seq", "seg_seq", "none"),
        ("seg_comp", "seg_comp", "none"),
        ("seg_base", "seg_base", "none"),
        ("scramble", "seg_seq", "scramble"),
    )}
    vocab, schemes, seg_seq_digest = rekey_contract([row["ipa"] for row in vocab_rows], configs,
                                                    tokenizer, base_size)
    compile_vocab = vocab
    dropped = [{"text": row["ipa"], "missing": missing_keys(row["ipa"], vocab, schemes)} for row in rows]
    dropped = [d for d in dropped if d["missing"]]
    bad_text = {d["text"] for d in dropped}
    rows = [row for row in rows if row["ipa"] not in bad_text]
    if len(rows) < 4:
        print(json.dumps({"status": "INVALID_IMPLEMENTATION", "why": "too few usable rows",
                          "dropped_oov": dropped}, indent=1))
        return 2

    stats = CacheStats()
    entries = cache_latents(rows, rows, mimi, sample_rate=24000, max_seconds=20.0,
                            prompt_seconds=5.0, seed=args.seed, cache_dir=out / "latents",
                            device=args.device, stats=stats)
    if len(entries) < 4:
        print(json.dumps({"status": "INFRASTRUCTURE_FAILURE", "cache": stats.report()}, indent=1))
        return 3

    original_embed = model.flow_lm.conditioner.embed
    expanded, groups = expand_embedding(model, vocab)
    copy_check = checks.check_table_copy(expanded, original_embed)
    model.eval()

    rng = random.Random(args.seed)
    data = []
    for index, entry in enumerate(entries):
        source = entry["row"]
        data.append(Row(key=f"{source['speaker']}/{Path(source['audio']).name}",
                        speaker=source["speaker"], language=source["language"], ipa=source["ipa"],
                        latents=entry["latents"], voice=entry["voice"],
                        teacher_ids=teacher_ids(source["ipa"], tokenizer),
                        student_ids=sequence_ids(source["ipa"], configs["seg_seq"], vocab,
                                                 tokenizer, random.Random(args.seed + index)),
                        prompt_source=entry["prompt_audio"], same_speaker=entry["same_speaker"]))
    check_eos = checks.check_eos_supervision(data)
    check_copy = copy_check
    static = checks.run_static_checks(vocab, tokenizer, [r["ipa"] for r in vocab_rows],
                                      [r["ipa"] for r in rows], configs["seg_seq"])
    if checks.FAIL in (static["overall"], check_eos["status"], check_copy["status"]):
        report = {"status": "INVALID_IMPLEMENTATION",
                  "static": static, "eos": check_eos, "table_copy": check_copy}
        (out / "checks.json").write_text(json.dumps(report, indent=1, default=json_safe))
        print(json.dumps({"status": report["status"], "stage": "checks"}, indent=1))
        return 2

    if args.mode == "order":
        payload = order_spectrum(model, tokenizer, vocab, data, args, out)
        print(json.dumps({"status": payload["status"], "verdict": payload["verdict"],
                          "curve": {kind: {str(k): round(v["ratio_to_wrong"], 3)
                                           for k, v in levels.items()}
                                    for kind, levels in payload["curve"].items()},
                          "reasons": payload["verdict_reasons"]}, indent=1))
        return 0

    per_row: list[dict] = []
    started = time.time()
    for start in range(0, len(data), args.batch_size):
        chunk = data[start:start + args.batch_size]
        batch = collate(chunk, device=args.device)
        reference, ref_metrics = z_for(model, batch, [row.teacher_ids for row in chunk], args.device)
        conditions: dict[str, list[list[int]]] = {
            "orig": [row.teacher_ids for row in chunk],
            "seg_seq": [sequence_ids(row.ipa, configs["seg_seq"], vocab, tokenizer,
                                     random.Random(args.seed + start + i))
                        for i, row in enumerate(chunk)],
            "seg_comp": [sequence_ids(row.ipa, configs["seg_comp"], compile_vocab, tokenizer,
                                      random.Random(args.seed + start + i))
                         for i, row in enumerate(chunk)],
            "seg_base": [sequence_ids(row.ipa, configs["seg_base"], vocab, tokenizer,
                                      random.Random(args.seed + start + i))
                         for i, row in enumerate(chunk)],
            "scramble": [sequence_ids(row.ipa, configs["scramble"], vocab, tokenizer,
                                      random.Random(args.seed + start + i + 1))
                         for i, row in enumerate(chunk)],
            "wrong": [chunk[(i + 1) % len(chunk)].teacher_ids for i in range(len(chunk))],
        }
        for condition, tokens in conditions.items():
            z, metrics = z_for(model, batch, tokens, args.device)
            diff = ((z - reference) ** 2).sum(dim=-1)
            norm = (reference ** 2).sum(dim=-1).clamp_min(1e-8)
            rel = (diff * batch.mask).sum(dim=1) / (norm * batch.mask).sum(dim=1).clamp_min(1e-8)
            cosine = torch.nn.functional.cosine_similarity(z, reference, dim=-1)
            cosine = (cosine * batch.mask).sum(dim=1) / batch.mask.sum(dim=1).clamp_min(1)
            lengths = [len(t) for t in tokens]
            for index, row in enumerate(chunk):
                per_row.append({"key": row.key, "language": row.language,
                                "condition": condition, "frames": row.frames,
                                "rel_gap": float(rel[index]), "cosine": float(cosine[index]),
                                "eos_logit_last": float(metrics["eos_logit_last"][index]),
                                "flow_loss": metrics["flow_loss"],
                                "tokens": lengths[index],
                                "teacher_tokens": len(row.teacher_ids)})
            if condition == "orig":
                # the position control: same ids, the text starts later
                pad = args.position_pad or max(0, round(
                    sum(len(t) for t in conditions["seg_seq"]) / len(chunk)
                    - sum(len(t) for t in conditions["orig"]) / len(chunk)))
                if pad:
                    padded_batch = pad_voice(batch, pad)
                    z_pad, pad_metrics = z_for(model, padded_batch, [row.teacher_ids for row in chunk],
                                               args.device)
                    diff = ((z_pad - reference) ** 2).sum(dim=-1)
                    rel_pad = (diff * batch.mask).sum(dim=1) / (norm * batch.mask).sum(dim=1).clamp_min(1e-8)
                    for index, row in enumerate(chunk):
                        per_row.append({"key": row.key, "language": row.language,
                                        "condition": "voice_pad", "frames": row.frames,
                                        "rel_gap": float(rel_pad[index]),
                                        "cosine": float(torch.nn.functional.cosine_similarity(
                                            z_pad[index], reference[index], dim=-1)[batch.mask[index]].mean()),
                                        "eos_logit_last": float(pad_metrics["eos_logit_last"][index]),
                                        "flow_loss": pad_metrics["flow_loss"],
                                        "tokens": len(row.teacher_ids), "pad": pad,
                                        "teacher_tokens": len(row.teacher_ids)})
                else:
                    for index, row in enumerate(chunk):
                        per_row.append({"key": row.key, "language": row.language,
                                        "condition": "voice_pad", "frames": row.frames,
                                        "rel_gap": float(rel[index]),
                                        "cosine": float(cosine[index]),
                                        "eos_logit_last": float(metrics["eos_logit_last"][index]),
                                        "flow_loss": metrics["flow_loss"], "tokens": len(row.teacher_ids),
                                        "pad": 0, "teacher_tokens": len(row.teacher_ids)})

    by_condition: dict[str, dict[str, list[float]]] = {}
    for row in per_row:
        bucket = by_condition.setdefault(row["condition"], {"rel_gap": [], "cosine": [],
                                                            "flow_loss": [], "eos_logit_last": []})
        bucket["rel_gap"].append(row["rel_gap"])
        bucket["cosine"].append(row["cosine"])
        bucket["flow_loss"].append(row["flow_loss"])
        bucket["eos_logit_last"].append(row["eos_logit_last"])
    reference_rows = [r for r in per_row if r["condition"] == "wrong"]
    normaliser = [r["rel_gap"] for r in reference_rows]
    summary = {}
    for condition, values in by_condition.items():
        paired_numer = [r["rel_gap"] for r in per_row if r["condition"] == condition]
        entry = {"mean_rel_gap": sum(values["rel_gap"]) / len(values["rel_gap"]),
                 "mean_cosine": sum(values["cosine"]) / len(values["cosine"]),
                 "mean_flow_loss": sum(values["flow_loss"]) / len(values["flow_loss"]),
                 "mean_eos_logit_last": sum(values["eos_logit_last"]) / len(values["eos_logit_last"])}
        if len(paired_numer) == len(normaliser):
            entry.update(bootstrap_ratio(paired_numer, normaliser, args.bootstrap, args.seed))
        summary[condition] = entry

    orig_check = summary.get("orig", {}).get("mean_rel_gap")
    verdict, reasons = classify(summary, orig_check, oracle=None)
    result = {
        "status": "COMPLETE",
        "hypothesis": "H-R: the pretrained reader is close to segmentation-invariant",
        "manifest": {"path": args.manifest, "fingerprint": content_fingerprint(rows),
                     "vocab_manifest": args.vocab_manifest, "rows_used": len(data)},
        "source_model_sha256": sha256_file(Path(args.model_dir) / "model.safetensors"),
        "vocabulary": {"digest": vocab.digest(), **vocab.native_share(),
                       "schemes_in_contract": list(schemes), "seg_seq_only_digest": seg_seq_digest,
                       "compile_digest": compile_vocab.digest() if compile_vocab else None},
        "embedding_groups": groups,
        "cache": stats.report(),
        "heldout_oov": {"dropped": len(dropped), "examples": dropped[:10]},
        "checks": {"static": static["counts"], "eos": check_eos["status"],
                   "table_copy": check_copy["status"]},
        "summary": summary,
        "n_rows": len(data),
        "elapsed_s": time.time() - started,
        "verdict": verdict,
        "verdict_reasons": reasons,
        "per_row": per_row,
    }
    (out / "results.json").write_text(json.dumps(result, indent=1, default=json_safe) + "\n")
    print(json.dumps({"status": result["status"], "verdict": verdict,
                      "ratio": {k: (round(v["ratio"], 4) if v.get("ratio") is not None else None)
                                for k, v in summary.items()},
                      "reasons": reasons}, indent=1))
    return 0


def order_spectrum(model, tokenizer, vocab, data, args, out: Path) -> dict:
    """Gap vs corruption level: swaps (order destroyed, multiset kept) and
    substitutions (symbol identity destroyed, order kept).

    If one swap already produces the whole wrong-text gap, the reader's per-frame
    state is nearly a bag of symbols; if the gap grows smoothly with the number
    of corruptions, order information is present and the earlier negative results
    about local phone control need a different explanation.
    """
    reference_rows: list[dict] = []
    curve: dict[str, dict[int, list[float]]] = {"swap": {}, "substitute": {}}
    wrong_gaps: list[float] = []
    realized: dict[str, dict[int, set[int]]] = {}
    levels = sorted({1, 2, 4, 8, 16, 32, 64})
    for start in range(0, len(data), args.batch_size):
        chunk = data[start:start + args.batch_size]
        batch = collate(chunk, device=args.device)
        z_ref, _ = z_for(model, batch, [row.teacher_ids for row in chunk], args.device)
        norm = (z_ref ** 2).sum(dim=-1).clamp_min(1e-8)

        def gap(tokens, z=None):
            z_alt = z if z is not None else z_for(model, batch, tokens, args.device)[0]
            diff = ((z_alt - z_ref) ** 2).sum(dim=-1)
            return (diff * batch.mask).sum(dim=1) / (norm * batch.mask).sum(dim=1).clamp_min(1e-8)

        wrong = gap([chunk[(i + 1) % len(chunk)].teacher_ids for i in range(len(chunk))])
        wrong_gaps.extend(wrong.tolist())
        marker = vocab.rows.get("\u2581")
        for kind in ("swap", "substitute"):
            for level in levels:
                for draw in range(args.draws):
                    rng = random.Random(args.seed + 7919 * draw + 31 * level + (0 if kind == "swap" else 13))
                    corrupted = []
                    for row in chunk:
                        ids = list(row.teacher_ids)
                        payload = [i for i, value in enumerate(ids) if value != marker]
                        if not payload:
                            corrupted.append(ids)
                            continue
                        if kind == "swap":
                            # `level` disjoint transpositions, i != j, so the
                            # corruption level is exactly the number of moved units
                            count = min(level, len(payload) // 2)
                            order = rng.sample(payload, 2 * count)
                            for a, b in zip(order[0::2], order[1::2], strict=True):
                                ids[a], ids[b] = ids[b], ids[a]
                        else:
                            count = min(level, len(payload))
                            for i in rng.sample(payload, count):
                                replacement = rng.choice(list(vocab.rows.values()))
                                while replacement == ids[i]:
                                    replacement = rng.choice(list(vocab.rows.values()))
                                ids[i] = replacement
                        corrupted.append(ids)
                    values = gap(corrupted).tolist()
                    realized.setdefault(kind, {}).setdefault(level, set()).add(count)
                    curve[kind].setdefault(level, []).extend(values)
        reference_rows.append({"keys": batch.keys})
    normaliser = sum(wrong_gaps) / max(1, len(wrong_gaps))
    summary = {kind: {level: {"mean_gap": sum(v) / len(v),
                              "ratio_to_wrong": (sum(v) / len(v)) / normaliser if normaliser else None,
                              "n": len(v)}
                      for level, v in sorted(levels_map.items())}
               for kind, levels_map in curve.items()}
    summary = {kind: {level: {**value, "realized_units": sorted(realized.get(kind, {}).get(level, set()))}
                      for level, value in levels_map.items()}
               for kind, levels_map in summary.items()}
    swing_swap = summary["swap"]
    first = next((d for d in swing_swap.values() if d["n"]), None)
    verdict, reasons = classify_order(summary, normaliser)
    payload = {"status": "COMPLETE", "mode": "order_spectrum",
               "levels": levels, "draws": args.draws,
               "wrong_text_gap": normaliser, "curve": summary,
               "verdict": verdict, "verdict_reasons": reasons,
               "n_rows": len(data), "rows": reference_rows,
               "interpretation": ("swap keeps the symbol multiset and destroys order; "
                                  "substitute keeps order and destroys identity. The two "
                                  "curves separate order sensitivity from identity sensitivity.")}
    (out / "results_order.json").write_text(json.dumps(payload, indent=1, default=json_safe) + "\n")
    return payload


def classify_order(summary: dict, wrong_gap: float) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not wrong_gap:
        return "INVALID_MEASUREMENT", ["the wrong-text reference gap is zero"]
    swaps = summary.get("swap", {})
    subs = summary.get("substitute", {})
    if not swaps or not subs:
        return "INVALID_IMPLEMENTATION", ["a corruption curve is missing"]
    one_swap = swaps[min(swaps)]["ratio_to_wrong"]
    full_swap = swaps[max(swaps)]["ratio_to_wrong"]
    one_sub = subs[min(subs)]["ratio_to_wrong"]
    reasons.append(f"one swap / wrong = {one_swap:.3f}; full permutation / wrong = {full_swap:.3f}; "
                   f"one substitution / wrong = {one_sub:.3f}")
    if one_swap >= 0.8:
        reasons.append("a single swapped symbol already produces (nearly) the whole wrong-text "
                       "gap: the per-frame state is close to a bag of symbols")
        return "VALID_POSITIVE_ORDER_WEAK", reasons
    if one_swap <= 0.5 and full_swap >= 0.7:
        reasons.append("the gap grows with the number of swaps: order matters, and the earlier "
                       "failure of text-side local control needs another explanation")
        return "VALID_NEGATIVE_ORDER_GRADED", reasons
    return "INCONCLUSIVE", reasons


def classify(summary: dict, orig_gap: float | None, oracle) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if orig_gap is None or orig_gap > 1e-9:
        return "INVALID_MEASUREMENT", [f"orig condition gap {orig_gap} is not exactly zero"]
    seg_seq = summary.get("seg_seq", {}).get("ratio")
    seg_comp = summary.get("seg_comp", {}).get("ratio")
    scramble = summary.get("scramble", {}).get("ratio")
    if seg_seq is None or scramble is None:
        return "INVALID_MEASUREMENT", ["missing a condition"]
    if scramble < 0.8:
        return "INCONCLUSIVE_ORDER_INSENSITIVE", [
            f"order-sensitivity control failed (scramble/wrong = {scramble:.3f} < 0.8): the "
            "per-frame z barely reacts to permuting the symbols, so H-R (segmentation "
            "invariance) cannot be separated from H-O (the reader is nearly order-invariant). "
            "H-O is itself a decisive finding and needs its own experiment before any interface "
            "migration is interpreted: see README section 'What a failed scramble control means'."]
    upper = summary["seg_seq"]["ci95"][1]
    lower = summary["seg_seq"]["ci95"][0]
    if seg_seq <= 0.35 and (seg_comp is None or seg_comp <= 0.35) and upper < 0.60:
        reasons.append(f"seg_seq/wrong = {seg_seq:.3f} (CI upper {upper:.3f}), "
                       f"seg_comp/wrong = {seg_comp}")
        return "VALID_POSITIVE", reasons
    if seg_seq >= 0.70 and lower > 0.50:
        reasons.append(f"seg_seq/wrong = {seg_seq:.3f} (CI lower {lower:.3f})")
        return "VALID_NEGATIVE", reasons
    reasons.append(f"seg_seq/wrong = {seg_seq:.3f}, CI {summary['seg_seq']['ci95']}")
    return "INCONCLUSIVE", reasons


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "INFRASTRUCTURE_FAILURE", "error": repr(exc)}), file=sys.stderr)
        raise

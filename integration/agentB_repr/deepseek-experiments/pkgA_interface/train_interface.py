#!/usr/bin/env python3
"""Package A -- phonetic interface migration, one arm per invocation.

What it does
------------
A *student* reads a segment-level id sequence; a frozen copy of the pretrained
model (the *teacher*) reads the original SentencePiece sequence for the same
text and the same audio.  The student is trained so that its per-frame backbone
output ``z`` matches the teacher's, with the flow and EOS losses kept as an
anchor.  The frozen sampler head reads only ``z``, so a small z-gap means the
student *is* the teacher, frame by frame.

Arms (``--arm`` name, see ``arms.json``) differ only in the fields declared
there: scheme, table-trainability, layers, loss weights.  Data, seeds, steps,
evaluation rows and the noise schedule are shared, so the arms are matched by
construction.

Run order
---------
1. ``--dry-run``: two steps, all checks, no checkpoint.
2. ``AUDIT`` arms (``control_scramble``, ``control_no_distill``) and the primary
   arms, same seed.
3. ``evaluate.py`` on the held-out rows.

Exit codes: 0 complete, 2 prerequisite/implementation failure (nothing is
written), 3 infrastructure failure.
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

from upb_lab import checks, samples  # noqa: E402
from upb_lab.batch import Row, collate  # noqa: E402
from upb_lab.data import (CacheStats, cache_latents, content_fingerprint, prompt_audit,  # noqa: E402
                          read_manifest, remap_paths, sha256_file)
from upb_lab.model import (build_model, expand_embedding, mark_invented, save_interface,  # noqa: E402
                           set_trainable, tokenizer_of)
from upb_lab.objectives import LossWeights, interface_step, masked_mse, relative_mse  # noqa: E402
from upb_lab.sequences import SequenceConfig, sequence_ids, teacher_ids  # noqa: E402
from upb_lab.vocab import build_vocabulary, filter_oov  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--pocket-root", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--dev-manifest", required=True)
    parser.add_argument("--test-manifest", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--arms", default=str(Path(__file__).with_name("arms.json")))
    parser.add_argument("--arm", required=True, help="arm name from arms.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=0, help="override the arm's steps")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-dev", type=int, default=0)
    parser.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    parser.add_argument("--dry-run", action="store_true", help="2 steps, checks, no checkpoint")
    parser.add_argument("--require-contrasts", action="store_true",
                        help="fail when a required contrast is not feature-representable")
    return parser.parse_args()


def arm_spec(path: str, name: str) -> tuple[dict, dict]:
    payload = json.loads(Path(path).read_text())
    shared = payload["shared"]
    for arm in payload["arms"]:
        if arm["name"] == name:
            merged = dict(shared)
            merged.update({k: v for k, v in arm.items() if k != "claim"})
            return merged, arm
    raise SystemExit(f"arm {name!r} not in {path}")


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


def main() -> int:
    args = parse_args()
    spec, arm = arm_spec(args.arms, args.arm)
    steps = args.steps or spec["steps"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    weights = LossWeights(**spec["weights"])
    config = SequenceConfig(scheme=spec["scheme"], control=spec["control"],
                            mixed_probability=spec.get("mixed_probability", 0.0))
    seed = int(spec["seed"])
    torch.manual_seed(seed)
    random.seed(seed)

    mapping = dict(item.split("=", 1) for item in args.path_map)
    train_rows = read_manifest(args.train_manifest, limit=args.limit_train or None)
    dev_rows = read_manifest(args.dev_manifest, limit=args.limit_dev or None)
    test_rows = read_manifest(args.test_manifest) if args.test_manifest else []
    changed = 0
    for rows in (train_rows, dev_rows, test_rows):
        changed += remap_paths(rows, mapping)
    heldout = test_rows or dev_rows

    model, mimi, model_config, teacher = build_model(args.model_dir, args.pocket_root,
                                                     device=args.device)
    if teacher is None:
        raise SystemExit("the builder gave no frozen teacher: check distill_cfg_coef in upb_lab.model")
    tokenizer = tokenizer_of(teacher)
    base_size = int(model.flow_lm.conditioner.embed.num_embeddings) - 1

    # ---------------------------------------------------------------- contract
    vocab = build_vocabulary([row["ipa"] for row in train_rows], config.scheme, tokenizer, base_size)
    static = checks.run_static_checks(
        vocab, tokenizer, [row["ipa"] for row in train_rows], [row["ipa"] for row in heldout],
        config, samples.REQUIRED_CONTRASTS if args.require_contrasts else None)
    if static["overall"] != checks.PASS:
        (out / "checks_static.json").write_text(json.dumps(static, indent=1, default=json_safe))
        print(json.dumps({"status": "INVALID_IMPLEMENTATION", "stage": "static_checks",
                          "checks": static["checks"]}, indent=1, default=json_safe))
        return 2

    # held-out rows that need a symbol the training text never produced are
    # dropped and counted (never encoded through a zero row)
    kept_texts, dropped_oov = filter_oov([row["ipa"] for row in heldout], vocab)
    kept_set = set(kept_texts)
    heldout = [row for row in heldout if row["ipa"] in kept_set]

    # ---------------------------------------------------------------- audio cache
    stats = CacheStats()
    pool = train_rows + dev_rows + test_rows
    train = cache_latents(train_rows, pool, mimi, sample_rate=24000,
                          max_seconds=spec["max_seconds"], prompt_seconds=spec["prompt_seconds"],
                          seed=seed, cache_dir=out / "latents", device=args.device, stats=stats)
    stats_eval = CacheStats()
    eval_entries = cache_latents(heldout, pool, mimi, sample_rate=24000,
                                 max_seconds=spec["max_seconds"],
                                 prompt_seconds=spec["prompt_seconds"], seed=seed + 17,
                                 cache_dir=out / "latents", device=args.device, stats=stats_eval)
    if len(train) < spec["batch_size"] or len(eval_entries) < 2:
        print(json.dumps({"status": "INVALID_IMPLEMENTATION", "why": "insufficient rows",
                          "train": stats.report(), "eval": stats_eval.report()}, indent=1))
        return 2

    def make_rows(entries: list[dict], rng: random.Random) -> list[Row]:
        rows = []
        for entry in entries:
            source = entry["row"]
            rows.append(Row(
                key=f"{source['speaker']}/{Path(source['audio']).name}",
                speaker=source["speaker"], language=source["language"], ipa=source["ipa"],
                latents=entry["latents"], voice=entry["voice"],
                teacher_ids=teacher_ids(source["ipa"], tokenizer),
                student_ids=sequence_ids(source["ipa"], config, vocab, tokenizer, rng),
                prompt_source=entry["prompt_audio"], same_speaker=entry["same_speaker"],
            ))
        return rows

    rng = random.Random(seed)
    train_data = make_rows(train, rng)
    eval_data = make_rows(eval_entries[: spec["eval_rows"]], random.Random(seed + 99))
    data_checks = checks.run_data_checks(train, eval_entries[: spec["eval_rows"]], vocab,
                                         train_data + eval_data)
    if data_checks["overall"] == checks.FAIL:
        (out / "checks_data.json").write_text(json.dumps(data_checks, indent=1, default=json_safe))
        print(json.dumps({"status": "INVALID_IMPLEMENTATION", "stage": "data_checks",
                          "checks": data_checks["checks"]}, indent=1, default=json_safe))
        return 2

    # ---------------------------------------------------------------- student table
    original_embed = model.flow_lm.conditioner.embed
    expanded, groups = expand_embedding(model, vocab)
    copy_check = checks.check_table_copy(expanded, original_embed)
    mark_invented(model, vocab)
    schedule = set_trainable(model, table=spec["table"], layers=tuple(spec.get("layers", ())))
    optimizer = torch.optim.AdamW([p for p in model.flow_lm.parameters() if p.requires_grad],
                                  lr=spec["lr"], betas=(0.9, 0.95),
                                  weight_decay=spec["weight_decay"])

    # ---------------------------------------------------------------- evaluation helper
    def evaluate(rows: list[Row]) -> dict:
        model.eval()
        per_row = []
        total = {"distill_mse": 0.0, "distill_rel": 0.0, "flow_loss": 0.0, "eos_loss": 0.0}
        with torch.no_grad():
            for start in range(0, len(rows), spec["batch_size"]):
                chunk = rows[start:start + spec["batch_size"]]
                batch = collate(chunk, device=args.device)
                result = interface_step(model, batch, weights, teacher=teacher,
                                        arm_seed=seed + 7717, step=start)
                mse = masked_mse(result.z_student, result.z_teacher, batch.mask)
                rel = relative_mse(result.z_student, result.z_teacher, batch.mask)
                for index, row in enumerate(chunk):
                    per_row.append({"key": row.key, "language": row.language,
                                    "frames": row.frames,
                                    "z_rel_mse": float(rel[index]),
                                    "z_mse": float(((result.z_student[index] - result.z_teacher[index]) ** 2)
                                                   .mean(dim=-1)[batch.mask[index]].mean())})
                for key in total:
                    total[key] += result.metrics[key] * len(chunk)
        model.train()
        n = max(1, len(rows))
        summary = {key: value / n for key, value in total.items()}
        summary["z_rel_mse_mean"] = sum(r["z_rel_mse"] for r in per_row) / n
        summary["rows"] = len(per_row)
        return {"summary": summary, "per_row": per_row}

    before = evaluate(eval_data)
    retention_before = evaluate([_with_teacher_ids(row) for row in eval_data])

    # ---------------------------------------------------------------- model checks
    sample_batch = collate(train_data[: min(spec["batch_size"], len(train_data))], device=args.device)
    model_checks = checks.run_model_checks(model, teacher, sample_batch, weights, eval_data[:4],
                                           arm_seed=seed,
                                           scheduled_params=schedule["trainable_names"])
    model_checks["checks"].append(copy_check)
    if model_checks["overall"] == checks.FAIL:
        (out / "checks_model.json").write_text(json.dumps(model_checks, indent=1, default=json_safe))
        print(json.dumps({"status": "INVALID_IMPLEMENTATION", "stage": "model_checks",
                          "checks": model_checks["checks"]}, indent=1, default=json_safe))
        return 2

    # ---------------------------------------------------------------- training
    params = [p for p in model.flow_lm.parameters() if p.requires_grad]
    logs = []
    started = time.time()
    model.train()
    order: list[int] = []
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(train_data)))
            random.Random(seed + step).shuffle(order)
        chunk = [train_data[i] for i in order[: spec["batch_size"]]]
        order = order[spec["batch_size"]:]
        batch = collate(chunk, device=args.device)
        optimizer.zero_grad(set_to_none=True)
        result = interface_step(model, batch, weights, teacher=teacher,
                                arm_seed=seed, step=step)
        result.loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"]))
        optimizer.step()
        if step in (1, 2, 5, 10) or step % 25 == 0 or step == steps:
            logs.append({"step": step, "grad_norm": grad_norm, **result.metrics})
        if args.dry_run and step >= 2:
            break
    elapsed = time.time() - started
    after = evaluate(eval_data)
    retention_after = evaluate([_with_teacher_ids(row) for row in eval_data])

    contract_path = out / "interface_contract.json"
    contract_digest = vocab.save(contract_path)
    checkpoint = None
    if not args.dry_run:
        checkpoint = save_interface(model, vocab, out / f"{args.arm}.safetensors", meta={
            "arm": args.arm, "spec": spec, "steps": steps, "seed": seed,
            "model_dir": str(args.model_dir), "weights": weights.describe()})

    result = {
        "status": "COMPLETE",
        "arm": args.arm,
        "claim": arm.get("claim", ""),
        "spec": spec,
        "sequence_config": config.describe(),
        "weights": weights.describe(),
        "vocabulary": {"digest": vocab.digest(), **vocab.native_share(),
                       "n_rows": vocab.n_rows, "pad_id": vocab.pad_id,
                       "invented": [s.key for s in vocab.invented()]},
        "embedding_groups": groups,
        "schedule": schedule,
        "source_model_sha256": sha256_file(Path(args.model_dir) / "model.safetensors"),
        "tokenizer_sha256": sha256_file(_tokenizer_path(args.model_dir, model_config)),
        "manifests": {"train": args.train_manifest, "dev": args.dev_manifest,
                      "test": args.test_manifest,
                      "train_fingerprint": content_fingerprint(train_rows),
                      "eval_fingerprint": content_fingerprint(heldout)},
        "path_map_entries": changed,
        "heldout_oov": {"dropped": len(dropped_oov), "examples": dropped_oov[:10]},
        "cache": {"train": stats.report(), "eval": stats_eval.report()},
        "prompt_audit": prompt_audit(heldout, pool, random.Random(seed)),
        "checks": {"static": static["counts"], "data": data_checks["counts"],
                   "model": model_checks["counts"]},
        "checks_detail": {"static": static["checks"], "data": data_checks["checks"],
                          "model": model_checks["checks"]},
        "before": before["summary"],
        "after": after["summary"],
        "delta_z_rel_mse": before["summary"]["z_rel_mse_mean"] - after["summary"]["z_rel_mse_mean"],
        "relative_gap_closed": (1.0 - after["summary"]["z_rel_mse_mean"]
                                / max(1e-12, before["summary"]["z_rel_mse_mean"])),
        "retention": {"before": retention_before["summary"], "after": retention_after["summary"],
                      "delta_z_rel_mse": (retention_before["summary"]["z_rel_mse_mean"]
                                          - retention_after["summary"]["z_rel_mse_mean"])},
        "per_row_after": after["per_row"],
        "logs": logs,
        "elapsed_s": elapsed,
        "checkpoint": checkpoint,
        "interface_contract": str(contract_path),
        "interface_contract_digest": contract_digest,
        "interpretation": ("teacher-forced z-match only; free-running audio, intelligibility and "
                           "duration are measured by evaluate.py and are not implied by this file"),
    }
    (out / "results.json").write_text(json.dumps(result, indent=1, default=json_safe) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "arm", "before", "after",
                                             "relative_gap_closed", "delta_z_rel_mse",
                                             "retention", "schedule", "elapsed_s")},
                     indent=1, default=json_safe))
    return 0


def _with_teacher_ids(row: Row) -> Row:
    return Row(key=row.key, speaker=row.speaker, language=row.language, ipa=row.ipa,
               latents=row.latents, voice=row.voice, teacher_ids=row.teacher_ids,
               student_ids=row.teacher_ids, prompt_source=row.prompt_source,
               same_speaker=row.same_speaker)


def _tokenizer_path(model_dir: str, model_config) -> Path:
    return Path(model_dir) / Path(str(model_config.flow_lm.lookup_table.tokenizer_path)).name


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 -- infrastructure failure is its own class
        print(json.dumps({"status": "INFRASTRUCTURE_FAILURE", "error": repr(exc)}), file=sys.stderr)
        raise

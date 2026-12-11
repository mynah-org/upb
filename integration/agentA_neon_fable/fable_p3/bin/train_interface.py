#!/usr/bin/env python3
"""Interface migration / representation training against a frozen copy of the pretrained model.

One trainer, several arms (the arm is fully determined by the flags and recorded):

  P1 control   --embedding pretrained --p-compact 0.0     unchanged interface, same trainables
  P1 mixed     --embedding pretrained --p-compact 0.5     mixed original / compact segmentation
  P1 compact   --embedding pretrained --p-compact 1.0
  P2 atomic    --embedding atomic_fresh        --p-compact 1.0   (contract built with --no-reuse-native)
  P2 factor.   --embedding factorized          --p-compact 1.0
  P2 shuffled  --embedding factorized_shuffled --p-compact 1.0

Objective (teacher-forced, same audio for student and teacher):
  w_distill * MSE(z_student, z_teacher) + w_flow * LSD + w_eos * EOS
The teacher is a frozen deep copy of the pretrained FlowLM reading the original tokenizer ids.
The flow head, the EOS head and every backbone layer not named by --train-layers stay frozen.

Staging: checkpoints every --ckpt-every steps; ``--resume DIR`` continues from the last one and
may raise --steps or change --train-layers (the optimiser is then rebuilt and this is logged).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from upb_iface import torch_core as tc  # noqa: E402
from upb_iface.data import DataError, apply_holdout, assign_prompts, file_sha256, read_manifest  # noqa: E402
from upb_iface.vocab import ContractError, InterfaceVocab  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True, help="folder with model.yaml, model.safetensors, tokenizer.json")
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--contract", type=Path, required=True, help="interface_contract.json from preflight_interface.py")
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--dev-manifest", type=Path, required=True)
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio path prefix rewrite")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", required=True, help="free label stored with every artifact")
    ap.add_argument("--embedding", choices=tc.EMBEDDING_MODES, required=True)
    ap.add_argument("--p-compact", type=float, required=True)
    ap.add_argument("--train-layers", default="", help="comma-separated backbone layer indices, e.g. 0,1,2,3")
    ap.add_argument("--lang-token", action="store_true", help="prepend the language token (contract must define them)")
    ap.add_argument("--holdout", type=Path, help="holdout.json from plan_holdout.py")
    ap.add_argument("--allow-unknown-symbols", action="store_true")
    ap.add_argument("--steps", type=int, required=True, help="total optimiser steps, including resumed ones")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--lr-embed", type=float, default=2e-4)
    ap.add_argument("--lr-layers", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--w-distill", type=float, default=1.0)
    ap.add_argument("--w-flow", type=float, default=1.0)
    ap.add_argument("--w-eos", type=float, default=0.1)
    ap.add_argument("--max-seconds", type=float, default=20.0, help="longer rows are dropped, never cropped")
    ap.add_argument("--prompt-seconds", type=float, default=5.0)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--dev-limit", type=int, default=0)
    ap.add_argument("--min-train-rows", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--eval-seed", type=int, default=424242)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="run the contract checks and two steps, write no checkpoint")
    return ap.parse_args()


def cache_rows(rows, mimi, device, args, counters, name):
    out = []
    for r in rows:
        wav = tc.read_audio(r["audio"], 24000, args.max_seconds, None)
        if wav is None:
            counters[f"{name}_dropped_too_long"] += 1
            continue
        prompt = tc.read_audio(r["prompt_audio"], 24000, None, args.prompt_seconds)
        out.append({**r, "latents": tc.encode_latents(mimi, wav, device), "voice": tc.encode_latents(mimi, prompt, device)})
    return out


def student_ids(row, vocab, tok, rng, p_compact, lang_token):
    ids, n_compact, n_words = vocab.mixed_ids(row["ipa"], tok, rng, p_compact)
    if lang_token:
        ids = vocab.with_language(ids, row["language"])
    return torch.tensor(ids, dtype=torch.long), n_compact, n_words


def teacher_ids(row, tok):
    """The unchanged production path: the tokenizer on the raw manifest string."""
    return torch.tensor(tok.encode(row["ipa"]).ids, dtype=torch.long)


def evaluate(model, teacher, rows, vocab, tok, args, device, p_compact, weights) -> dict:
    """Fixed-noise evaluation: the same seed, order and batch composition at every call."""
    if not rows:
        return {}
    cpu_state, cuda_state = torch.random.get_rng_state(), (torch.cuda.get_rng_state_all() if device.type == "cuda" else None)
    torch.manual_seed(args.eval_seed)
    rng = random.Random(args.eval_seed)
    sums = {"distill": 0.0, "flow": 0.0, "eos": 0.0}
    per_row, n = {}, 0
    for i in range(0, len(rows), args.batch_size):
        items = rows[i:i + args.batch_size]
        batch = tc.make_batch(items, device)
        s_tok = [student_ids(r, vocab, tok, rng, p_compact, args.lang_token)[0] for r in items]
        losses = tc.interface_losses(model, teacher, batch, s_tok, [teacher_ids(r, tok) for r in items])
        for k in sums:
            sums[k] += float(losses[k].detach()) * len(items)
        for r, v in zip(items, losses["distill_rows"].tolist()):
            per_row[r["filename"]] = v
        n += len(items)
        del losses
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    out = {k: v / n for k, v in sums.items()}
    out["loss"] = sum(weights[k] * out[k] for k in sums)
    out["rows"] = n
    out["distill_rows"] = per_row
    return out


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.p_compact <= 1.0:
        raise SystemExit("--p-compact must be in [0, 1]")
    if args.embedding in ("atomic_fresh", "factorized", "factorized_shuffled") and args.p_compact != 1.0:
        raise SystemExit(f"--embedding {args.embedding} has no trained original-piece path: use --p-compact 1.0")
    layers = sorted({int(x) for x in args.train_layers.split(",") if x.strip() != ""})
    weights = {"distill": args.w_distill, "flow": args.w_flow, "eos": args.w_eos}
    device = torch.device(args.device)
    path_map = [tuple(x.split("=", 1)) for x in args.path_map]
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    vocab = InterfaceVocab.from_json(json.loads(args.contract.read_text(encoding="utf-8")))
    if args.lang_token and not vocab.lang_tokens:
        raise ContractError("--lang-token needs a contract built with --lang-tokens")
    model_sha = file_sha256(args.model_dir / "model.safetensors")
    model, mimi, teacher = tc.build_trainable(args.model_dir, args.pocket_root, args.batch_size, device)
    fl = model.flow_lm
    tok = getattr(fl.conditioner.tokenizer, "tokenizer", None)  # the HuggingFace tokenizer inside JsonTokenizer
    if tok is None or not hasattr(tok, "token_to_id"):
        raise ContractError("the model's tokenizer is not a tokenizers-json tokenizer; unsupported")
    vocab.validate(tok)

    # ---- data ------------------------------------------------------------------------
    counters = {k: 0 for k in ("train_dropped_too_long", "dev_dropped_too_long")}
    train_rows = read_manifest(args.train_manifest, args.train_limit, path_map)
    dev_rows = read_manifest(args.dev_manifest, args.dev_limit, path_map)
    if {r["filename"] for r in train_rows} & {r["filename"] for r in dev_rows}:
        raise DataError("train and dev manifests share rows")
    train_rows, dropped_tr = assign_prompts(train_rows, train_rows, args.seed)
    dev_rows, dropped_dv = assign_prompts(dev_rows, dev_rows, args.seed)
    holdout = None
    groups = {"all": dev_rows}
    if args.holdout:
        holdout = json.loads(args.holdout.read_text(encoding="utf-8"))
        split = apply_holdout(train_rows, dev_rows, set(holdout["segments"]), vocab.cfg)
        train_rows = split["train"]
        groups = {"seen": split["eval_seen"], "heldout": split["eval_heldout"]}
        counters["train_removed_by_holdout"] = split["removed_train_rows"]
    for r in train_rows + dev_rows:  # every row must be encodable before any audio is read
        vocab.compact_ids(r["ipa"])
    train = cache_rows(train_rows, mimi, device, args, counters, "train")
    groups = {g: cache_rows(rows, mimi, device, args, counters, "dev") for g, rows in groups.items()}
    if len(train) < max(args.min_train_rows, args.batch_size):
        raise DataError(f"only {len(train)} usable training rows (need {args.min_train_rows})")
    if not all(groups.values()):
        raise DataError(f"empty evaluation group: { {g: len(v) for g, v in groups.items()} }")

    # ---- student ---------------------------------------------------------------------
    pretrained = fl.conditioner.embed.weight.detach().clone()
    start_step, resumed_from, opt_state = 0, None, None
    if args.resume:
        metas = sorted(args.resume.glob("step_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        if not metas:
            raise ContractError(f"nothing to resume in {args.resume}")
        ckpt = metas[-1].with_suffix(".safetensors")
        state, meta = tc.load_checkpoint(ckpt, vocab, model_sha)
        for key in ("embedding", "p_compact", "lang_token"):
            if meta[key] != getattr(args, key):
                raise ContractError(f"cannot resume: {key} was {meta[key]!r}, now {getattr(args, key)!r}")
        if not set(meta["train_layers"]) <= set(layers):
            raise ContractError(f"cannot resume: layers {meta['train_layers']} were trained and must stay in "
                                f"--train-layers (got {layers}), otherwise their weights would not be saved")
        tc.install_state(fl, state, vocab, meta["train_layers"])
        start_step, resumed_from = meta["step"], str(ckpt)
        opt_path = args.resume / "optimizer_last.pt"
        if meta["train_layers"] == layers and opt_path.exists():
            opt_state = torch.load(opt_path, map_location="cpu")
            if opt_state["step"] != start_step:
                opt_state = None
    else:
        fl.conditioner.embed = tc.make_embedding(args.embedding, pretrained, vocab, args.seed,
                                                 args.allow_unknown_symbols).to(device)
    groups_p = tc.set_trainable(fl, fl.conditioner.embed, layers)
    param_groups = [{"params": groups_p["embed"], "lr": args.lr_embed, "name": "embed"}]
    if groups_p["layers"]:
        param_groups.append({"params": groups_p["layers"], "lr": args.lr_layers, "name": "layers"})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0)
    optimizer_rebuilt = bool(args.resume) and opt_state is None
    if opt_state is not None:
        opt.load_state_dict(opt_state["optimizer"])
    base_lrs = [g["lr"] for g in param_groups]
    trainable = [p for g in param_groups for p in g["params"]]

    # ---- contract checks on the real model ---------------------------------------------
    checks = {}
    probe = tc.make_batch(train[:2], device)
    t_tok = [teacher_ids(r, tok) for r in train[:2]]
    if args.embedding in ("pretrained", "hybrid") and not args.resume:
        # before any update, the expanded table must leave the model unchanged on original ids
        with torch.no_grad():
            z_s = model.backbone_z(fl, (probe.latents - fl.emb_mean) / fl.emb_std, t_tok, probe.voice,
                                   probe.voice_frames, cfg_dropout=False)
            z_t = model.backbone_z(teacher, (probe.latents - fl.emb_mean) / fl.emb_std, t_tok, probe.voice,
                                   probe.voice_frames, cfg_dropout=False)
        checks["original_ids_parity_max_abs"] = float((z_s - z_t).abs().max())
        if checks["original_ids_parity_max_abs"] > 1e-4:
            raise ContractError("the expanded table changes the model on original ids "
                                f"(max |dz| = {checks['original_ids_parity_max_abs']:.3e})")
    rng = random.Random(args.seed + start_step)
    s_tok = [student_ids(r, vocab, tok, rng, args.p_compact, args.lang_token)[0] for r in train[:2]]
    losses = tc.interface_losses(model, teacher, probe, s_tok, t_tok)
    tc.weighted(losses, weights).backward()
    no_grad = [n for n, p in fl.named_parameters() if p.requires_grad and p.grad is None]
    leaked = [n for n, p in list(fl.named_parameters()) + list(model.flow.named_parameters())
              if not p.requires_grad and p.grad is not None]
    teacher_grad = [n for n, p in teacher.named_parameters() if p.grad is not None or p.requires_grad]
    checks.update(trainable_without_grad=no_grad, frozen_with_grad=leaked, teacher_touched=teacher_grad,
                  embed_grad_norm=float(sum(float(p.grad.norm()) ** 2 for p in groups_p["embed"]) ** 0.5),
                  initial_probe={k: float(v) for k, v in losses.items() if v.dim() == 0})
    if no_grad or leaked or teacher_grad or checks["embed_grad_norm"] == 0.0:
        raise ContractError(f"gradient-path check failed: {checks}")
    opt.zero_grad(set_to_none=True)

    provenance = {
        "arm": args.arm, "embedding": args.embedding, "p_compact": args.p_compact, "train_layers": layers,
        "lang_token": args.lang_token, "contract_sha256": vocab.to_json()["contract_sha256"],
        "base_model_sha256": model_sha, "tokenizer_fingerprint": vocab.fingerprint,
        "train_manifest_sha256": file_sha256(args.train_manifest), "dev_manifest_sha256": file_sha256(args.dev_manifest),
        "holdout": holdout, "weights": weights, "lr_embed": args.lr_embed, "lr_layers": args.lr_layers,
        "batch_size": args.batch_size, "max_seconds": args.max_seconds, "prompt_seconds": args.prompt_seconds,
        "seed": args.seed, "eval_seed": args.eval_seed, "train_rows": len(train),
        "eval_rows": {g: len(v) for g, v in groups.items()}, "counters": counters,
        "dropped_no_prompt": {"train": len(dropped_tr), "dev": len(dropped_dv)},
        "trainable_parameters": sum(p.numel() for p in trainable), "resumed_from": resumed_from,
        "optimizer_rebuilt_on_resume": optimizer_rebuilt, "checks": checks,
    }
    progress = (args.out / "progress.jsonl").open("a", encoding="utf-8")

    def log(record: dict) -> None:
        progress.write(json.dumps(record, ensure_ascii=False) + "\n")
        progress.flush()

    def run_eval(step: int) -> dict:
        result = {"step": step, "kind": "eval"}
        for g, rows in groups.items():
            result[f"{g}/compact"] = evaluate(model, teacher, rows, vocab, tok, args, device, 1.0, weights)
            if args.embedding in ("pretrained", "hybrid"):
                result[f"{g}/original"] = evaluate(model, teacher, rows, vocab, tok, args, device, 0.0, weights)
        log(result)
        return result

    def checkpoint(step: int) -> None:
        tc.save_checkpoint(args.out / f"step_{step:06d}.safetensors", tc.export_state(fl, layers),
                           {**provenance, "step": step})
        torch.save({"step": step, "optimizer": opt.state_dict()}, args.out / "optimizer_last.pt")

    log({"kind": "start", "step": start_step, **provenance})
    if args.dry_run:
        steps = start_step + 2
    else:
        steps = args.steps
        if start_step == 0:
            run_eval(0)
            checkpoint(0)  # the initialised interface: the zero-training reference for free-running tests
    if steps <= start_step:
        raise SystemExit(f"--steps {args.steps} is not beyond the resumed step {start_step}")

    order: list[int] = []
    started, window, compact_words, words = time.time(), [], 0, 0
    for step in range(start_step + 1, steps + 1):
        if len(order) < args.batch_size:
            order = list(range(len(train)))
            rng.shuffle(order)
        items = [train[order.pop()] for _ in range(args.batch_size)]
        s_tok = []
        for r in items:
            ids, c, w = student_ids(r, vocab, tok, rng, args.p_compact, args.lang_token)
            s_tok.append(ids)
            compact_words += c
            words += w
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * min(1.0, step / max(1, args.warmup))
        batch = tc.make_batch(items, device)
        losses = tc.interface_losses(model, teacher, batch, s_tok, [teacher_ids(r, tok) for r in items])
        total = tc.weighted(losses, weights)
        if not torch.isfinite(total):
            raise ContractError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        total.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()
        window.append({k: float(v) for k, v in losses.items() if v.dim() == 0} | {"loss": float(total), "grad": grad})
        if step % 25 == 0 or step == steps:
            log({"kind": "train", "step": step, "elapsed_s": time.time() - started,
                 "compact_word_share": compact_words / max(1, words),
                 **{k: sum(x[k] for x in window) / len(window) for k in window[0]}})
            window = []
        if args.dry_run:
            continue
        if step % args.eval_every == 0 or step == steps:
            run_eval(step)
        if step % args.ckpt_every == 0 or step == steps:
            checkpoint(step)
    progress.close()
    status = "DRY_RUN_OK" if args.dry_run else "COMPLETE"
    (args.out / ("dry_run.json" if args.dry_run else "results.json")).write_text(
        json.dumps({"status": status, "final_step": steps, **provenance}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({"status": status, "arm": args.arm, "final_step": steps, "train_rows": len(train),
                      "trainable_parameters": provenance["trainable_parameters"], "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

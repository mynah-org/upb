#!/usr/bin/env python3
"""Small resumable UPB-native joint trainer.

This is deliberately separate from the historical CPE distillation runner.  It
trains the Pocket acoustic model and the canonical-IPA encoder together using
the existing Pocket builder, CPE segmenter and E4 EOS mask.  The atomic control
uses the same CPE path with an atomic segment lookup (``contextual_atomic_only``)
so B and C differ in representation, not data, parent, codec or trainer.

The full checkpoints contain model, encoder, optimiser, scheduler, RNG and
sampler state.  ``--resume`` is exact continuation; ``--init-from`` is an
explicit fork and resets optimiser state unless ``--restore-optimizer`` is
given.  Writes are temporary-file + rename so an interrupted save cannot make
the parent checkpoint appear complete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import safetensors.torch
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get(
    "UPB_CPE_ROOT",
    "/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder",
))
BIN = ROOT / "bin"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BIN))

from neon_cpe.encoder import ContextualPhoneticEncoder  # noqa: E402
from neon_cpe.phonetics import SegmenterConfig  # noqa: E402
from neon_cpe.distill import (  # noqa: E402
    assemble_sequence_with_prefix_embeddings,
    forward_backbone_with_captures,
    make_cpe_batch,
)
from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--arm", choices=("contextual_factorized", "contextual_atomic_only"), required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--dev-manifest", type=Path, required=True)
    p.add_argument("--host-manifest", type=Path, default=None)
    p.add_argument("--host-languages", default="", help="comma-separated held-out host languages")
    p.add_argument("--languages", default="", help="comma-separated train/dev languages; empty means all")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--lr-encoder", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", default="250,500,1000,2000,4000,6000,8000")
    p.add_argument("--d-enc", type=int, default=256)
    p.add_argument("--lang-dropout", type=float, default=0.4)
    p.add_argument("--feature-version", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--restore-optimizer", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def filtered(rows: list[dict], languages: set[str]) -> list[dict]:
    if not languages:
        return rows
    return [r for r in rows if str(r.get("language")) in languages]


def set_rng(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def native_loss(model, cpe, batch, *, eos_weight: float = 0.1):
    fl = model.flow_lm
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std
    pack = cpe.featurize_texts(batch.texts, languages=batch.languages, device=normalized.device)
    text_emb = cpe(pack["features"], pack["seg_ids"], pack["seg_mask"], pack["lang_ids"])
    x, pref = assemble_sequence_with_prefix_embeddings(
        fl, normalized, text_emb, pack["lengths"], batch.voice, batch.voice_frames
    )
    z, _ = forward_backbone_with_captures(fl, x, pref, normalized.shape[1], capture_layers=())
    mask = batch.mask
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    denom = shifted.sum().clamp_min(1)

    is_eos = ~mask
    is_eos[:, 0] = False
    eos_logits = fl.out_eos(z).squeeze(-1)
    eos_loss = ((is_eos * F.softplus(-eos_logits) + (~is_eos) * F.softplus(eos_logits)) * shifted).sum() / denom

    sel_z, target = z[mask], normalized[mask]
    noise = torch.randn_like(target)
    if getattr(model.flow, "fp32_loss", False):
        sel_z, target, noise = sel_z.float(), target.float(), noise.float()
    vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), noise, target)
    flow_loss = vec.mean()
    return flow_loss + eos_weight * eos_loss, {
        "total": float((flow_loss + eos_weight * eos_loss).detach()),
        "flow": float(flow_loss.detach()),
        "eos": float(eos_loss.detach()),
        "segments": float(pack["lengths"].float().mean().detach()),
    }


@torch.no_grad()
def eval_loss(model, cpe, items: list[dict], batch_size: int, device: torch.device, seed: int) -> dict:
    if not items:
        return {"rows": 0}
    cpu = torch.random.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    torch.manual_seed(seed)
    model.eval()
    cpe.eval()
    sums = {"total": 0.0, "flow": 0.0, "eos": 0.0, "segments": 0.0}
    n = 0
    for i in range(0, len(items), batch_size):
        bitems = items[i : i + batch_size]
        b = make_cpe_batch(bitems, device)
        _, m = native_loss(model, cpe, b)
        for k in sums:
            sums[k] += m[k] * len(bitems)
        n += len(bitems)
    model.train()
    cpe.train()
    torch.random.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    return {k: v / max(n, 1) for k, v in sums.items()} | {"rows": n}


def atomic_save(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    check = torch.load(path, map_location="cpu", weights_only=False)
    if int(check["step"]) != int(payload["step"]):
        raise RuntimeError(f"checkpoint verification failed: {path}")


def make_model(model_dir: Path, pocket_root: Path, batch_size: int, device: torch.device):
    sys.path.insert(0, str(pocket_root))
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models
    with os.scandir(model_dir):
        pass
    targs = TrainArgs(
        model_config="model.yaml", start_from_pretrained=True, batch_size=batch_size,
        compile=False, flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0,
        flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw", lr=1e-5, weight_decay=0.0),
        sample_sentences=[],
    )
    old = Path.cwd()
    os.chdir(model_dir)
    try:
        model, mimi, _ = build_models(targs)
    finally:
        os.chdir(old)
    return model.to(device), mimi.to(device).eval()


def main() -> int:
    a = args()
    if a.resume and a.init_from:
        raise SystemExit("use exactly one of --resume and --init-from")
    if a.resume and not a.resume.exists():
        raise SystemExit(f"missing resume checkpoint: {a.resume}")
    device = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    langs = {x.strip() for x in a.languages.split(",") if x.strip()}
    host_langs = {x.strip() for x in a.host_languages.split(",") if x.strip()}
    save_steps = {int(x) for x in a.save_every.split(",") if x.strip()}
    set_rng(a.seed)

    model, mimi = make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    model_sha = sha256(a.model_dir / "model.safetensors")
    tok_sha = sha256(a.model_dir / "tokenizer.json")

    train_raw = filtered(read_manifest(a.train_manifest, 0, []), langs)
    dev_raw = filtered(read_manifest(a.dev_manifest, 0, []), langs)
    host_raw = read_manifest(a.host_manifest, 0, []) if a.host_manifest else []
    host_raw = filtered(host_raw, host_langs)
    if not train_raw:
        raise RuntimeError("no training rows after language filter")
    train_keys = {(str(r.get("language")), str(r.get("speaker"))) for r in train_raw}
    dev_keys = {(str(r.get("language")), str(r.get("speaker"))) for r in dev_raw}
    if train_keys & dev_keys:
        raise RuntimeError("train/dev speaker overlap")
    if {(str(r.get("language")), str(r.get("filename"))) for r in train_raw} & {
        (str(r.get("language")), str(r.get("filename"))) for r in host_raw
    }:
        raise RuntimeError("host manifest overlaps train")
    train_raw, dropped_prompt_train = assign_independent_prompts(train_raw, train_raw, a.seed)
    dev_raw, dropped_prompt_dev = assign_independent_prompts(dev_raw, dev_raw, a.seed + 1)
    host_raw, dropped_prompt_host = assign_independent_prompts(host_raw, host_raw, a.seed + 2)

    # CPE builds its atomic vocabulary/feature inventory from training text only.
    seg_cfg = SegmenterConfig(stress="attach", feature_version=a.feature_version)
    cpe = ContextualPhoneticEncoder.build_for_corpus(
        a.arm, train_raw, d_model=model.flow_lm.dim, d_enc=a.d_enc,
        target_norm=float(model.flow_lm.conditioner.embed.weight.detach().float().norm(dim=-1).median()),
        lang_dropout=a.lang_dropout, segmenter=seg_cfg, seed=a.seed,
    ).to(device)

    from pocket_tts.data.audio_utils import convert_audio
    tokenizer = model.flow_lm.conditioner.tokenizer
    train_items, drop_long_train = cache_audio_rows(train_raw, mimi, tokenizer, convert_audio, device, a.max_seconds, a.prompt_seconds)
    dev_items, drop_long_dev = cache_audio_rows(dev_raw, mimi, tokenizer, convert_audio, device, a.max_seconds, a.prompt_seconds)
    host_items, drop_long_host = cache_audio_rows(host_raw, mimi, tokenizer, convert_audio, device, a.max_seconds, a.prompt_seconds)
    if len(train_items) < a.batch_size:
        raise RuntimeError(f"insufficient train rows: {len(train_items)}")

    # Full joint scope for the primary B/C comparison. Mimi remains frozen.
    for p in model.parameters():
        p.requires_grad_(True)
    for p in mimi.parameters():
        p.requires_grad_(False)
    params = [
        {"params": list(model.parameters()), "lr": a.lr_backbone, "name": "backbone"},
        {"params": list(cpe.parameters()), "lr": a.lr_encoder, "name": "upb_encoder"},
    ]
    opt = torch.optim.AdamW(params, betas=(0.9, 0.95), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, step / max(1, a.warmup)))
    step = 0
    order: list[int] = []
    order_pos = 0
    completed_passes = 0
    parent = None

    def load_parent(path: Path, restore_optimizer: bool) -> None:
        nonlocal step, order, order_pos, completed_passes, parent
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        cpe.load_state_dict(ck["cpe"], strict=True)
        parent = {"path": str(path), "sha256": sha256(path), "step": int(ck["step"])}
        if restore_optimizer:
            opt.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            step = int(ck["step"])
            order = list(ck.get("sampler_order", []))
            order_pos = int(ck.get("sampler_pos", 0))
            completed_passes = int(ck.get("completed_passes", 0))
            torch.set_rng_state(ck["rng_cpu"])
            if device.type == "cuda" and ck.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all(ck["rng_cuda"])
        else:
            step = 0
            order, order_pos = [], 0
            completed_passes = 0

    if a.resume:
        load_parent(a.resume, True)
    elif a.init_from:
        load_parent(a.init_from, a.restore_optimizer)

    config = vars(a).copy()
    config.update({
        "parent": parent,
        "model_sha256": model_sha,
        "tokenizer_sha256": tok_sha,
        "train_rows": len(train_items), "dev_rows": len(dev_items), "host_rows": len(host_items),
        "dropped": {"prompt_train": dropped_prompt_train, "prompt_dev": dropped_prompt_dev,
                    "prompt_host": dropped_prompt_host, "long_train": drop_long_train,
                    "long_dev": drop_long_dev, "long_host": drop_long_host},
        "languages": sorted(langs), "feature_schema": seg_cfg.to_json(),
        "trainable_model_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_encoder_parameters": sum(p.numel() for p in cpe.parameters()),
    })
    config["out"] = str(a.out)
    (a.out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (a.out / "cpe_config.json").write_text(json.dumps(cpe.cfg.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    history = []
    telemetry = a.out / "train_telemetry.jsonl"
    t0 = time.time()
    if 0 not in save_steps:
        save_steps.add(0)

    def save(step_now: int) -> None:
        ck = a.out / f"checkpoint_{step_now:06d}.pt"
        payload = {
            "schema": "upb-native-full-checkpoint/1", "step": step_now,
            "model": model.state_dict(), "cpe": cpe.state_dict(),
            "cpe_config": cpe.cfg.to_json(), "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(), "sampler_order": order,
            "sampler_pos": order_pos, "completed_passes": completed_passes,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "config": config, "parent": parent,
        }
        atomic_save(ck, payload)
        # Lightweight inference export deliberately excludes optimiser/RNG state.
        inf = {f"model.{k}": v.detach().cpu() for k, v in model.state_dict().items()}
        inf.update({f"upb.{k}": v.detach().cpu() for k, v in cpe.state_dict().items()})
        safetensors.torch.save_file(inf, str(a.out / f"inference_{step_now:06d}.safetensors"))
        # Keep a compatibility export for the existing CPE/free-running evaluators.
        # The full checkpoint remains authoritative for exact resume and forks.
        cpe_inf = {f"cpe.{k}": v.detach().cpu() for k, v in cpe.state_dict().items()}
        safetensors.torch.save_file(cpe_inf, str(a.out / f"cpe_checkpoint_{step_now:06d}.safetensors"))
        (a.out / f"cpe_config_{step_now:06d}.json").write_text(
            json.dumps(cpe.cfg.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (a.out / f"checkpoint_{step_now:06d}.json").write_text(json.dumps({
            "schema": "upb-native-checkpoint-index/1", "step": step_now,
            "full": str(ck), "full_sha256": sha256(ck),
            "inference": str(a.out / f"inference_{step_now:06d}.safetensors"),
            "inference_sha256": sha256(a.out / f"inference_{step_now:06d}.safetensors"),
            "cpe_inference": str(a.out / f"cpe_checkpoint_{step_now:06d}.safetensors"),
            "cpe_inference_sha256": sha256(a.out / f"cpe_checkpoint_{step_now:06d}.safetensors"),
            "parent": parent, "config": config,
        }, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    save(step)
    initial = eval_loss(model, cpe, dev_items, a.batch_size, device, a.eval_seed)
    history.append({"step": step, "dev": initial})
    if a.dry_run:
        total_steps = step + 2
    else:
        total_steps = a.steps
    model.train(); cpe.train()

    while step < total_steps:
        if order_pos >= len(order):
            order = list(range(len(train_items)))
            random.shuffle(order)
            order_pos = 0
            completed_passes += 1
        idx = order[order_pos : order_pos + a.batch_size]
        order_pos += len(idx)
        if len(idx) < a.batch_size:
            continue
        batch = make_cpe_batch([train_items[i] for i in idx], device)
        step += 1
        for g in opt.param_groups:
            base = a.lr_encoder if g["name"] == "upb_encoder" else a.lr_backbone
            g["lr"] = base * min(1.0, step / max(1, a.warmup))
        loss, metrics = native_loss(model, cpe, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(cpe.parameters()), 1.0))
        opt.step(); scheduler.step()
        if step % 50 == 0 or step == 1:
            metrics = {
                **metrics,
                "step": step,
                "grad_norm": grad_norm,
                "lr_backbone": float(next(g["lr"] for g in opt.param_groups if g["name"] == "backbone")),
                "lr_encoder": float(next(g["lr"] for g in opt.param_groups if g["name"] == "upb_encoder")),
                "scheduler_last_epoch": int(scheduler.last_epoch),
                "completed_passes": completed_passes,
                "sampler_pos": order_pos,
                "exposure_rows": step * a.batch_size,
                "elapsed_s": time.time() - t0,
            }
            history.append({"step": step, "train": metrics})
            with telemetry.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        if step in save_steps:
            save(step)
        if step % a.eval_every == 0 or step == total_steps:
            ev = eval_loss(model, cpe, dev_items, a.batch_size, device, a.eval_seed)
            host_ev = eval_loss(model, cpe, host_items, a.batch_size, device, a.eval_seed + 1) if host_items else None
            history.append({"step": step, "dev": ev, "host": host_ev})
            (a.out / "progress.jsonl").open("a", encoding="utf-8").write(json.dumps(history[-1], ensure_ascii=False) + "\n")
        if a.dry_run and step >= 2:
            break

    if step not in save_steps:
        save(step)
    result = {
        "schema": "upb-native-joint-result/1", "status": "DRY_RUN_OK" if a.dry_run else "COMPLETE",
        "arm": a.arm, "steps": step, "elapsed_s": time.time() - t0,
        "model_sha256": model_sha, "tokenizer_sha256": tok_sha, "parent": parent,
        "train_rows": len(train_items), "dev_rows": len(dev_items), "host_rows": len(host_items),
        "languages": sorted(langs), "history": history,
        "training_telemetry": str(telemetry),
        "last_checkpoint": str(a.out / f"checkpoint_{step:06d}.pt"),
    }
    (a.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "arm": a.arm, "steps": step,
                      "last_checkpoint": result["last_checkpoint"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

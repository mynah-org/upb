#!/usr/bin/env python3
"""Encoder-only holdout ("access" test): a FRESH encoder on a FROZEN backbone.

The backbone comes from a revision-2 parent that was trained on data containing the held-out phone, so the
acoustic capability exists. The encoder is re-initialised (same arm, same hyper-parameters, vocabulary and
language list rebuilt from the holdout manifest) and trained on a manifest from which every row with the phone
was removed. If the new encoder then calls the phone correctly, it reached it through features it learned on
OTHER segments: access through composition, with acoustics held constant. The same procedure with the atomic or
the shuffled arm is the control (no route to an unseen segment).

This is deliberately different from the joint holdout of `run_wave2_train.sh` (neither backbone nor encoder
ever sees the phone during UPB training). Neither says anything about acquisition when the phone is an
inherited sound of the English parent (ɡ); ɲ is not.

Checkpoints use the revision-2 schema (complete state; only the encoder and its EMA are trainable).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import train as T  # noqa: E402
from upbn.encoder import ARMS, UPBEncoder  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--backbone-from", type=Path, required=True, help="revision-2 parent whose backbone is kept frozen")
    p.add_argument("--backbone-weights", choices=("raw", "ema"), default="raw")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--train-manifest", type=Path, required=True, help="holdout manifest (strict filter already applied)")
    p.add_argument("--dev-manifest", type=Path, required=True)
    p.add_argument("--languages", default="en,it,hi,xh,yo,sw,cs")
    p.add_argument("--max-train-rows", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--flow-batch-multiplier", type=int, default=4)
    p.add_argument("--text-dropout", type=float, default=0.2)
    p.add_argument("--voice-dropout", type=float, default=0.2)
    p.add_argument("--lr-encoder", type=float, default=5e-4)
    p.add_argument("--lr-min-ratio", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", default="250,500,1000,2000")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--stop-at", type=int, default=0)
    return p.parse_args()


def main() -> int:
    a = parse()
    device = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "results.json").exists() and not a.resume:
        raise SystemExit(f"refusing to write into a finished run directory: {a.out}")
    last_step = min(a.steps, a.stop_at) if a.stop_at else a.steps
    save_steps = {int(x) for x in a.save_every.split(",") if x.strip()} | {0, last_step}
    random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    sys.path.insert(0, str(T.CPE_ROOT / "bin")); sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest

    pk = torch.load(a.backbone_from, map_location="cpu", weights_only=False)
    if pk.get("schema") != T.CHECKPOINT_SCHEMA:
        raise SystemExit(f"{a.backbone_from} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
    model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    model_sha, tok_sha = T.sha256(a.model_dir / "model.safetensors"), T.sha256(a.model_dir / "tokenizer.json")
    if model_sha != pk["config"]["model_sha256"]:
        raise SystemExit("the base model is not the parent checkpoint's base model")
    state = dict(pk["model"])
    if a.backbone_weights == "ema":
        if not pk.get("ema"):
            raise SystemExit("--backbone-weights ema: the parent has no EMA")
        for k, t in pk["ema"].items():
            if k.startswith("model."):
                state[k[6:]] = t.detach().cpu().to(state[k[6:]].dtype)
    model.load_state_dict(state, strict=True)
    parent = {"path": str(a.backbone_from), "sha256": T.sha256(a.backbone_from), "step": int(pk["step"]),
              "arm": pk["cpe_config"]["arm"], "weights": a.backbone_weights, "mode": "frozen_backbone_fresh_encoder",
              "parent_train_manifest_sha256": pk["config"].get("train_manifest_sha256")}
    parent_enc_cfg = pk["cpe_config"]
    del pk, state

    langs = {x.strip() for x in a.languages.split(",") if x.strip()}
    train_raw = T.filtered(read_manifest(a.train_manifest, 0, []), langs)
    dev_raw = T.filtered(read_manifest(a.dev_manifest, 0, []), langs)
    if a.max_train_rows:
        import hashlib
        train_raw = sorted(train_raw, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())[:a.max_train_rows]
    train_raw, _ = assign_independent_prompts(train_raw, train_raw, a.seed)
    dev_raw, _ = assign_independent_prompts(dev_raw, dev_raw, a.seed + 1)
    for r in train_raw + dev_raw:
        if os.path.realpath(str(r["prompt_audio"])) == os.path.realpath(str(r["audio"])):
            raise RuntimeError(f"prompt equals target recording: {r['filename']}")

    ck = None
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        from upbn.encoder import build_encoder
        enc = build_encoder(ck["cpe_config"], ck["cpe"]).to(device)
    else:
        enc = UPBEncoder.build_for_corpus(
            a.arm, train_raw, seed=a.seed, d_model=model.flow_lm.dim, d_enc=int(parent_enc_cfg["d_enc"]),
            target_norm=float(parent_enc_cfg["target_norm"]), lang_dropout=float(parent_enc_cfg["lang_dropout"]),
            lang_rank=int(parent_enc_cfg["lang_rank"]), interaction_dropout=float(parent_enc_cfg["interaction_dropout"]),
        ).to(device)

    from pocket_tts.data.audio_utils import convert_audio
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer, convert_audio=convert_audio,
                    device=device, max_s=a.max_seconds, prompt_s=a.prompt_seconds)
    train_items, _ = cache(train_raw)
    dev_items, _ = cache(dev_raw)
    for name, items in (("train", train_items), ("dev", dev_items)):
        for it in items:
            p = enc.featurize_texts([it["ipa"]], [it.get("language")], device=torch.device("cpu"),
                                    unknown_language="error" if name == "train" else "null")
            n = int(p["lengths"][0])
            it["pack"] = {"features": p["features"][0, :n], "seg_ids": p["seg_ids"][0, :n], "lang_id": int(p["lang_ids"][0])}

    for p in model.parameters():
        p.requires_grad_(False)
    for p in mimi.parameters():
        p.requires_grad_(False)
    params = list(enc.parameters())
    opt = torch.optim.AdamW([{"params": params, "lr": a.lr_encoder, "weight_decay": 0.0, "name": "upb_encoder"}], betas=(0.9, 0.95))
    ema = T.EMA({f"cpe.{k}": p for k, p in enc.named_parameters()}, a.ema_decay) if a.ema_decay > 0 else None
    step, order, order_pos, passes = 0, [], 0, 0
    if a.resume:
        opt.load_state_dict(ck["optimizer"])
        step, order, order_pos, passes = int(ck["step"]), list(ck["sampler_order"]), int(ck["sampler_pos"]), int(ck["completed_passes"])
        random.setstate(ck["rng_python"]); torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        T.set_flow_rng_state(model, ck.get("rng_flow"))
        if ema is not None and ck.get("ema"):
            ema.shadow = {k: t.to(device).float() for k, t in ck["ema"].items()}
    del ck

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    config.update({"parent": parent, "model_sha256": model_sha, "tokenizer_sha256": tok_sha, "contract_revision": 2,
                   "kind": "encoder_only_holdout", "feature_version": 3 if a.arm.startswith("hybrid_v3") else 2,
                   "sources": {f"upbn/{n}": T.sha256(HERE / n) for n in ("train_access.py", "train.py", "encoder.py", "schema_v3.py", "phonetics_v2.py")},
                   "train_rows": len(train_items), "dev_rows": len(dev_items),
                   "train_manifest_sha256": T.sha256(a.train_manifest), "languages": sorted(langs),
                   "trainable_backbone_parameters": 0, "trainable_encoder_parameters": sum(p.numel() for p in params)})
    (a.out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n")
    (a.out / "cpe_config.json").write_text(json.dumps(enc.cfg.to_json(), ensure_ascii=False, indent=2) + "\n")
    t0 = time.time()

    def save(step_now: int) -> None:
        path = a.out / f"checkpoint_{step_now:06d}.pt"
        if path.exists():
            return
        payload = {"schema": T.CHECKPOINT_SCHEMA, "step": step_now, "model": model.state_dict(), "cpe": enc.state_dict(),
                   "cpe_config": enc.cfg.to_json(), "ema": ema.shadow if ema is not None else None,
                   "optimizer": opt.state_dict(), "sampler_order": order, "sampler_pos": order_pos, "completed_passes": passes,
                   "rng_python": random.getstate(), "rng_cpu": torch.get_rng_state(),
                   "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                   "rng_flow": T.flow_rng_state(model), "config": config, "parent": parent,
                   "exposure_rows": step_now * a.batch_size}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    history = []

    def evaluate(step_now: int) -> None:
        rec = {"step": step_now, "dev": T.eval_loss(model, enc, dev_items, a.batch_size, device, a.eval_seed)}
        history.append(rec)
        with (a.out / "progress.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")

    if step == 0:
        save(0)
        evaluate(0)
        torch.manual_seed(a.seed + 1)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(a.seed + 1)
    model.eval()      # frozen backbone: no train-mode behaviour anywhere in it
    enc.train()
    first_step = step
    while step < last_step:
        step += 1
        opt.param_groups[0]["lr"] = a.lr_encoder * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        idx: list[int] = []
        while len(idx) < a.batch_size:
            if order_pos >= len(order):
                order = list(range(len(train_items))); random.shuffle(order); order_pos, passes = 0, passes + 1
            take = order[order_pos:order_pos + a.batch_size - len(idx)]
            order_pos += len(take); idx.extend(take)
        opt.zero_grad(set_to_none=True)
        loss, m = T.native_loss(model, enc, T.collate([train_items[i] for i in idx], device), text_dropout=a.text_dropout,
                                voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
        opt.step()
        if ema is not None:
            ema.update(step)
        if step % 50 == 0 or step - first_step < 10:
            with (a.out / "train_telemetry.jsonl").open("a") as f:
                f.write(json.dumps({**m, "step": step, "grad_norm_encoder": gn, "elapsed_s": time.time() - t0}) + "\n")
        if step in save_steps:
            save(step)
        if step % a.eval_every == 0 or step == last_step:
            evaluate(step)
            model.eval(); enc.train()
    (a.out / "results.json").write_text(json.dumps(
        {"schema": "upb-native-access-result/1", "status": "COMPLETE" if step == a.steps else "STOPPED", "arm": a.arm,
         "steps": step, "elapsed_s": time.time() - t0, "parent": parent, "history": history, "config": config,
         "last_checkpoint": str(a.out / f"checkpoint_{step:06d}.pt")}, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": "COMPLETE", "arm": a.arm, "steps": step, "last": history[-1]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

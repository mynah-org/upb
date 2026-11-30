#!/usr/bin/env python3
"""Mixed-segmentation interface migration with frozen Unigram teacher distillation.

The teacher keeps the original SentencePiece sequence. The student receives a
stochastic mixture of original word pieces and canonical per-segment rows. The
student text table is expanded only for serialized missing rows and is
trainable at a low learning rate; optional lower transformer layers can learn
to read the new sequence. Target audio is never cropped at 8 seconds.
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
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn

from mixed_segmentation import MixedVocabulary, build_vocabulary, mixed_ids, unigram_ids
from phonetic_interface import canonical_segments, segment_base, tokenizer_initialization


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def read_rows(path: Path, limit: int) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()[:limit]]


def remap(rows: list[dict], root: Path) -> None:
    for row in rows:
        p = Path(row["audio"])
        if str(p).startswith("/root/upb-remote/"):
            row["audio"] = str(root / p.relative_to("/root/upb-remote"))


def load_audio(path: Path, convert_audio, sr: int, max_seconds: float, reject_long: bool = False) -> torch.Tensor:
    info = sf.info(str(path))
    if reject_long and info.duration > max_seconds:
        raise ValueError(f"row exceeds max_duration_sec={max_seconds}: {path} ({info.duration:.2f}s)")
    x, rate = sf.read(str(path), dtype="float32")
    if x.ndim == 2: x = x.mean(1)
    return convert_audio(torch.from_numpy(x)[None], rate, sr, 1).clamp(-1, 1)[:, :int(max_seconds * sr)]


def choose_prompt(row: dict, pool: list[dict], fallback_audio: Path | None) -> tuple[dict | None, str]:
    same = [x for x in pool if x["speaker"] == row["speaker"] and x["filename"] != row["filename"]
            and x["ipa"] != row["ipa"]]
    if same: return same[0], "same_speaker_different_text"
    if fallback_audio is not None:
        return {"audio": str(fallback_audio), "filename": "external_prompt", "speaker": "external"}, "external_fallback"
    return None, "dropped_no_nonleaking_prompt"


def cache_rows(rows: list[dict], pool: list[dict], tokenizer, mimi, convert_audio, device, root: Path,
               vocabulary: MixedVocabulary, seed: int, prompt_sec: float, max_seconds: float,
               fallback_audio: Path | None) -> tuple[list[dict], int, dict[str, int]]:
    cached, dropped, prompt_modes = [], 0, {"same_speaker_different_text": 0, "external_fallback": 0, "dropped_no_nonleaking_prompt": 0}
    for index, row in enumerate(rows):
        try:
            target = load_audio(Path(row["audio"]), convert_audio, 24000, max_seconds, reject_long=True)
            prompt_row, prompt_mode = choose_prompt(row, pool, fallback_audio)
            prompt_modes[prompt_mode] += 1
            if prompt_row is None:
                dropped += 1; continue
            prompt = load_audio(Path(prompt_row["audio"]), convert_audio, 24000, prompt_sec, reject_long=False)
        except (OSError, ValueError):
            dropped += 1; continue
        with torch.no_grad():
            lat = mimi.encode_to_latent(target[None].to(device)).float().cpu()[0]
            voice = mimi.encode_to_latent(prompt[None].to(device)).float().cpu()[0]
        rng = random.Random(seed + index * 7919)
        mixed, pieces, compact_words = mixed_ids(row["ipa"], tokenizer, vocabulary, rng)
        cached.append({"filename": row["filename"], "speaker": row["speaker"], "language": row["language"],
                       "lat": lat, "voice": voice, "teacher_tokens": torch.tensor(unigram_ids(row["ipa"], tokenizer), dtype=torch.long),
                       "student_tokens": torch.tensor(mixed, dtype=torch.long), "student_pieces": pieces,
                       "compact_words": compact_words, "segments": canonical_segments(row["ipa"]),
                       "prompt_mode": prompt_mode})
    return cached, dropped, prompt_modes


def batch(items: list[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    c = items[0]["lat"].shape[-1]; t = max(x["lat"].shape[0] for x in items) + 1; v = max(x["voice"].shape[0] for x in items)
    lat = torch.zeros(len(items), t, c, device=device); mask = torch.zeros(len(items), t, dtype=torch.bool, device=device)
    voice = torch.zeros(len(items), v, c, device=device); nv = []
    for i, x in enumerate(items):
        n, m = x["lat"].shape[0], x["voice"].shape[0]
        lat[i, :n] = x["lat"].to(device); mask[i, :n] = True  # final slot stays invalid: positive EOS target
        voice[i, :m] = x["voice"].to(device); nv.append(m)
    return lat, mask, voice, torch.tensor(nv, device=device), [x["teacher_tokens"].to(device) for x in items], [x["student_tokens"].to(device) for x in items]


def loss_step(model, items: list[dict], device: torch.device, distill_weight: float, flow_weight: float, eos_weight: float,
              student_tokens: list[torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    fl = model.flow_lm; lat, mask, voice, nv, teacher_tokens, cached_student = batch(items, device)
    student_tokens = cached_student if student_tokens is None else student_tokens
    normalized = (lat - fl.emb_mean) / fl.emb_std
    z_student = model.backbone_z(fl, normalized, student_tokens, voice, nv, cfg_dropout=False)
    with torch.no_grad(): z_teacher = model.backbone_z(model.distill_teacher, normalized, teacher_tokens, voice, nv, cfg_dropout=False)
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    denom = shifted.sum().clamp_min(1)
    distill = ((z_student - z_teacher).square().mean(-1) * shifted).sum() / denom
    eos_logits = fl.out_eos(z_student).squeeze(-1); is_eos = ~mask; is_eos[:, 0] = False
    eos = ((is_eos * F.softplus(-eos_logits) + ~is_eos * F.softplus(eos_logits)) * shifted).sum() / denom
    selected = z_student[mask]; targets = normalized[mask]; noise = torch.randn_like(targets)
    flow, _, _ = model.flow.loss(partial(fl.flow_net, selected), noise, targets); flow = flow.mean()
    total = distill_weight * distill + flow_weight * flow + eos_weight * eos
    return total, {"loss": float(total.detach()), "distill_mse": float(distill.detach()), "flow_loss": float(flow.detach()), "eos_loss": float(eos.detach())}


def evaluate(model, items: list[dict], device: torch.device, batch_size: int, weights: tuple[float, float, float]) -> dict:
    torch.manual_seed(424242); model.eval(); vals = []
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            # loss_step needs gradients for the student z; re-enable only locally
            with torch.enable_grad(): vals.append(loss_step(model, items[i:i + batch_size], device, *weights)[1])
    model.train(); return {k: sum(x[k] for x in vals) / len(vals) for k in vals[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True); ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-limit", type=int, default=212); ap.add_argument("--dev-limit", type=int, default=41)
    ap.add_argument("--steps", type=int, default=800); ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--compact-probability", type=float, default=0.5); ap.add_argument("--lower-layers", type=int, default=0)
    ap.add_argument("--fallback-prompt", type=Path, default=None,
                    help="explicit independent voice prompt when the manifest cannot provide a non-leaking same-speaker utterance")
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.pocket_root)); sys.path.insert(0, str(Path(__file__).parent))
    from pocket_tts.data.audio_utils import convert_audio
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models
    device = torch.device("cuda"); old_cwd = Path.cwd(); os.chdir(args.model_dir)
    try:
        tr, dv = read_rows(args.data_dir / "train.jsonl", args.train_limit), read_rows(args.data_dir / "dev.jsonl", args.dev_limit)
        root = args.data_dir.parent.parent; remap(tr + dv, root); pool = tr + dv
        ta = TrainArgs(model_config="model.yaml", start_from_pretrained=True, batch_size=args.batch_size, compile=False,
                       flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0, distill_cfg_coef=1.0,
                       eos_loss_weight=0.1, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw", lr=5e-5, weight_decay=0.0), sample_sentences=[])
        model, mimi, _ = build_models(ta); model, mimi = model.to(device), mimi.to(device)
        model.__dict__["distill_teacher"] = model.distill_teacher.to(device)
        model.eval(); mimi.eval()
        tokenizer = model.distill_teacher.conditioner.tokenizer; old_embed = model.flow_lm.conditioner.embed
        base_size = old_embed.num_embeddings; vocabulary = build_vocabulary([r["ipa"] for r in pool], tokenizer, base_size)
        # Expand the student's text LUT. Existing rows are copied exactly; new rows use the
        # historical row initializer for their canonical base, then all rows are trainable.
        new_embed = nn.Embedding(max(vocabulary.symbols.values(), default=base_size - 1) + 1, old_embed.embedding_dim, padding_idx=old_embed.padding_idx).to(device)
        with torch.no_grad():
            new_embed.weight[:base_size].copy_(old_embed.weight)
            for symbol, idx in vocabulary.symbols.items():
                if idx >= base_size: new_embed.weight[idx].copy_(tokenizer_initialization(tokenizer, old_embed.weight.detach(), segment_base(symbol.lstrip("▁")))[0])
        model.flow_lm.conditioner.embed = new_embed
        for p in model.flow_lm.parameters(): p.requires_grad_(False)
        new_embed.weight.requires_grad_(True)
        if args.lower_layers:
            for name, p in model.flow_lm.transformer.named_parameters():
                if any(name.startswith(f"layers.{i}.") for i in range(args.lower_layers)): p.requires_grad_(True)
        params = [p for p in model.flow_lm.parameters() if p.requires_grad]
        train, dropped_tr, prompt_tr = cache_rows(tr, pool, tokenizer, mimi, convert_audio, device, root, vocabulary, 20261201, 5.0, 30.0, args.fallback_prompt)
        dev, dropped_dv, prompt_dv = cache_rows(dv, pool, tokenizer, mimi, convert_audio, device, root, vocabulary, 20261217, 5.0, 30.0, args.fallback_prompt)
        if len(train) < args.batch_size or not dev: raise RuntimeError(f"insufficient rows train={len(train)} dev={len(dev)}")
        weights = (1.0, 0.1, 0.1); result = {"status": "COMPLETE", "representation": "mixed_unigram_canonical_segments",
                  "train_rows": len(train), "dev_rows": len(dev), "dropped_train": dropped_tr, "dropped_dev": dropped_dv,
                  "prompt_modes": {"train": prompt_tr, "dev": prompt_dv}, "fallback_prompt": str(args.fallback_prompt) if args.fallback_prompt else None,
                  "batch_size": args.batch_size, "steps": args.steps,
                  "compact_probability": args.compact_probability, "lower_layers": args.lower_layers,
                  "base_embedding_rows": base_size, "embedding_rows": new_embed.num_embeddings,
                  "vocabulary": vocabulary.symbols, "native_symbols": vocabulary.native,
                  "loss_weights": {"distill_mse": weights[0], "flow": weights[1], "eos": weights[2]}, "arms": {}}
        before = evaluate(model, dev, device, args.batch_size, weights); opt = torch.optim.AdamW(params, lr=5e-5, betas=(.9, .95), weight_decay=0.0)
        logs = []; started = time.time(); random.seed(20261201); model.train()
        for step in range(1, args.steps + 1):
            random.shuffle(train); items = train[:args.batch_size]
            # Re-sample mixed/unigram choice while retaining the same serialized vocabulary.
            student = []
            for x in items:
                ids, _, _ = mixed_ids(next(r["ipa"] for r in pool if r["filename"] == x["filename"]), tokenizer, vocabulary, random, args.compact_probability)
                student.append(torch.tensor(ids, dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True); loss, metrics = loss_step(model, items, device, *weights, student); loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step()
            if step in (1, 100, 250, 500, args.steps): logs.append({"step": step, **metrics, "grad_norm": grad})
        after = evaluate(model, dev, device, args.batch_size, weights)
        payload = {name: p.detach().cpu() for name, p in model.flow_lm.state_dict().items() if name == "conditioner.embed.weight" or any(name.startswith(f"transformer.layers.{i}.") for i in range(args.lower_layers))}
        safetensors.torch.save_file(payload, str(args.out / "mixed_interface.safetensors"))
        result["before_dev"], result["after_dev"], result["logs"] = before, after, logs
        result["trainable_parameters"] = sum(p.numel() for p in params); result["checkpoint"] = str(args.out / "mixed_interface.safetensors"); result["checkpoint_sha256"] = sha256(args.out / "mixed_interface.safetensors")
        result["interpretation"] = "Mixed-segmentation student trained against frozen original-Unigram teacher z with explicit flow/EOS anchors; free-running retention and phonetic promotion remain pending."
        (args.out / "interface_contract.json").write_text(json.dumps({"representation": result["representation"], "vocabulary": vocabulary.symbols, "native_symbols": vocabulary.native, "base_embedding_rows": base_size}, ensure_ascii=False, indent=2) + "\n")
    finally: os.chdir(old_cwd)
    (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"status": result["status"], "train_rows": result["train_rows"], "dev_rows": result["dev_rows"], "trainable_parameters": result["trainable_parameters"]}, indent=2))


if __name__ == "__main__": main()

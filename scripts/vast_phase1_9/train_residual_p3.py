#!/usr/bin/env python3
"""Small whole-utterance residual pilots using the official LSD objective.

No word timestamps are fabricated.  The residual is routed from IPA character
spans to tokenizer offsets, while the official flow/EOS loss covers every valid
audio frame.  This is intentionally an exploratory acquisition experiment.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import scipy.io.wavfile
import safetensors.torch
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from pocket_tts.models.text_chunking import prepare_text_prompt  # noqa: E402
from pocket_tts import TTSModel  # noqa: E402
from training.args import TrainArgs, FlowArgs, OptimArgs  # noqa: E402
from training.modules.builders import build_models  # noqa: E402

ROOT = Path("/root/upb-remote")
DATA = ROOT / "datasets/microcorpus"
MODEL_DIR = ROOT / "hf_v3"
OUT = ROOT / "artifacts/p3_residual"
SR = 24000


def load_rows(split: str = "train") -> list[dict]:
    return [json.loads(x) for x in (DATA / f"{split}.jsonl").read_text().splitlines()]


def active_mask(tokenizer, text: str, target: str = "r") -> torch.Tensor:
    """Map pre-tokenization IPA spans to actual BPE/byte token positions."""
    enc = tokenizer.tokenizer.encode(text)
    mask = torch.zeros(len(enc.ids), dtype=torch.bool)
    spans = [(i, i + 1) for i, ch in enumerate(text) if ch == target]
    for j, (start, end) in enumerate(enc.offsets):
        mask[j] = any(start < b and end > a for a, b in spans)
    return mask


def cache_examples(model, mimi, rows: list[dict], tokenizer, device: torch.device) -> list[dict]:
    cached = []
    with torch.no_grad():
        for row in rows:
            # FLEURS test WAVs are IEEE-float WAVs (format 3); use soundfile
            # explicitly because Pocket-TTS's fast built-in reader accepts only
            # PCM16 when the sample width happens to be 2.
            arr, sr = sf.read(row["audio"], dtype="float32")
            audio = torch.from_numpy(arr if arr.ndim == 2 else arr[None, :])
            if audio.ndim == 2 and audio.shape[0] != 1:
                audio = audio.mean(dim=0, keepdim=True)
            audio = convert_audio(audio, sr, SR, 1).clamp(-1, 1)
            # Explicit utterance-level setup: target is the complete recording;
            # prompt is a fixed prefix and is not claimed to be a word boundary.
            target = audio[:, : min(audio.shape[-1], 10 * SR)]
            prompt = audio[:, : min(audio.shape[-1], int(1.5 * SR))]
            lat = mimi.encode_to_latent(target[None].to(device)).float().cpu()
            voice = mimi.encode_to_latent(prompt[None].to(device)).float().cpu()
            tokens = torch.tensor(tokenizer.encode(row["ipa"]), dtype=torch.long)
            mask = active_mask(tokenizer, row["ipa"], "r")
            if bool(mask.any()):
                cached.append({"row": row, "lat": lat, "voice": voice, "tokens": tokens, "route": mask, "frames": int(lat.shape[1])})
    return cached


def run_pilot(name: str, train_rows: list[dict], steps: int, seed: int) -> dict:
    os.chdir(MODEL_DIR)
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path(f"/tmp/upb-{name}"), batch_size=1, grad_accum_steps=1, max_steps=steps, compile=False, flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args)
    device = torch.device("cuda")
    model, mimi = model.to(device), mimi.to(device)
    model.train(); mimi.eval()
    tok = model.flow_lm.conditioner.tokenizer
    cached = cache_examples(model, mimi, train_rows, tok, device)
    if not cached:
        raise RuntimeError(f"no {name} rows with routed r positions")
    residual = nn.Parameter(torch.zeros(model.flow_lm.conditioner.embed.embedding_dim, device=device))
    original = model.flow_lm.conditioner.forward
    current_route = None

    def routed(tokens):
        y = original(tokens)
        if current_route is None:
            return y
        return y + current_route.to(y.device, y.dtype)[:, :, None] * residual[None, None, :]

    model.flow_lm.conditioner.forward = routed
    opt = torch.optim.AdamW([residual], lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(seed)
    losses, grads, exposures = [], [], []
    t0 = time.time()
    for step in range(steps):
        ex = cached[rng.randrange(len(cached))]
        current_route = ex["route"][None]
        lat = ex["lat"].to(device)
        voice = ex["voice"].to(device)
        tokens = [ex["tokens"]]
        valid = torch.ones(lat.shape[:2], dtype=torch.bool, device=device)
        opt.zero_grad(set_to_none=True)
        loss, metrics = model(lat, valid, tokens, voice, num_voice_prompt_frames=torch.tensor([voice.shape[1]], device=device))
        loss.backward()
        g = float(residual.grad.norm().detach()) if residual.grad is not None else 0.0
        opt.step()
        losses.append(float(loss.detach())); grads.append(g); exposures.append({"step": step + 1, "frames": ex["frames"], "active_tokens": int(ex["route"].sum()), "language": ex["row"]["language"], "kind": ex["row"]["kind"]})
        if (step + 1) % 10 == 0:
            print(name, step + 1, round(losses[-1], 4), round(g, 4), flush=True)
    pack = OUT / name
    pack.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file({"residual": residual.detach().cpu()}, str(pack / "residual.safetensors"))
    result = {"name": name, "steps": steps, "seed": seed, "trainable_parameters": int(residual.numel()), "rows": len(cached), "language_counts": {x: sum(e["row"]["language"] == x for e in cached) for x in sorted({e["row"]["language"] for e in cached})}, "loss_first10_mean": sum(losses[:10]) / min(10, len(losses)), "loss_last10_mean": sum(losses[-10:]) / min(10, len(losses)), "grad_mean": sum(grads) / len(grads), "grad_max": max(grads), "residual_norm": float(residual.detach().norm()), "elapsed_s": time.time() - t0, "peak_cuda_gib": torch.cuda.max_memory_allocated() / 1024**3, "effective_supervision": "whole utterance valid-frame LSD/EOS loss; residual activated only on IPA r token spans; no phone-level alignment", "exposure": exposures}
    (pack / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    del model, mimi
    torch.cuda.empty_cache()
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows("train")
    es = [r for r in rows if r["language"] == "es" and r["kind"] == "trill"]
    both = [r for r in rows if r["language"] in ("es", "it") and r["kind"] == "trill"]
    # Matched-size pilots: Spanish-specific vs shared across Spanish+Italian.
    rng = random.Random(20261129)
    rng.shuffle(es); rng.shuffle(both)
    es, both = es[: min(60, len(es))], both[: min(60, len(both))]
    results = [run_pilot("es_specific_100", es, 100, 11), run_pilot("shared_es_it_100", both, 100, 11)]
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

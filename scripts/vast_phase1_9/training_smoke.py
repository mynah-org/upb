#!/usr/bin/env python3
"""Lifecycle-only check of the official LSD training objective on one real WAV."""
import os
import time
from pathlib import Path

import torch
from pocket_tts.data.audio import audio_read
from training.args import TrainArgs, FlowArgs, OptimArgs
from training.modules.builders import build_models


def main() -> None:
    os.chdir("/root/upb-remote/hf_v3")
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-train-smoke"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    t0 = time.time()
    model, mimi, _ = build_models(args)
    print("built_s", time.time() - t0, "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    device = torch.device("cuda")
    model, mimi = model.to(device), mimi.to(device)
    model.train(); mimi.eval()
    audio, sr = audio_read("/root/upb-remote/voices/alba-mackenna/casual.wav")
    audio = audio.to(device)
    lat = mimi.encode_to_latent(audio[None])
    voice = mimi.encode_to_latent(audio[None, ..., : audio.shape[-1] // 2])
    print("sample_rate", sr, "lat", tuple(lat.shape), "voice", tuple(voice.shape), flush=True)
    tok = model.flow_lm.conditioner.tokenizer
    text = [torch.tensor(tok.encode("ˈpero"), device=device)]
    mask = torch.ones(lat.shape[:2], dtype=torch.bool, device=device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    loss, metrics = model(lat, mask, text, voice, num_voice_prompt_frames=torch.tensor([voice.shape[1]], device=device))
    print("loss", float(loss), {k: float(v) for k, v in metrics.items()}, flush=True)
    loss.backward()
    grad_sum = sum(float(p.grad.norm()) for p in model.parameters() if p.grad is not None)
    print("grad_sum", grad_sum, flush=True)
    opt.step()
    print("step_ok peak_gib", torch.cuda.max_memory_allocated() / (1024**3), flush=True)


if __name__ == "__main__":
    main()

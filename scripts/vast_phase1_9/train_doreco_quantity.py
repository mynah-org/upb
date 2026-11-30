#!/usr/bin/env python3
"""Matched frozen-residual training on DoReCo phone spans.

The target is the independently annotated English DoReCo /i:/ phone.  Training
uses complete annotated utterances, exact target-phone latent bands and keeps
the official EOS term unchanged.  It is an acquisition pilot, not a release
run.
"""
from __future__ import annotations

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

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from training.args import FlowArgs, OptimArgs, TrainArgs  # noqa: E402
from training.modules.builders import build_models  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
DATA = ROOT / "datasets/doreco_quantity/metadata.jsonl"
OUT = ROOT / "artifacts/phase5_quantity_train"
SR = 24000
FRAME_RATE = 12.5


def load_rows() -> list[dict]:
    return [json.loads(x) for x in DATA.read_text().splitlines()]


def audio(path: str) -> torch.Tensor:
    arr, sr = sf.read(path, dtype="float32")
    if arr.ndim == 2: arr = arr.mean(axis=1)
    return convert_audio(torch.from_numpy(arr)[None, :], sr, SR, 1).clamp(-1, 1)


def token_route(tokenizer, text: str) -> torch.Tensor:
    spans = []
    start = 0
    while True:
        pos = text.find("iː", start)
        if pos < 0: break
        spans.append((pos, pos + 2)); start = pos + 2
    enc = tokenizer.tokenizer.encode(text)
    return torch.tensor([any(a < e and b > s for s, e in spans) for a, b in enc.offsets], dtype=torch.bool)


def cache(model, mimi, tokenizer, rows: list[dict], device: torch.device) -> list[dict]:
    prompts = {r["speaker"]: [p for p in rows if p["speaker"] == r["speaker"] and p["id"] != r["id"]] for r in rows}
    out = []
    with torch.no_grad():
        for row in rows:
            targets = [t for t in row["targets"] if t["type"] == "long"]
            if not targets: continue
            others = prompts[row["speaker"]]
            if not others: continue
            prompt_row = others[0]
            lat = mimi.encode_to_latent(audio(row["audio"])[None].to(device)).float().cpu()
            voice = mimi.encode_to_latent(audio(prompt_row["audio"])[:, : int(1.5 * SR)][None].to(device)).float().cpu()
            frame_mask = torch.zeros(lat.shape[1], dtype=torch.float32)
            for t in targets:
                lo = max(0, int(float(t["start_s"]) * FRAME_RATE) - 1)
                hi = min(lat.shape[1], int(float(t["end_s"]) * FRAME_RATE) + 2)
                frame_mask[lo:hi] = 1.0
            route = token_route(tokenizer, row["ipa"])
            if route.any() and frame_mask.any():
                out.append({"row": row, "lat": lat, "voice": voice, "tokens": torch.tensor(tokenizer.encode(row["ipa"]), dtype=torch.long), "route": route, "frame_mask": frame_mask, "prompt_id": prompt_row["id"]})
    return out


def train_arm(name: str, alpha: float, examples: list[dict], steps: int = 300, seed: int = 11) -> dict:
    os.chdir(MODEL_DIR)
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path(f"/tmp/upb-{name}"), batch_size=1, grad_accum_steps=1, max_steps=steps, compile=False, flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args)
    device = torch.device("cuda"); model, mimi = model.to(device), mimi.to(device)
    model.train(); mimi.eval()
    for p in model.parameters(): p.requires_grad_(False)
    residual = nn.Parameter(torch.zeros(model.flow_lm.conditioner.embed.embedding_dim, device=device))
    original = model.flow_lm.conditioner.forward; current_route = None

    def routed(tokens):
        y = original(tokens)
        if current_route is None or tokens.shape[1] == 0: return y
        return y + current_route.to(y.device, y.dtype)[:, :, None] * residual[None, None, :]

    model.flow_lm.conditioner.forward = routed
    opt = torch.optim.AdamW([residual], lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(seed); logs = []; t0 = time.time()
    for step in range(steps):
        ex = examples[rng.randrange(len(examples))]; current_route = ex["route"][None]
        lat = ex["lat"].to(device); voice = ex["voice"].to(device); tokens = [ex["tokens"].to(device)]
        valid = torch.ones(lat.shape[:2], dtype=torch.bool, device=device)
        opt.zero_grad(set_to_none=True)
        normalized = (lat - model.flow_lm.emb_mean) / model.flow_lm.emb_std
        z = model.backbone_z(model.flow_lm, normalized, tokens, voice, torch.tensor([voice.shape[1]], device=device), cfg_dropout=True)
        sel_z, sel_target = z[valid], normalized[valid]
        noise = torch.randn_like(sel_target)
        values, _, _ = model.flow.loss(partial(model.flow_lm.flow_net, sel_z), noise, sel_target)
        w = 1.0 + (alpha - 1.0) * ex["frame_mask"].to(device)
        wb = w.unsqueeze(0)
        flow_loss = (values * wb[valid]).sum() / wb[valid].sum().clamp(min=1)
        is_eos = ~valid; is_eos[:, 0] = False
        shifted = torch.cat([valid[:, :1], valid[:, :-1]], dim=1)
        eos_logits = model.flow_lm.out_eos(z).squeeze(-1)
        eos_loss = ((is_eos * F.softplus(-eos_logits) + ~is_eos * F.softplus(eos_logits)) * shifted).sum() / shifted.sum().clamp(min=1)
        loss = flow_loss + model.args.eos_loss_weight * eos_loss
        loss.backward(); grad = float(residual.grad.norm()); opt.step()
        if step < 3 or (step + 1) % 50 == 0:
            logs.append({"step": step + 1, "loss": float(loss.detach()), "flow_loss": float(flow_loss.detach()), "eos_loss": float(eos_loss.detach()), "grad_norm": grad, "residual_norm": float(residual.detach().norm()), "target_frames": int(ex["frame_mask"].sum()), "target_tokens": int(ex["route"].sum()), "row_id": ex["row"]["id"], "prompt_id": ex["prompt_id"]})
    pack = OUT / name; pack.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file({"residual": residual.detach().cpu()}, str(pack / "residual.safetensors"))
    result = {"name": name, "alpha": alpha, "steps": steps, "rows": len(examples), "speaker_train": sorted({x["row"]["speaker"] for x in examples}), "trainable_parameters": int(residual.numel()), "elapsed_update_s": time.time() - t0, "peak_cuda_gib": torch.cuda.max_memory_allocated() / 1024**3, "residual_norm_final": float(residual.detach().norm()), "logs": logs, "effective_supervision": "DoReCo phone-level /i:/ spans mapped to 12.5 Hz latent frames; full utterance plus unchanged EOS; independent same-speaker prompt", "limitation": "English /ɪ/ vs /i:/ positive control; no transfer claim"}
    (pack / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    del model, mimi; torch.cuda.empty_cache()
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); rows = load_rows(); train = [r for r in rows if r["split"] == "train"]
    os.chdir(MODEL_DIR)
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-p5-cache"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args); device = torch.device("cuda"); model, mimi = model.to(device), mimi.to(device); model.eval(); mimi.eval()
    examples = cache(model, mimi, model.flow_lm.conditioner.tokenizer, train, device); del model, mimi; torch.cuda.empty_cache()
    if len(examples) < 10: raise RuntimeError(f"too few cached examples {len(examples)}")
    random.Random(20261129).shuffle(examples); examples = examples[:80]
    results = [train_arm("global_alpha1_300", 1.0, examples), train_arm("local_phone_alpha8_300", 8.0, examples)]
    (OUT / "summary.json").write_text(json.dumps({"status": "COMPLETE", "cached_examples": len(examples), "results": results}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__": main()

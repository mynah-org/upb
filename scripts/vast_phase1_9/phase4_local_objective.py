#!/usr/bin/env python3
"""Contract/unit probe for localized frame weighting around official LSD.

The test deliberately uses a synthetic frame band for the weighting contract;
it does not claim that the band is a phone alignment.  Real word/phone spans
must be supplied by a separately validated aligner before training promotion.
"""
from __future__ import annotations

import json
import os
import sys
from functools import partial
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts import TTSModel  # noqa: E402
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402
from training.args import FlowArgs, OptimArgs, TrainArgs  # noqa: E402
from training.modules.builders import build_models  # noqa: E402

ROOT = Path("/root/upb-remote")
MODEL_DIR = ROOT / "hf_v3"
DATA = ROOT / "datasets/microcorpus/train.jsonl"
OUT = ROOT / "artifacts/phase4_local_objective"
SR = 24000


def row() -> dict:
    for line in DATA.read_text().splitlines():
        r = json.loads(line)
        if r["language"] == "es" and r.get("n_r", 0) > 0:
            return r
    raise RuntimeError("no routed row")


def load_audio(path: str) -> torch.Tensor:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    return convert_audio(torch.from_numpy(x)[None, :], sr, SR, 1).clamp(-1, 1)


def local_forward(model, latents, valid, text_tokens, voice, local_weights=None):
    fl = model.flow_lm
    normalized = (latents - fl.emb_mean) / fl.emb_std
    z = model.backbone_z(fl, normalized, text_tokens, voice, torch.tensor([voice.shape[1]], device=latents.device), cfg_dropout=False)
    is_eos = ~valid
    is_eos[:, 0] = False
    eos_logits = fl.out_eos(z).squeeze(-1)
    shifted = torch.cat([valid[:, :1], valid[:, :-1]], dim=1)
    eos_loss = (is_eos * F.softplus(-eos_logits) + ~is_eos * F.softplus(eos_logits))
    eos_loss = (eos_loss * shifted).sum() / shifted.sum().clamp(min=1)
    sel_z = z[valid]
    sel_target = normalized[valid]
    noise = torch.randn_like(sel_target)
    flow_values, metrics, _ = model.flow.loss(partial(fl.flow_net, sel_z), noise, sel_target)
    weights = torch.ones_like(flow_values) if local_weights is None else local_weights[valid]
    flow_loss = (flow_values * weights).sum() / weights.sum().clamp(min=1)
    return flow_loss + model.args.eos_loss_weight * eos_loss, {"flow_loss": flow_loss.detach(), "eos_loss": eos_loss.detach()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(MODEL_DIR)
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-p4-local"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args)
    device = torch.device("cuda")
    model, mimi = model.to(device), mimi.to(device)
    model.eval(); mimi.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    r = row()
    audio = load_audio(r["audio"])
    with torch.no_grad():
        lat = mimi.encode_to_latent(audio[None].to(device)).float()
        voice = mimi.encode_to_latent(audio[:, : min(audio.shape[-1], int(1.5 * SR))][None].to(device)).float()
    tokens = torch.tensor(model.flow_lm.conditioner.tokenizer.encode(r["ipa"]), dtype=torch.long, device=device)[None]
    valid = torch.ones(lat.shape[:2], dtype=torch.bool, device=device)
    # Keep an invalid tail frame to exercise the original EOS/valid masking.
    valid[:, -1] = False
    weights = torch.ones(lat.shape[:2], device=device)
    weights[:, 10:20] = 3.0
    with torch.random.fork_rng(devices=[device.index or 0]):
        torch.manual_seed(20261129)
        original, original_metrics = model(lat, valid, [tokens[0]], voice, num_voice_prompt_frames=torch.tensor([voice.shape[1]], device=device))
    with torch.random.fork_rng(devices=[device.index or 0]):
        torch.manual_seed(20261129)
        disabled, disabled_metrics = local_forward(model, lat, valid, [tokens[0]], voice, None)
    residual = nn.Parameter(torch.zeros(model.flow_lm.conditioner.embed.embedding_dim, device=device))
    original_conditioner = model.flow_lm.conditioner.forward
    route = torch.zeros(tokens.shape[1], dtype=torch.bool, device=device)
    route[: max(1, tokens.shape[1] // 8)] = True

    def routed(token_batch):
        y = original_conditioner(token_batch)
        if token_batch.shape[1] == 0:
            return y
        return y + route[: token_batch.shape[1]][None, :, None].to(y.dtype) * residual[None, None, :]

    model.flow_lm.conditioner.forward = routed
    train_loss, _ = local_forward(model, lat, valid, [tokens[0]], voice, weights)
    train_loss.backward()
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    result = {
        "status": "COMPLETE", "row": {k: r[k] for k in ("language", "filename", "ipa")},
        "latent_frames": int(lat.shape[1]), "valid_frames": int(valid.sum()),
        "synthetic_weighted_band": [10, 20], "weight": 3.0,
        "disabled_loss_abs_delta": float((original - disabled).abs()),
        "disabled_flow_abs_delta": float((original_metrics["flow_loss"] - disabled_metrics["flow_loss"]).abs()),
        "weighted_loss": float(train_loss.detach()),
        "residual_grad_norm": float(residual.grad.norm()),
        "residual_only_trainable_names": trainable,
        "all_shared_parameters_frozen": not trainable,
        "interpretation": "contract probe only; synthetic band is not an acoustic phone alignment",
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

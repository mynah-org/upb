#!/usr/bin/env python3
"""Track B/C: explicit phone-timeline conditioning inside Pocket flow.

The backbone and Mimi stay frozen. A small module maps phone identity,
quantity, progress and duration to a per-frame flow-conditioning residual.
Training uses DoReCo phone spans; deployment diagnostics use only a
text-derived deterministic timeline, never reference timestamps.
"""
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

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts.data.audio_utils import convert_audio
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
MODEL = ROOT / "hf_v3"
DATA = Path(os.environ.get("UPB_TIMELINE_DATA", str(ROOT / "datasets/doreco_beja_quantity")))
OUT = Path(os.environ.get("UPB_TIMELINE_OUT", str(ROOT / "artifacts/phase8_timeline_conditioner")))
TARGETS = set(os.environ.get("UPB_TIMELINE_TARGETS", "a,a:").split(","))
SR = 24000
FPS = 12.5


def audio(path):
    path = str(path).replace("/root/upb-remote", str(ROOT))
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(1)
    return convert_audio(torch.from_numpy(x)[None, :], sr, SR, 1).clamp(-1, 1)


def maps(rows):
    symbols = sorted({p["xsampa"] for row in rows for p in row["phones"]})
    bases = sorted({p["xsampa"].rstrip(":") for row in rows for p in row["phones"]})
    return {x: i + 2 for i, x in enumerate(symbols)}, {x: i + 2 for i, x in enumerate(bases)}


def timeline(row, atomic_to_id, base_to_id, frames):
    atom = torch.zeros(frames, dtype=torch.long)
    base = torch.zeros(frames, dtype=torch.long)
    progress = torch.zeros(frames)
    duration = torch.zeros(frames)
    quantity = torch.zeros(frames)
    target = torch.zeros(frames)
    for phone in row["phones"]:
        start, end = float(phone["start_s"]), float(phone["end_s"])
        lo = max(0, int(start * FPS)); hi = min(frames, max(lo + 1, int(end * FPS + 0.999)))
        xs = phone["xsampa"]; base_xs = xs.rstrip(":")
        for frame in range(lo, hi):
            center = (frame + 0.5) / FPS
            atom[frame] = atomic_to_id.get(xs, 1)
            base[frame] = base_to_id.get(base_xs, 1)
            progress[frame] = min(1.0, max(0.0, (center - start) / max(1e-5, end - start)))
            duration[frame] = torch.log1p(torch.tensor(max(0.0, end - start) * FPS))
            quantity[frame] = float(xs.endswith(":"))
            target[frame] = float(xs in TARGETS)
    terminal = torch.zeros(frames)
    if frames:
        terminal[-1] = 1.0
    return {"atom": atom, "base": base, "progress": progress, "duration": duration, "quantity": quantity, "target": target, "terminal": terminal}


class TimelineConditioner(nn.Module):
    def __init__(self, n_ids, factorized):
        super().__init__()
        self.factorized = factorized
        self.embedding = nn.Embedding(n_ids, 64)
        in_dim = 64 + (8 if factorized else 8) + 4
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.SiLU(), nn.Linear(256, 1024))
        self.terminal_head = nn.Sequential(nn.Linear(1024, 1))
        # Nonzero but small output initialization keeps gradients alive while
        # making the initial intervention negligible relative to the backbone.
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.terminal_head[0].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.terminal_head[0].bias)

    def forward(self, f):
        if self.factorized:
            emb = self.embedding(f["base"])
            q = f["quantity"][..., None].repeat_interleave(8, -1)
        else:
            emb = self.embedding(f["atom"])
            q = f["quantity"][..., None].repeat_interleave(8, -1)
        aux = torch.stack([f["progress"], f["duration"], f["quantity"], f["target"]], dim=-1)
        flow_delta = self.net(torch.cat([emb, q, aux], dim=-1))
        return flow_delta, self.terminal_head(flow_delta)


def cache(rows, mimi, model, atomic_to_id, base_to_id, device):
    prompts = {r["id"]: next((p for p in rows if p["speaker"] == r["speaker"] and p["id"] != r["id"]), None) for r in rows}
    out = []
    with torch.no_grad():
        for row in rows:
            prompt = prompts[row["id"]]
            if prompt is None:
                continue
            lat = mimi.encode_to_latent(audio(row["audio"])[None].to(device)).float().cpu()
            voice = mimi.encode_to_latent(audio(prompt["audio"])[:, : int(1.5 * SR)][None].to(device)).float().cpu()
            out.append({"row": row, "lat": lat, "voice": voice, "tokens": torch.tensor(model.flow_lm.conditioner.tokenizer.encode(row["ipa"]), dtype=torch.long), "feat": timeline(row, atomic_to_id, base_to_id, lat.shape[1])})
    return out


def train_arm(name, factorized, train, test, model, device, atomic_to_id, base_to_id):
    net = TimelineConditioner((len(base_to_id) if factorized else len(atomic_to_id)) + 2, factorized).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=1e-4)
    rng = random.Random(20261129); logs = []; start = time.time()
    steps = int(os.environ.get("UPB_TIMELINE_STEPS", "800"))
    penalty_weight = float(os.environ.get("UPB_TIMELINE_DELTA_PENALTY", "0"))
    suffix = os.environ.get("UPB_TIMELINE_SUFFIX", str(steps))
    for step in range(1, steps + 1):
        ex = train[rng.randrange(len(train))]
        lat = ex["lat"].to(device); voice = ex["voice"].to(device); tokens = [ex["tokens"].to(device)]
        valid = torch.ones(lat.shape[:2], dtype=torch.bool, device=device)
        norm = (lat - model.flow_lm.emb_mean) / model.flow_lm.emb_std
        with torch.no_grad():
            z = model.backbone_z(model.flow_lm, norm, tokens, voice, torch.tensor([voice.shape[1]], device=device), cfg_dropout=False)
        feat = {k: v[None].to(device) for k, v in ex["feat"].items()}
        flow_delta, terminal_delta = net(feat)
        delta = flow_delta * feat["target"][..., None]
        zc = z + delta
        values, _, _ = model.flow.loss(partial(model.flow_lm.flow_net, zc[valid]), torch.randn_like(norm[valid]), norm[valid])
        weights = 1 + 7 * feat["target"][0]
        flow_loss = (values * weights.unsqueeze(0)[valid]).sum() / weights.unsqueeze(0)[valid].sum().clamp(min=1)
        eos_logits = model.flow_lm.out_eos(zc).squeeze(-1) + terminal_delta.squeeze(-1)
        eos_mode = os.environ.get("UPB_TIMELINE_EOS_MODE", "terminal")
        if eos_mode == "preserve":
            eos_target = model.flow_lm.out_eos(z).detach().squeeze(-1)
            eos_loss = F.mse_loss(eos_logits, eos_target)
        else:
            eos_target = torch.zeros_like(eos_logits)
            eos_target[:, -1] = 1.0
            eos_loss = F.binary_cross_entropy_with_logits(eos_logits, eos_target)
        delta_penalty = delta.square().sum(dim=-1).mul(feat["target"]).sum() / feat["target"].sum().clamp(min=1)
        eos_weight = float(os.environ.get("UPB_TIMELINE_EOS_WEIGHT", "0.1"))
        loss = flow_loss + eos_weight * eos_loss + penalty_weight * delta_penalty
        optimizer.zero_grad(set_to_none=True); loss.backward(); grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)); optimizer.step()
        if step in (1, 100, 300, 500, 800, steps): logs.append({"step": step, "loss": float(loss.detach()), "flow_loss": float(flow_loss.detach()), "eos_loss": float(eos_loss.detach()), "eos_mode": eos_mode, "eos_weight": eos_weight, "delta_penalty": float(delta_penalty.detach()), "grad_norm": grad, "delta_norm": float(delta.detach().norm()), "target_frames": int(feat["target"].sum())})
    ck = OUT / f"{name}_{suffix}.safetensors"; safetensors.torch.save_file(net.state_dict(), str(ck))
    return {"factorized": factorized, "parameters": sum(p.numel() for p in net.parameters()), "steps": steps, "delta_penalty_weight": penalty_weight, "elapsed_s": time.time() - start, "logs": logs, "checkpoint": str(ck), "sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (DATA / "metadata_fullphones.jsonl").read_text().splitlines()]
    atomic_to_id, base_to_id = maps(rows)
    train_rows = [r for r in rows if r["split"] == "train"]; test_rows = [r for r in rows if r["split"] == "test"]
    os.chdir(MODEL); device = torch.device("cuda")
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-p8-timeline"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args)
    model, mimi = model.to(device).eval(), mimi.to(device).eval()
    train = cache(train_rows, mimi, model, atomic_to_id, base_to_id, device); test = cache(test_rows, mimi, model, atomic_to_id, base_to_id, device)
    for p in model.parameters(): p.requires_grad_(False)
    result = {"status": "COMPLETE", "train_rows": len(train), "test_rows": len(test), "backbone_frozen": True, "arms": {}}
    for factorized, name in ((False, "atomic"), (True, "factorized")):
        result["arms"][name] = train_arm(name, factorized, train, test, model, device, atomic_to_id, base_to_id)
    result["interpretation"] = "Explicit timeline flow-conditioning pilot; training uses real phone spans, inference diagnostic must use deterministic text-derived plans. Free-running phonetic promotion still requires calibrated generated evaluation."
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()

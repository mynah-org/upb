#!/usr/bin/env python3
"""Contextual phone-occupancy pilot for the migrated Pocket timeline path.

New intervention: current phone identity is accompanied by the previous and
next phone identities. The backbone remains frozen. Real phone timestamps are
used only for training; free-running probes use a text-derived plan.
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
from torch import nn

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
sys.path[:0] = [
    str(ROOT / ".work/upb-remote"),
    str(Path(__file__).parent),
    os.environ.get("UPB_POCKET", "/root/upb-pocket-tts"),
]
from pocket_tts.data.audio_utils import convert_audio
from pocket_tts import TTSModel
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
from train_timeline_conditioner import audio, cache, maps, timeline

MODEL = ROOT / "hf_v3"
DATA = ROOT / "datasets/doreco_beja_quantity"
OUT = Path(os.environ.get("UPB_CONTEXT_OUT", str(ROOT.parent / "worker-a")))
FPS = 12.5
SR = 24000


def context_features(row, atomic_to_id, base_to_id, frames):
    f = timeline(row, atomic_to_id, base_to_id, frames)
    prev = torch.zeros(frames, dtype=torch.long)
    nxt = torch.zeros(frames, dtype=torch.long)
    spans = []
    for phone in row["phones"]:
        lo = max(0, int(float(phone["start_s"]) * FPS))
        hi = min(frames, max(lo + 1, int(float(phone["end_s"]) * FPS + 0.999)))
        spans.append((lo, hi, base_to_id.get(phone["xsampa"].rstrip(":"), 1)))
    for i, (lo, hi, _) in enumerate(spans):
        p = spans[i - 1][2] if i else 1
        n = spans[i + 1][2] if i + 1 < len(spans) else 1
        prev[lo:hi] = p
        nxt[lo:hi] = n
    f["prev"] = prev
    f["next"] = nxt
    return f


class ContextConditioner(nn.Module):
    def __init__(self, n_ids):
        super().__init__()
        self.embedding = nn.Embedding(n_ids, 64)
        self.net = nn.Sequential(nn.Linear(64 * 3 + 8 + 4, 256), nn.SiLU(), nn.Linear(256, 1024))
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f):
        emb = torch.cat([self.embedding(f[k]) for k in ("base", "prev", "next")], dim=-1)
        q = f["quantity"][..., None].repeat_interleave(8, -1)
        aux = torch.stack([f["progress"], f["duration"], f["quantity"], f["target"]], dim=-1)
        return self.net(torch.cat([emb, q, aux], dim=-1))


def train_arm(net, train, model, device, steps):
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=1e-4)
    rng = random.Random(20261129)
    logs = []
    started = time.time()
    for step in range(1, steps + 1):
        ex = train[rng.randrange(len(train))]
        lat = ex["lat"].to(device); voice = ex["voice"].to(device)
        tokens = [ex["tokens"].to(device)]
        norm = (lat - model.flow_lm.emb_mean) / model.flow_lm.emb_std
        with torch.no_grad():
            z = model.backbone_z(model.flow_lm, norm, tokens, voice, torch.tensor([voice.shape[1]], device=device), cfg_dropout=False)
        feat = {k: v[None].to(device) for k, v in ex["feat"].items()}
        delta = net(feat) * feat["target"][..., None]
        values, _, _ = model.flow.loss(partial(model.flow_lm.flow_net, z + delta), torch.randn_like(norm), norm)
        weights = 1 + 7 * feat["target"]
        loss = (values * weights).sum() / weights.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)); opt.step()
        if step in (1, 100, 300, steps):
            logs.append({"step": step, "loss": float(loss.detach()), "grad_norm": grad, "delta_norm": float(delta.detach().norm()), "target_frames": int(feat["target"].sum())})
    return logs, time.time() - started


def free_run(model, state, text, plan, seed):
    base = model.flow_lm.flow_net
    step = {"n": 0}
    class Dynamic(nn.Module):
        def __init__(self): super().__init__(); self.plan = plan
        def forward(self, cond, *args):
            i = step["n"]
            if i < self.plan.shape[1]: cond = cond + self.plan[:, i, :].to(cond.dtype)
            return base(cond, *args)
    wrapper = Dynamic(); model.flow_lm.flow_net = wrapper.to(model.device)
    original = model._run_flow_lm_and_increment_step
    def wrapped(*args, **kwargs):
        bb = kwargs.get("backbone_input_latents"); tt = kwargs.get("text_tokens"); ac = kwargs.get("audio_conditioning")
        generated = bb is not None and bb.shape[1] == 1 and (tt is None or tt.shape[1] == 0) and (ac is None or ac.shape[1] == 0)
        if generated: step["n"] += 1
        return original(*args, **kwargs)
    model._run_flow_lm_and_increment_step = wrapped
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        return model.generate_audio(state, text, frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1), step["n"]
    finally:
        model._run_flow_lm_and_increment_step = original; model.flow_lm.flow_net = base


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (DATA / "metadata_fullphones.jsonl").read_text().splitlines()]
    for r in rows:
        if str(r["audio"]).startswith("/root/upb-remote/"):
            r["audio"] = str(ROOT / str(r["audio"]).split("/root/upb-remote/", 1)[1])
    a2i, b2i = maps(rows)
    train_rows = [r for r in rows if r["split"] == "train"]; test_rows = [r for r in rows if r["split"] == "test"]
    os.chdir(MODEL); device = torch.device("cuda")
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-context"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args); model, mimi = model.to(device).eval(), mimi.to(device).eval()
    train = cache(train_rows, mimi, model, a2i, b2i, device); test = cache(test_rows, mimi, model, a2i, b2i, device)
    for ex in train + test: ex["feat"] = context_features(ex["row"], a2i, b2i, ex["lat"].shape[1])
    for p in model.parameters(): p.requires_grad_(False)
    steps = int(os.environ.get("UPB_CONTEXT_STEPS", "300")); net = ContextConditioner(len(b2i) + 2).to(device)
    logs, elapsed = train_arm(net, train, model, device, steps)
    ck = OUT / f"context_{steps}.safetensors"; safetensors.torch.save_file(net.state_dict(), str(ck))
    infer = TTSModel.load_model(config="model.yaml").to(device).eval(); state = infer.get_state_for_audio_prompt(str(ROOT / "voices/alba-mackenna/casual.wav"))
    records = []
    for cid, ipa, xs, dur in (("short", "a", "a", 0.28), ("long", "aː", "a:", 0.56)):
        plan_row = {"phones": [{"xsampa": "b", "start_s": 0.0, "end_s": 0.28}, {"xsampa": xs, "start_s": 0.28, "end_s": 0.28 + dur}, {"xsampa": "b", "start_s": 0.28 + dur, "end_s": 0.98 + dur}]}
        feat = context_features(plan_row, a2i, b2i, 32)
        plan = net({k: v[None].to(device) for k, v in feat.items()}) * feat["target"][None, :, None].to(device)
        for seed in (11, 29):
            base = infer.generate_audio(state, f"b {ipa} b", frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1)
            active, n = free_run(infer, state, f"b {ipa} b", plan, seed)
            base_path = OUT / f"baseline_{cid}_s{seed}.wav"; out_path = OUT / f"context_{cid}_s{seed}.wav"
            sf.write(base_path, base.numpy(), SR, subtype="PCM_16"); sf.write(out_path, active.numpy(), SR, subtype="PCM_16")
            records.append({"case": cid, "seed": seed, "base_duration_s": len(base)/SR, "active_duration_s": len(active)/SR, "generated_steps": n, "wave_l1_overlap": float((base[:min(len(base),len(active))]-active[:min(len(base),len(active))]).abs().mean())})
    result = {"status": "EXPLORATORY", "hypothesis": "previous/next phone context improves timeline selectivity", "parent_model_sha256": hashlib.sha256((MODEL/"model.safetensors").read_bytes()).hexdigest(), "train_rows": len(train), "test_rows": len(test), "parameters": sum(p.numel() for p in net.parameters()), "steps": steps, "elapsed_s": elapsed, "logs": logs, "checkpoint": str(ck), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest(), "free_running": records, "interpretation": "trajectory and duration evidence only; no calibrated phonetic promotion"}
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))

if __name__ == "__main__": main()

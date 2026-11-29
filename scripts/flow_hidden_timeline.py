#!/usr/bin/env python3
"""A06: inject timeline conditioning after flow cond_embed.

This is intentionally different from the input residual in
train_timeline_conditioner.py. The Pocket backbone and Mimi remain frozen;
the learned per-frame plan is added in the 512-D flow hidden space after the
1024-D conditioning projection and before the AdaLN residual blocks.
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
sys.path[:0] = [str(Path(__file__).parent), os.environ.get("UPB_POCKET", "/root/upb-pocket-tts")]
from pocket_tts import TTSModel
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
from train_timeline_conditioner import audio, cache, maps, timeline

MODEL = ROOT / "hf_v3"
DATA = Path(os.environ.get("UPB_TIMELINE_DATA", str(ROOT / "datasets/doreco_beja_quantity")))
OUT = Path(os.environ.get("UPB_HIDDEN_OUT", str(ROOT.parent / "worker-a" / "a06_hidden")))
SR = 24000


class HiddenTimeline(nn.Module):
    def __init__(self, n_ids, factorized):
        super().__init__()
        self.factorized = factorized
        self.embedding = nn.Embedding(n_ids, 64)
        self.net = nn.Sequential(nn.Linear(64 + 8 + 4, 256), nn.SiLU(), nn.Linear(256, 512))
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f):
        ids = f["base"] if self.factorized else f["atom"]
        emb = self.embedding(ids)
        q = f["quantity"][..., None].repeat_interleave(8, -1)
        aux = torch.stack([f["progress"], f["duration"], f["quantity"], f["target"]], dim=-1)
        return self.net(torch.cat([emb, q, aux], dim=-1))


class HiddenFlow(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.delta = None
        self.plan = None
        self.step = 0

    def forward(self, c, *args):
        ts, x = args[:-1], args[-1]
        assert len(ts) == self.base.num_time_conds
        x = self.base.input_proj(x)
        y = self.base.cond_embed(c)
        if self.base.num_time_conds:
            y = y + sum(emb(t) for emb, t in zip(self.base.time_embed, ts)) / self.base.num_time_conds
        if self.delta is not None:
            d = self.delta
            if d.shape[0] != y.shape[0]:
                d = d[: y.shape[0]]
            y = y + d.to(y.device, y.dtype)
        elif self.plan is not None and self.step < self.plan.shape[0]:
            y = y + self.plan[self.step].to(y.device, y.dtype)
            self.step += 1
        for block in self.base.res_blocks:
            x = block(x, y)
        return self.base.final_layer(x, y)


def free_run(model, state, text, plan, seed):
    base = model.flow_lm.flow_net
    wrapper = HiddenFlow(base)
    wrapper.plan = plan
    model.flow_lm.flow_net = wrapper.to(model.device)
    original = model._run_flow_lm_and_increment_step
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        wave = model.generate_audio(state, text, frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1)
        return wave, wrapper.step
    finally:
        model._run_flow_lm_and_increment_step = original
        model.flow_lm.flow_net = base


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (DATA / "metadata_fullphones.jsonl").read_text().splitlines()]
    atomic_to_id, base_to_id = maps(rows)
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    os.chdir(MODEL); device = torch.device("cuda")
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-a06"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args); model, mimi = model.to(device).eval(), mimi.to(device).eval()
    train = cache(train_rows, mimi, model, atomic_to_id, base_to_id, device)
    test = cache(test_rows, mimi, model, atomic_to_id, base_to_id, device)
    for p in model.parameters(): p.requires_grad_(False)
    steps = int(os.environ.get("UPB_HIDDEN_STEPS", "300"))
    result = {"status": "COMPLETE", "train_rows": len(train), "test_rows": len(test), "steps": steps, "backbone_frozen": True, "injection": "after_flow_cond_embed_before_res_blocks", "arms": {}}
    for factorized, name in ((False, "atomic"), (True, "factorized")):
        n_ids = (len(base_to_id) if factorized else len(atomic_to_id)) + 2
        net = HiddenTimeline(n_ids, factorized).to(device)
        wrapper = HiddenFlow(model.flow_lm.flow_net).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=1e-4)
        rng = random.Random(20261129); logs = []; started = time.time()
        for step in range(1, steps + 1):
            ex = train[rng.randrange(len(train))]
            lat, voice = ex["lat"].to(device), ex["voice"].to(device)
            tokens = [ex["tokens"].to(device)]
            norm = (lat - model.flow_lm.emb_mean) / model.flow_lm.emb_std
            with torch.no_grad(): z = model.backbone_z(model.flow_lm, norm, tokens, voice, torch.tensor([voice.shape[1]], device=device), cfg_dropout=False)
            feat = {k: v[None].to(device) for k, v in ex["feat"].items()}
            valid = torch.ones(norm.shape[:2], dtype=torch.bool, device=device)
            hidden = net(feat) * feat["target"][..., None]
            wrapper.delta = hidden[valid]
            values, _, _ = model.flow.loss(partial(wrapper, z[valid]), torch.randn_like(norm[valid]), norm[valid])
            weights = 1 + 7 * feat["target"][0][valid[0]]
            loss = (values * weights).sum() / weights.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward(); grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)); opt.step()
            if step in (1, 100, 300, steps): logs.append({"step": step, "loss": float(loss.detach()), "grad_norm": grad, "hidden_norm": float(hidden.detach().norm()), "target_frames": int(feat["target"].sum())})
        ck = OUT / f"{name}_{steps}.safetensors"; safetensors.torch.save_file(net.state_dict(), str(ck))
        infer = TTSModel.load_model(config="model.yaml").to(device).eval(); state = infer.get_state_for_audio_prompt(str(ROOT / "voices/alba-mackenna/casual.wav"))
        free = []
        for cid, ipa, xs, dur in (("short", "a", "a", 0.28), ("long", "aː", "a:", 0.56)):
            plan_row = {"phones": [{"xsampa": "b", "start_s": 0.0, "end_s": 0.28}, {"xsampa": xs, "start_s": 0.28, "end_s": 0.28 + dur}, {"xsampa": "b", "start_s": 0.28 + dur, "end_s": 0.98 + dur}]}
            feat = timeline(plan_row, atomic_to_id, base_to_id, 32)
            plan = net({k: v[None].to(device) for k, v in feat.items()})[0] * feat["target"][..., None].to(device)
            for seed in (11, 29):
                wave, used = free_run(infer, state, f"b {ipa} b", plan, seed)
                path = OUT / f"{name}_{cid}_s{seed}.wav"; sf.write(path, wave.numpy(), SR, subtype="PCM_16")
                free.append({"case": cid, "seed": seed, "duration_s": len(wave) / SR, "generated_steps_with_plan": used})
        result["arms"][name] = {"parameters": sum(p.numel() for p in net.parameters()), "elapsed_s": time.time() - started, "logs": logs, "checkpoint": str(ck), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest(), "free_running": free}
    result["interpretation"] = "Later hidden-space injection is a distinct causal flow intervention. Free-running duration/audio changes are exploratory and require calibrated phonetic evaluation before promotion."
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()

#!/usr/bin/env python3
"""A07: causal generated-state timeline controller.

Unlike the previous static plan residuals, the controller reads the current
flow state x and carries a GRU state across generated frames. Training uses
teacher-forced latent-flow states; inference uses only causal generated x and
the text-derived plan. This remains exploratory until a calibrated evaluator
can verify local phonetic realization.
"""
import hashlib
import json
import os
import random
import time
from functools import partial
from pathlib import Path

import safetensors.torch
import soundfile as sf
import torch
from torch import nn

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
import sys
sys.path[:0] = [str(Path(__file__).parent), os.environ.get("UPB_POCKET", "/root/upb-pocket-tts")]
from pocket_tts import TTSModel
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
from train_timeline_conditioner import audio, cache, maps, timeline

MODEL = ROOT / "hf_v3"
DATA = Path(os.environ.get("UPB_TIMELINE_DATA", str(ROOT / "datasets/doreco_beja_quantity")))
OUT = Path(os.environ.get("UPB_CAUSAL_OUT", str(ROOT.parent / "worker-a" / "a07_causal")))
SR = 24000


class CausalController(nn.Module):
    def __init__(self, n_ids, factorized):
        super().__init__()
        self.factorized = factorized
        self.embedding = nn.Embedding(n_ids, 64)
        self.input_dim = 64 + 8 + 4
        # Avoid torch's fused GRUCell: the official LSD objective uses
        # forward-mode AD/JVP on the flow network, which GB10's fused GRUCell
        # does not implement. This elementary recurrent cell has the same
        # causal state contract and remains differentiable under JVP.
        self.recur = nn.Linear(32 + self.input_dim + 256, 256)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512))
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)

    def feature(self, f):
        ids = f["base"] if self.factorized else f["atom"]
        emb = self.embedding(ids)
        q = f["quantity"][..., None].repeat_interleave(8, -1)
        aux = torch.stack([f["progress"], f["duration"], f["quantity"], f["target"]], dim=-1)
        return torch.cat([emb, q, aux], dim=-1)

    def sequence(self, x, features):
        # The official flow loss passes one utterance as flattened T x 32
        # frames. Keep one causal state for that sequence, not T batch states.
        h = x.new_zeros((256,))
        out = []
        for i in range(x.shape[0]):
            h = torch.tanh(self.recur(torch.cat([x[i], features[i], h], dim=-1)))
            out.append(self.head(h))
        return torch.stack(out)

    def step(self, x, feature, hidden):
        hidden = torch.tanh(self.recur(torch.cat([x, feature, hidden], dim=-1)))
        return self.head(hidden), hidden


class CausalFlow(nn.Module):
    def __init__(self, base, controller):
        super().__init__()
        self.base, self.controller = base, controller
        self.train_features = None
        self.plan_features = None
        self.hidden = None
        self.step_index = 0

    def forward(self, c, *args):
        ts, x = args[:-1], args[-1]
        x_proj = self.base.input_proj(x)
        y = self.base.cond_embed(c)
        if self.base.num_time_conds:
            y = y + sum(emb(t) for emb, t in zip(self.base.time_embed, ts)) / self.base.num_time_conds
        if self.train_features is not None:
            delta = self.controller.sequence(x, self.train_features)
        elif self.plan_features is not None and self.step_index < self.plan_features.shape[0]:
            if self.hidden is None:
                self.hidden = x.new_zeros((256,))
            delta, self.hidden = self.controller.step(x[0], self.plan_features[self.step_index], self.hidden)
            self.step_index += 1
            delta = delta[None]
        else:
            delta = None
        if delta is not None:
            target = self.train_features[:, -1:] if self.train_features is not None else None
            if target is not None:
                delta = delta * target
            y = y + delta.to(y.device, y.dtype)
        for block in self.base.res_blocks:
            x_proj = block(x_proj, y)
        return self.base.final_layer(x_proj, y)


def free_run(model, state, text, controller, features, seed):
    base = model.flow_lm.flow_net
    wrapper = CausalFlow(base, controller)
    wrapper.plan_features = features
    model.flow_lm.flow_net = wrapper.to(model.device)
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        wave = model.generate_audio(state, text, frames_after_eos=3, copy_state=True).detach().float().cpu().reshape(-1)
        return wave, wrapper.step_index
    finally:
        model.flow_lm.flow_net = base


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (DATA / "metadata_fullphones.jsonl").read_text().splitlines()]
    atomic_to_id, base_to_id = maps(rows)
    train_rows = [r for r in rows if r["split"] == "train"]; test_rows = [r for r in rows if r["split"] == "test"]
    os.chdir(MODEL); device = torch.device("cuda")
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-a07"), batch_size=1, grad_accum_steps=1, max_steps=1, compile=False, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args); model, mimi = model.to(device).eval(), mimi.to(device).eval()
    train = cache(train_rows, mimi, model, atomic_to_id, base_to_id, device)
    test = cache(test_rows, mimi, model, atomic_to_id, base_to_id, device)
    for p in model.parameters(): p.requires_grad_(False)
    steps = int(os.environ.get("UPB_CAUSAL_STEPS", "200"))
    result = {"status": "COMPLETE", "train_rows": len(train), "test_rows": len(test), "steps": steps, "backbone_frozen": True, "causal_state": "current flow x plus GRU hidden state", "arms": {}}
    for factorized, name in ((False, "atomic"), (True, "factorized")):
        n_ids = (len(base_to_id) if factorized else len(atomic_to_id)) + 2
        controller = CausalController(n_ids, factorized).to(device)
        wrapper = CausalFlow(model.flow_lm.flow_net, controller).to(device)
        opt = torch.optim.AdamW(controller.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=1e-4)
        rng = random.Random(20261129); logs = []; started = time.time()
        for step in range(1, steps + 1):
            ex = train[rng.randrange(len(train))]
            lat, voice = ex["lat"].to(device), ex["voice"].to(device); tokens = [ex["tokens"].to(device)]
            norm = (lat - model.flow_lm.emb_mean) / model.flow_lm.emb_std
            with torch.no_grad(): z = model.backbone_z(model.flow_lm, norm, tokens, voice, torch.tensor([voice.shape[1]], device=device), cfg_dropout=False)
            feat = {k: v[None].to(device) for k, v in ex["feat"].items()}
            features = controller.feature(feat)[0]
            valid = torch.ones(norm.shape[:2], dtype=torch.bool, device=device)
            wrapper.train_features = features
            values, _, _ = model.flow.loss(partial(wrapper, z[valid]), torch.randn_like(norm[valid]), norm[valid])
            weights = 1 + 7 * feat["target"][0][valid[0]]
            loss = (values * weights).sum() / weights.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward(); grad = float(torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.0)); opt.step()
            wrapper.train_features = None
            if step in (1, 100, steps): logs.append({"step": step, "loss": float(loss.detach()), "grad_norm": grad, "target_frames": int(feat["target"].sum())})
        ck = OUT / f"{name}_{steps}.safetensors"; safetensors.torch.save_file(controller.state_dict(), str(ck))
        infer = TTSModel.load_model(config="model.yaml").to(device).eval(); state = infer.get_state_for_audio_prompt(str(ROOT / "voices/alba-mackenna/casual.wav"))
        free = []
        for cid, ipa, xs, dur in (("short", "a", "a", 0.28), ("long", "aː", "a:", 0.56)):
            plan_row = {"phones": [{"xsampa": "b", "start_s": 0.0, "end_s": 0.28}, {"xsampa": xs, "start_s": 0.28, "end_s": 0.28 + dur}, {"xsampa": "b", "start_s": 0.28 + dur, "end_s": 0.98 + dur}]}
            feat = timeline(plan_row, atomic_to_id, base_to_id, 32)
            plan_features = controller.feature({k: v[None].to(device) for k, v in feat.items()})[0]
            for seed in (11, 29):
                wave, used = free_run(infer, state, f"b {ipa} b", controller, plan_features, seed)
                sf.write(OUT / f"{name}_{cid}_s{seed}.wav", wave.numpy(), SR, subtype="PCM_16")
                free.append({"case": cid, "seed": seed, "duration_s": len(wave) / SR, "generated_steps_with_controller": used})
        result["arms"][name] = {"parameters": sum(p.numel() for p in controller.parameters()), "elapsed_s": time.time() - started, "logs": logs, "checkpoint": str(ck), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest(), "free_running": free}
    result["interpretation"] = "Causal current-state controller is a distinct dynamic mechanism. Free-running timing changes are exploratory until independently calibrated; no phonetic promotion from this pilot alone."
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()

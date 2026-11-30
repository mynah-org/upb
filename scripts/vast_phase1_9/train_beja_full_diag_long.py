#!/usr/bin/env python3
"""E03: longer disposable full-model learnability ceiling."""
import json
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import safetensors.torch
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/upb-pocket-tts")
sys.path.insert(0, "/root/upb-remote/.work/upb-remote")
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models
from train_beja_full_diag import cache, eval_set

ROOT = Path("/root/upb-remote")
MODEL = ROOT / "hf_v3"
DATA = ROOT / "datasets/doreco_beja_quantity"
OUT = ROOT / "artifacts/phase7_full_diag_long"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (DATA / "metadata.jsonl").read_text().splitlines()]
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    os.chdir(MODEL)
    device = torch.device("cuda")
    args = TrainArgs(model_config="model.yaml", start_from_pretrained=True, run_dir=Path("/tmp/upb-p7-full-long"), batch_size=1, grad_accum_steps=1, max_steps=1000, compile=False, text_dropout=0.0, voice_dropout=0.0, stats_ema_steps=0, flow=FlowArgs(type="lsd"), optim=OptimArgs(type="adamw"), sample_sentences=[])
    model, mimi, _ = build_models(args)
    model, mimi = model.to(device), mimi.to(device)
    model.eval(); mimi.eval()
    tokenizer = model.flow_lm.conditioner.tokenizer
    train = cache(mimi, tokenizer, train_rows, device)
    test = cache(mimi, tokenizer, test_rows, device)
    random.Random(20261129).shuffle(train); random.Random(20261130).shuffle(test)
    train, test = train[:32], test[:32]
    checkpoints = {}
    logs = []
    before = eval_set(model, train, device, "before_train")
    before_test = eval_set(model, test, device, "before_test")
    for p in model.parameters(): p.requires_grad_(True)
    for p in mimi.parameters(): p.requires_grad_(False)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(11)
    torch.cuda.synchronize(); started = time.time()
    for step in range(1, 1001):
        ex = train[rng.randrange(len(train))]
        lat = ex["lat"].to(device); voice = ex["voice"].to(device); tokens = [ex["tokens"].to(device)]
        valid = torch.ones(lat.shape[:2], dtype=torch.bool, device=device)
        optimizer.zero_grad(set_to_none=True)
        norm = (lat - model.flow_lm.emb_mean) / model.flow_lm.emb_std
        z = model.backbone_z(model.flow_lm, norm, tokens, voice, torch.tensor([voice.shape[1]], device=device), cfg_dropout=True)
        values, _, _ = model.flow.loss(partial(model.flow_lm.flow_net, z[valid]), torch.randn_like(norm[valid]), norm[valid])
        weights = 1 + 7 * ex["frame_mask"].to(device)
        flow_loss = (values * weights.unsqueeze(0)[valid]).sum() / weights.unsqueeze(0)[valid].sum().clamp(min=1)
        is_eos = ~valid; is_eos[:, 0] = False
        shifted = torch.cat([valid[:, :1], valid[:, :-1]], 1)
        eos = model.flow_lm.out_eos(z).squeeze(-1)
        eos_loss = ((is_eos * F.softplus(-eos) + ~is_eos * F.softplus(eos)) * shifted).sum() / shifted.sum().clamp(min=1)
        loss = flow_loss + model.args.eos_loss_weight * eos_loss
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        if step <= 3 or step % 25 == 0:
            logs.append({"step": step, "loss": float(loss.detach()), "flow_loss": float(flow_loss.detach()), "eos_loss": float(eos_loss.detach()), "grad_norm_preclip": grad_norm, "row_id": ex["row"]["id"]})
        if step in (100, 500, 1000):
            torch.cuda.synchronize()
            ck = OUT / f"mixed23_beja_full_{step}.safetensors"
            safetensors.torch.save_model(model, str(ck))
            checkpoints[str(step)] = {"path": str(ck), "sha256": __import__("hashlib").sha256(ck.read_bytes()).hexdigest(), "train": eval_set(model, train, device, f"train_{step}"), "test": eval_set(model, test, device, f"test_{step}")}
            model.train()
    torch.cuda.synchronize()
    summary = {"status": "COMPLETE", "steps": 1000, "train_examples": 32, "test_examples": 32, "train_speakers": sorted({e["row"]["speaker"] for e in train}), "test_speakers": sorted({e["row"]["speaker"] for e in test}), "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "elapsed_update_s": time.time() - started, "peak_cuda_gib": torch.cuda.max_memory_allocated() / 1024**3, "before_train": before, "before_test": before_test, "checkpoints": checkpoints, "logs": logs, "interpretation": "Disposable full-model teacher-forced learnability ceiling; free-running evaluation is required and remains separate."}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"logs", "checkpoints"}}, indent=2))


if __name__ == "__main__": main()

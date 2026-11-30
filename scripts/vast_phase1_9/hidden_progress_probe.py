#!/usr/bin/env python3
"""Probe causal next-frame phone state in teacher-forced transformer layers."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, "/root/upb-pocket-tts")
from pocket_tts.data.audio_utils import convert_audio
from training.args import FlowArgs, OptimArgs, TrainArgs
from training.modules.builders import build_models

ROOT = Path("/root/upb-remote")
MODEL = ROOT / "hf_v3"
DATA = ROOT / "datasets/doreco_beja_quantity"
OUT = ROOT / "artifacts/phase7_hidden_probe"
SR = 24000
FPS = 12.5
LAYERS = [0, 7, 15, 23]


def wav(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(1)
    return convert_audio(torch.from_numpy(x)[None, :], sr, SR, 1).clamp(-1, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (DATA / "metadata.jsonl").read_text().splitlines()]
    prompts = {
        r["id"]: [p for p in rows if p["speaker"] == r["speaker"] and p["id"] != r["id"]]
        for r in rows
    }
    args = TrainArgs(
        model_config="model.yaml",
        start_from_pretrained=True,
        run_dir=Path("/tmp/upb-p7-hidden"),
        batch_size=1,
        grad_accum_steps=1,
        max_steps=1,
        compile=False,
        flow=FlowArgs(type="lsd"),
        optim=OptimArgs(type="adamw"),
        sample_sentences=[],
    )
    os.chdir(MODEL)
    model, mimi, _ = build_models(args)
    device = torch.device("cuda")
    model, mimi = model.to(device).eval(), mimi.to(device).eval()
    allx = {key: [] for key in ["latent", "text", "time"] + [f"layer{l}" for l in LAYERS]}
    ally, allp, split = [], [], []
    captures = {}
    handles = []
    for layer in LAYERS:
        def hook(module, inp, out, layer=layer):
            captures[layer] = out.detach()
        handles.append(model.flow_lm.transformer.layers[layer].register_forward_hook(hook))

    with torch.no_grad():
        for row in rows:
            target = wav(row["audio"])
            lat = mimi.encode_to_latent(target[None].to(device)).float().cpu()[0]
            norm = (lat - model.flow_lm.emb_mean.cpu()) / model.flow_lm.emb_std.cpu()
            labels = torch.zeros(lat.shape[0], dtype=torch.long)
            progress = torch.zeros(lat.shape[0])
            for phone in row["targets"]:
                lo = max(0, int(float(phone["start_s"]) * FPS))
                hi = min(lat.shape[0], int(float(phone["end_s"]) * FPS) + 1)
                labels[lo:hi] = 2 if phone["type"] == "long" else 1
                if hi > lo:
                    progress[lo:hi] = torch.linspace(0, 1, hi - lo)

            prompt_row = prompts[row["id"]][0]
            prompt = wav(prompt_row["audio"])[:, : int(1.5 * SR)]
            voice = mimi.encode_to_latent(prompt[None].to(device)).float()
            token_ids = torch.tensor(model.flow_lm.conditioner.tokenizer.encode(row["ipa"]), device=device)
            tokens = [token_ids]
            captures.clear()
            model.backbone_z(
                model.flow_lm,
                norm[None].to(device),
                tokens,
                voice,
                torch.tensor([voice.shape[1]], device=device),
                cfg_dropout=False,
            )

            # Causal shift: state at annotated frame t+1 is predicted from
            # hidden/latent representation at frame t; no future frame enters X.
            target_y = labels[1:].numpy()
            target_p = progress[1:].numpy()
            ally.extend(target_y.tolist())
            allp.extend(target_p.tolist())
            split.extend([row["split"]] * len(target_y))
            allx["latent"].extend(norm[:-1].numpy())
            text_mean = model.flow_lm.conditioner(token_ids[None]).mean(1)[0].float().cpu().numpy()
            allx["text"].extend(np.repeat(text_mean[None, :], len(target_y), axis=0))
            frame_idx = np.arange(len(target_y), dtype=np.float32)
            allx["time"].extend(np.stack([frame_idx / max(1, len(target_y)), frame_idx / FPS], axis=1))
            for layer in LAYERS:
                hidden = captures[layer][0]
                allx[f"layer{layer}"].extend(hidden[-lat.shape[0]:-1].float().cpu().numpy())

    for handle in handles:
        handle.remove()

    y = np.asarray(ally)
    p = np.asarray(allp)
    split = np.asarray(split)
    train_mask = split == "train"
    test_mask = ~train_mask
    for layer in (7, 15, 23):
        allx[f"latent+layer{layer}"] = np.concatenate(
            [np.asarray(allx["latent"], dtype=np.float32), np.asarray(allx[f"layer{layer}"], dtype=np.float32)], axis=1
        )

    def probe(name, values):
        x = np.asarray(values, dtype=np.float32)
        mu, sd = x[train_mask].mean(0), x[train_mask].std(0)
        sd[sd < 1e-5] = 1
        x = (x - mu) / sd
        xt = torch.tensor(x, device=device)
        yt = torch.tensor(y, device=device)
        pt = torch.tensor(p, dtype=torch.float32, device=device)
        clf = nn.Linear(x.shape[1], 3).to(device)
        reg = nn.Linear(x.shape[1], 1).to(device)
        opt = torch.optim.AdamW(list(clf.parameters()) + list(reg.parameters()), lr=0.02, weight_decay=1e-3)
        weights = torch.bincount(yt[train_mask], minlength=3).float()
        weights = weights.sum() / (3 * weights.clamp(min=1))
        for _ in range(400):
            opt.zero_grad()
            logits = clf(xt[train_mask])
            pred_progress = reg(xt[train_mask]).squeeze(1)
            active = yt[train_mask] > 0
            loss = nn.functional.cross_entropy(logits, yt[train_mask], weight=weights)
            loss = loss + 0.5 * nn.functional.mse_loss(pred_progress[active], pt[train_mask][active])
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = clf(xt).argmax(1)
            pred_progress = reg(xt).squeeze(1)

        def metric(mask):
            active = yt[mask] > 0
            return {
                "n": int(mask.sum()),
                "accuracy": float((pred[mask] == yt[mask]).float().mean()),
                "progress_mae": float((pred_progress[mask][active] - pt[mask][active]).abs().mean()),
            }

        return {"name": name, "dim": int(x.shape[1]), "train": metric(train_mask), "test": metric(test_mask)}

    result = {
        "status": "COMPLETE",
        "frames": len(ally),
        "speaker_split": "AA train / ZH test",
        "prompt_contract": "independent same-speaker prompt, prompt id differs from target id, first 1.5 s",
        "causal_shift": "representation at frame t predicts annotated state at t+1; no future frame used",
        "probes": [probe(key, values) for key, values in allx.items()],
        "caveat": "Teacher-forced hidden states include real latent history and are not a free-running controller result.",
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

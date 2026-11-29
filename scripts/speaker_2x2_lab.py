#!/usr/bin/env python3
"""Track D: small explicit-timeline Mimi-latent laboratory.

This is deliberately independent of the Pocket flow transformer. It tests
whether phone identity, quantity and progress can map to acoustic latents under
speaker-disjoint supervision before attempting Pocket integration.
"""
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import safetensors.torch
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, os.environ.get("UPB_POCKET", "/root/upb-pocket-tts"))
from pocket_tts import TTSModel
from pocket_tts.data.audio_utils import convert_audio
from pocket_tts.modules.stateful_module import init_states

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
MODEL = ROOT / "hf_v3"
DATA = ROOT / "datasets/doreco_beja_quantity"
OUT = Path(os.environ.get("UPB_OUT", str(ROOT / "artifacts/phase8_speaker_conditioned_lab")))
SR = 24000
FPS = 12.5


def audio(path):
    path = str(path).replace("/root/upb-remote", str(ROOT))
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(1)
    return convert_audio(torch.from_numpy(x)[None, :], sr, SR, 1).clamp(-1, 1)


def timeline(row, base_to_id, atomic_to_id, frames):
    atom = torch.zeros(frames, dtype=torch.long)
    base = torch.zeros(frames, dtype=torch.long)
    progress = torch.zeros(frames)
    duration = torch.zeros(frames)
    quantity = torch.zeros(frames)
    target = torch.zeros(frames)
    for phone in row["phones"]:
        start, end = float(phone["start_s"]), float(phone["end_s"])
        lo = max(0, int(np.floor(start * FPS)))
        hi = min(frames, max(lo + 1, int(np.ceil(end * FPS))))
        xs = phone["xsampa"]
        atom_id = atomic_to_id.get(xs, 1)
        base_xs = xs[:-1] if xs.endswith(":") else xs
        base_id = base_to_id.get(base_xs, 1)
        for frame in range(lo, hi):
            center = (frame + 0.5) / FPS
            frac = min(1.0, max(0.0, (center - start) / max(1e-5, end - start)))
            atom[frame], base[frame] = atom_id, base_id
            progress[frame] = frac
            duration[frame] = np.log1p(max(0.0, end - start) * FPS)
            quantity[frame] = float(xs.endswith(":"))
            target[frame] = float(xs in {"a", "a:"})
    return {"atom": atom, "base": base, "progress": progress, "duration": duration, "quantity": quantity, "target": target}


class TimelineNet(nn.Module):
    def __init__(self, n_ids, factorized, use_speaker):
        super().__init__()
        self.factorized = factorized
        self.use_speaker = use_speaker
        if use_speaker:
            self.speaker_embedding = nn.Embedding(2, 16)
        if factorized:
            self.embedding = nn.Embedding(n_ids, 64)
            in_dim = 64 + 8 + 4 + (16 if use_speaker else 0)
        else:
            self.embedding = nn.Embedding(n_ids, 72)
            in_dim = 72 + 4 + (16 if use_speaker else 0)
        self.gru = nn.GRU(in_dim, 256, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 32))

    def forward(self, features):
        if self.factorized:
            emb = self.embedding(features["base"])
            q = torch.cat([features["quantity"][..., None], features["progress"][..., None], features["duration"][..., None], features["target"][..., None]], dim=-1)
            q = torch.cat([q, features["quantity"][..., None].repeat_interleave(8, -1)], dim=-1)
            x = torch.cat([emb, q], dim=-1)
        else:
            x = torch.cat([self.embedding(features["atom"]), features["progress"][..., None], features["duration"][..., None], features["quantity"][..., None], features["target"][..., None]], dim=-1)
        if self.use_speaker:
            speaker = self.speaker_embedding(features["speaker"])
            speaker = speaker[:, None, :].expand(-1, x.shape[1], -1)
            x = torch.cat([x, speaker], dim=-1)
        out, _ = self.gru(x)
        return self.head(out)


def pack(row, mimi, model, base_to_id, atomic_to_id, speaker_to_id, device):
    with torch.no_grad():
        lat = mimi.encode_to_latent(audio(row["audio"])[None].to(device)).float()[0].cpu()
    feat = timeline(row, base_to_id, atomic_to_id, lat.shape[0])
    feat["speaker"] = torch.tensor(speaker_to_id[row["speaker"]], dtype=torch.long)
    return {"lat": lat, "feat": feat, "row": row}


def batch_feature(items, key, device):
    # Full-utterance examples are short enough to train one row at a time; this
    # helper keeps the feature contract explicit and avoids padding confusion.
    return {k: v[None].to(device) for k, v in items["feat"].items()}


def evaluate(net, examples, device):
    net.eval(); all_loss = []; target_loss = []
    with torch.no_grad():
        for item in examples:
            feat = batch_feature(item, "feat", device)
            pred = net(feat)[0].cpu()
            truth = item["lat"]
            err = (pred - truth).pow(2).mean(1)
            all_loss.extend(err.tolist())
            mask = item["feat"]["target"] > 0
            target_loss.extend(err[mask].tolist())
    return {"frames": len(all_loss), "mse": float(np.mean(all_loss)), "target_frames": len(target_loss), "target_mse": float(np.mean(target_loss)) if target_loss else None}


def decode(mimi, lat):
    steps = int(mimi.encoder_frame_rate / mimi.frame_rate)
    state = init_states(mimi, batch_size=1, sequence_length=lat.shape[1] * steps + 256)
    return mimi.decode_from_latent(lat, state).detach().float().cpu().numpy().reshape(-1)


def audio_metrics(wave):
    x = np.asarray(wave, dtype=np.float64)
    return {
        "samples": int(x.size),
        "duration_s": float(x.size / SR),
        "rms": float(np.sqrt(np.mean(x * x) + 1e-12)),
        "peak": float(np.max(np.abs(x)) if x.size else 0.0),
        "nonzero_fraction": float(np.mean(np.abs(x) > 1e-5) if x.size else 0.0),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (DATA / "metadata_fullphones.jsonl").read_text().splitlines()]
    eligible = sorted([r for r in rows if r["speaker"] in {"beja1238_AA", "beja1238_ZH"}], key=lambda r: r["id"])
    train_rows = [r for i, r in enumerate(eligible) if i % 5 != 0]
    test_rows = [r for i, r in enumerate(eligible) if i % 5 == 0]
    speaker_to_id = {s: i for i, s in enumerate(sorted({r["speaker"] for r in eligible}))}
    atomic_symbols = sorted({p["xsampa"] for r in train_rows for p in r["phones"]})
    base_symbols = sorted({p["xsampa"].rstrip(":") for r in train_rows for p in r["phones"]})
    atomic_to_id = {s: i + 2 for i, s in enumerate(atomic_symbols)}
    base_to_id = {s: i + 2 for i, s in enumerate(base_symbols)}
    os.chdir(MODEL)
    device = torch.device("cuda")
    loader = TTSModel.load_model(config="model.yaml").to(device).eval()
    mimi = loader.mimi.eval()
    train = [pack(r, mimi, loader, base_to_id, atomic_to_id, speaker_to_id, device) for r in train_rows]
    test = [pack(r, mimi, loader, base_to_id, atomic_to_id, speaker_to_id, device) for r in test_rows]
    mean, std = loader.flow_lm.emb_mean.detach().cpu(), loader.flow_lm.emb_std.detach().cpu()
    for item in train + test:
        item["lat"] = (item["lat"] - mean) / std
    results = {"status": "COMPLETE", "train_rows": len(train), "test_rows": len(test), "speakers": speaker_to_id, "atomic_vocab": len(atomic_to_id) + 2, "base_vocab": len(base_to_id) + 2, "models": {}}
    for use_speaker, speaker_name in ((False, "unconditioned"), (True, "speaker_conditioned")):
      for factorized, representation_name, n_ids in ((False, "atomic", len(atomic_to_id) + 2), (True, "factorized", len(base_to_id) + 2)):
        torch.manual_seed(20261129); random.seed(20261129)
        name = f"{speaker_name}_{representation_name}"
        net = TimelineNet(n_ids, factorized, use_speaker).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        started = time.time(); logs = []
        for step in range(1, 1501):
            item = train[(step * 37) % len(train)]
            feat = batch_feature(item, "feat", device)
            truth = item["lat"].to(device)[None]
            pred = net(feat)
            err = (pred - truth).pow(2).mean(-1)[0]
            weights = 1.0 + 7.0 * item["feat"]["target"].to(device)
            loss = (err * weights).sum() / weights.sum()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            if step in (1, 100, 500, 1000, 1500): logs.append({"step": step, "loss": float(loss.detach())})
        train_eval = evaluate(net, train, device)
        test_eval = evaluate(net, test, device)
        ck = OUT / f"{name}_1500.safetensors"
        safetensors.torch.save_file(net.state_dict(), str(ck))
        results["models"][name] = {"factorized": factorized, "parameters": sum(p.numel() for p in net.parameters()), "elapsed_s": time.time() - started, "train": train_eval, "test": test_eval, "logs": logs, "checkpoint": str(ck), "sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}
        # Controlled decoder samples use an explicit text-derived timeline;
        # they are diagnostic audio, not Pocket free-running promotion.
        audio_summary = {}
        for tag, phones in (("short", ["b", "a", "b"]), ("long", ["b", "a:", "b"])):
            frame_count = 18
            fake = {"phones": [], "id": tag, "audio": "", "split": "test"}
            cursor = 0.0
            for phone in phones:
                dur = 0.72 if phone == "a:" else 0.36
                fake["phones"].append({"xsampa": phone, "ipa": phone.rstrip(":"), "start_s": cursor, "end_s": cursor + dur})
                cursor += dur
            feat = timeline(fake, base_to_id, atomic_to_id, frame_count)
            feat["speaker"] = torch.tensor(0, dtype=torch.long)
            with torch.no_grad(): pred = net({k: v[None].to(device) for k, v in feat.items()})
            wave = decode(mimi, pred * std.to(device)[None, None, :] + mean.to(device)[None, None, :])
            sf.write(OUT / f"{name}_{tag}.wav", wave, SR, subtype="PCM_16")
            audio_summary[tag] = audio_metrics(wave)
        results["models"][name]["decoded_audio"] = audio_summary
    results["interpretation"] = "Matched 2x2 atomic/factorized by speaker-conditioned/unconditioned explicit phone-timeline latent lab. Known-speaker held-out rows are valid for all arms; unseen-speaker claims require a separate train-on-AA/test-on-ZH run and are not inferred here. Decoded audio metrics are exploratory and not a phonetic promotion metric."
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__": main()

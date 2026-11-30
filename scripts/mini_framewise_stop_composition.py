#!/usr/bin/env python3
"""Test a framewise factorized acoustic head against recurrent leakage.

This follows C28's learned-duration setup but replaces the recurrent latent
decoder with a per-frame MLP. It is a focused preservation ablation: target vs
voiceless-control decoded scores and inside/outside waveform differences are
measured on the same held-out phone pairs.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from mini_decoded_stop_composition import (  # noqa: E402
    MiniNet,
    STOPS,
    as_batch,
    decode,
    fit_evaluator,
    sha256,
    stop_features,
    timeline,
)
from mini_free_running_stop_composition import DurationNet, make_phone_sequence, predicted_row  # noqa: E402


class FramewiseNet(nn.Module):
    def __init__(self, latent_dim: int, base_count: int, atom_count: int, speaker_count: int, factorized: bool):
        super().__init__()
        self.factorized = factorized
        self.speaker = nn.Embedding(speaker_count, 8)
        if factorized:
            self.base = nn.Embedding(base_count, 40)
            self.place = nn.Embedding(3, 8)
            input_dim = 40 + 8 + 1 + 2 + 8
        else:
            self.atom = nn.Embedding(atom_count, 48)
            input_dim = 48 + 2 + 8
        self.head = nn.Sequential(nn.Linear(input_dim, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, latent_dim))

    def forward(self, features):
        speaker = self.speaker(features["speaker"])
        if self.factorized:
            x = torch.cat([self.base(features["base"]), self.place(features["place"]), features["voice"][..., None], features["progress"][..., None], features["duration"][..., None], speaker], dim=-1)
        else:
            x = torch.cat([self.atom(features["atom"]), features["progress"][..., None], features["duration"][..., None], speaker], dim=-1)
        return self.head(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--duration-checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", choices=["d", "ɡ"], default="d")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--expected-model-sha256")
    args = parser.parse_args()

    config = args.config.expanduser().absolute()
    model_hash = sha256(config.parent / "model.safetensors")
    if args.expected_model_sha256 and model_hash != args.expected_model_sha256:
        raise RuntimeError(f"model hash mismatch: {model_hash} != {args.expected_model_sha256}")
    pocket_root = os.environ.get("UPB_POCKET")
    if pocket_root:
        sys.path.insert(0, pocket_root)
    from pocket_tts import TTSModel

    old = Path.cwd(); os.chdir(config.parent)
    try:
        tts = TTSModel.load_model(config=str(config)).eval()
    finally:
        os.chdir(old)
    mimi = tts.mimi.eval(); mean = tts.flow_lm.emb_mean.detach().cpu(); std = tts.flow_lm.emb_std.detach().cpu()
    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    speakers = sorted({row["speaker"] for row in rows}); speaker_to_id = {speaker: index for index, speaker in enumerate(speakers)}
    symbols = sorted({phone.get("ipa", "") for row in rows for phone in row.get("phones", [])})
    atom_to_id = {symbol: index + 2 for index, symbol in enumerate(symbols)}
    base_symbols = sorted({symbol for symbol in symbols if symbol not in STOPS} | {"STOP"})
    base_to_id = {symbol: index + 2 for index, symbol in enumerate(base_symbols)}
    atom_count, base_count = len(atom_to_id) + 2, len(base_to_id) + 2
    cached = torch.load(args.cache, map_location="cpu", weights_only=False); items_by_id = cached["items"]
    for row in rows: row["speaker_id"] = speaker_to_id[row["speaker"]]
    train_rows = [row for row in rows if row.get("split") == "train"]
    test_rows = [row for row in rows if row.get("split") == "test" and any(phone.get("ipa") == args.holdout for phone in row.get("phones", []))]
    duration_net = DurationNet(atom_count, len(speakers)); from safetensors.torch import load_file
    duration_net.load_state_dict(load_file(str(args.duration_checkpoint))); duration_net.eval()
    predicted = {}
    with torch.no_grad():
        for row in test_rows:
            atom, speaker, _ = make_phone_sequence(row, atom_to_id, args.holdout)
            durations = torch.exp(duration_net(atom, speaker)[0]).clamp(0.005, 1.5).numpy()
            predicted[row["id"]] = predicted_row(row, durations)
    calibration, evaluator = fit_evaluator(rows, items_by_id, mimi, ("t", "d") if args.holdout == "d" else ("k", "ɡ"))
    results = {"status": "FRAMEWISE_COMPOSITION_ABLATION", "holdout": args.holdout, "seed": args.seed, "steps": args.steps, "model_sha256": model_hash, "duration_checkpoint": str(args.duration_checkpoint), "calibration": calibration, "models": {}, "started": time.time()}
    frame_rate = float(mimi.frame_rate)
    for factorized in (False, True):
        torch.manual_seed(args.seed)
        net = FramewiseNet(int(mean.numel()), base_count, atom_count, len(speakers), factorized)
        optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        train_losses = []
        for step in range(1, args.steps + 1):
            row = train_rows[(step * 37) % len(train_rows)]
            raw = items_by_id[row["id"]]
            features = timeline(row, raw["latent"].shape[0], base_to_id, atom_to_id, speaker_to_id, args.holdout, False, factorized, frame_rate)
            target = (raw["latent"] - mean) / std
            pred = net(as_batch(features, torch.device("cpu")))[0]
            loss = (pred - target).pow(2).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            if step in (1, 100, 500, args.steps): train_losses.append({"step": step, "loss": float(loss.detach())})
        net.eval(); pairs = []
        control_symbol = "t" if args.holdout == "d" else "k"
        for row in test_rows:
            target_index = next(index for index, phone in enumerate(row["phones"]) if phone.get("ipa") == args.holdout)
            target_row = predicted[row["id"]]; control_row = copy.deepcopy(target_row); control_row["phones"][target_index]["ipa"] = control_symbol
            phone = target_row["phones"][target_index]; scores = {}; waves = {}
            for variant, variant_row in (("target", target_row), ("control", control_row)):
                features = timeline(variant_row, max(1, int(np.ceil(variant_row["predicted_duration_s"] * frame_rate))), base_to_id, atom_to_id, speaker_to_id, args.holdout, factorized and variant == "target", factorized, frame_rate)
                with torch.no_grad(): latent = net(as_batch(features, torch.device("cpu")))[0].cpu() * std + mean
                wave = decode(mimi, latent[None]); waves[variant] = wave
                feature = stop_features(wave, phone["start_s"], phone["end_s"])
                scores[variant] = float(evaluator.predict_proba(feature[None])[0, 1]) if feature is not None else None
            if scores["target"] is None or scores["control"] is None: continue
            common = min(len(waves["target"]), len(waves["control"])); difference = np.abs(waves["target"][:common] - waves["control"][:common])
            center = 0.5 * (phone["start_s"] + phone["end_s"]); inside_lo = max(0, int((center - .012) * 24000)); inside_hi = min(common, int((center + .012) * 24000)); outside_lo = max(0, int((center - .052) * 24000)); outside_hi = min(common, int((center + .052) * 24000)); mask = np.ones(common, dtype=bool); mask[outside_lo:outside_hi] = False
            pairs.append({"id": row["id"], "target_score": scores["target"], "control_score": scores["control"], "score_delta": scores["target"] - scores["control"], "inside_wave_mae": float(difference[inside_lo:inside_hi].mean()), "outside_wave_mae": float(difference[mask].mean())})
        deltas = [item["score_delta"] for item in pairs]; inside = [item["inside_wave_mae"] for item in pairs]; outside = [item["outside_wave_mae"] for item in pairs]
        checkpoint = args.out.parent / f"framewise_{'factorized' if factorized else 'atomic'}.safetensors"
        from safetensors.torch import save_file
        save_file({key: value.detach().cpu() for key, value in net.state_dict().items()}, str(checkpoint))
        results["models"]["factorized" if factorized else "atomic"] = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "pairs": len(pairs), "target_minus_control_median": float(np.median(deltas)), "target_minus_control_positive_fraction": float(np.mean(np.asarray(deltas) > 0)), "inside_wave_mae_median": float(np.median(inside)), "outside_wave_mae_median": float(np.median(outside)), "train_losses": train_losses, "pairs_detail": pairs}
    results["elapsed_s"] = time.time() - results.pop("started")
    results["interpretation"] = "Framewise factorized/atomic decoded ablation using learned timing. It tests locality leakage in a miniature acoustic model and does not establish Pocket free-running language-to-audio generation."
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": results["status"], "holdout": args.holdout, "models": {k: {field: v[field] for field in ('pairs','target_minus_control_median','target_minus_control_positive_fraction','inside_wave_mae_median','outside_wave_mae_median')} for k,v in results['models'].items()}}, indent=2))


if __name__ == "__main__":
    main()

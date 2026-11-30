#!/usr/bin/env python3
"""Decode a held-out stop-voicing composition from a compact Mimi-latent lab.

The lab is deliberately separate from Pocket's flow generator.  Training
utterances containing the held-out phone are masked at the input, while the
factorized model receives the held-out place+voicing combination at test time.
Decoded audio is evaluated by an independently fitted real/codec stop-voicing
classifier.  Positive results would establish a decoded miniature capability,
not free-running Pocket control.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import safetensors.torch
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


STOPS = {"t": (1, 0), "d": (1, 1), "k": (2, 0), "ɡ": (2, 1)}
SR = 24_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_audio(reference: str, dataset_root: Path) -> Path:
    path = Path(reference)
    if path.is_file():
        return path
    parts = path.parts
    if "doreco_beja_quantity" in parts:
        candidate = dataset_root.joinpath(*parts[parts.index("doreco_beja_quantity") + 1 :])
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(reference)


def read_audio(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != SR:
        wave = resample_poly(wave, SR, rate).astype("float32")
    return np.asarray(wave, dtype="float32")


def stop_features(wave: np.ndarray, start_s: float, end_s: float) -> np.ndarray | None:
    center = 0.5 * (float(start_s) + float(end_s))
    lo = max(0, int(round((center - 0.012) * SR)))
    hi = min(len(wave), max(lo + 32, int(round((center + 0.012) * SR))))
    if hi - lo < 32:
        return None
    x = wave[lo:hi].astype("float64")
    x -= x.mean()
    rms = np.sqrt(np.mean(x * x) + 1e-12)
    autocorr = np.correlate(x, x, mode="full")[len(x) - 1 :]
    autocorr /= autocorr[0] + 1e-12
    low_lag, high_lag = max(1, int(0.002 * SR)), min(len(autocorr) - 1, int(0.015 * SR))
    periodicity = float(np.max(autocorr[low_lag : high_lag + 1]))
    frequency = np.fft.rfftfreq(len(x), 1 / SR)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    total_mask = (frequency >= 100) & (frequency <= 6000)
    low_mask = (frequency >= 200) & (frequency <= 1200)
    total = power[total_mask].sum() + 1e-12
    return np.asarray([np.log(rms), periodicity, power[low_mask].sum() / total], dtype="float32")


def timeline(row: dict, frames: int, base_to_id: dict[str, int], atom_to_id: dict[str, int], speaker_to_id: dict[str, int], holdout: str, known_holdout: bool, factorized: bool, frame_rate: float) -> dict[str, torch.Tensor]:
    unknown = 1
    atom = torch.full((frames,), unknown, dtype=torch.long)
    base = torch.full((frames,), unknown, dtype=torch.long)
    place = torch.zeros(frames, dtype=torch.long)
    voice = torch.zeros(frames, dtype=torch.float32)
    progress = torch.zeros(frames, dtype=torch.float32)
    duration = torch.zeros(frames, dtype=torch.float32)
    target = torch.zeros(frames, dtype=torch.bool)
    for phone in row.get("phones", []):
        symbol = phone.get("ipa", "")
        start, end = float(phone["start_s"]), float(phone["end_s"])
        lo = max(0, int(np.floor(start * frame_rate)))
        hi = min(frames, max(lo + 1, int(np.ceil(end * frame_rate))))
        if lo >= hi:
            continue
        is_holdout = symbol == holdout
        target[lo:hi] = is_holdout
        if is_holdout and not known_holdout:
            continue
        atom[lo:hi] = atom_to_id.get(symbol, unknown)
        if symbol in STOPS:
            stop_place, stop_voice = STOPS[symbol]
            base[lo:hi] = base_to_id["STOP"]
            place[lo:hi] = stop_place
            voice[lo:hi] = float(stop_voice)
        else:
            base[lo:hi] = base_to_id.get(symbol, unknown)
        progress[lo:hi] = torch.linspace(0.0, 1.0, hi - lo)
        duration[lo:hi] = float(np.log1p(max(0.0, end - start) * frame_rate))
    result = {
        "atom": atom,
        "base": base,
        "place": place,
        "voice": voice,
        "progress": progress,
        "duration": duration,
        "speaker": torch.full((frames,), speaker_to_id[row["speaker"]], dtype=torch.long),
        "target": target,
    }
    if factorized:
        result["base"] = base
    return result


class MiniNet(nn.Module):
    def __init__(self, latent_dim: int, atom_count: int, base_count: int, speaker_count: int, factorized: bool):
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
        self.gru = nn.GRU(input_dim, 192, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, latent_dim))

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        speaker = self.speaker(features["speaker"])
        if self.factorized:
            x = torch.cat(
                [
                    self.base(features["base"]),
                    self.place(features["place"]),
                    features["voice"][..., None],
                    features["progress"][..., None],
                    features["duration"][..., None],
                    speaker,
                ],
                dim=-1,
            )
        else:
            x = torch.cat([self.atom(features["atom"]), features["progress"][..., None], features["duration"][..., None], speaker], dim=-1)
        output, _ = self.gru(x)
        return self.head(output)


def as_batch(features: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value[None].to(device) for key, value in features.items() if key != "target"}


def decode(mimi, latent: torch.Tensor) -> np.ndarray:
    from pocket_tts.modules.stateful_module import init_states

    steps = int(mimi.encoder_frame_rate / mimi.frame_rate)
    state = init_states(mimi, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
    return mimi.decode_from_latent(latent, state).detach().float().cpu().numpy().reshape(-1)


def evaluate_latents(net: nn.Module, items: list[dict], mean: torch.Tensor, std: torch.Tensor, device: torch.device) -> dict:
    net.eval()
    all_errors, target_errors, non_target_errors = [], [], []
    with torch.no_grad():
        for item in items:
            prediction = net(as_batch(item["features"], device))[0].cpu()
            error = (prediction - item["latent"]).pow(2).mean(dim=1)
            all_errors.extend(error.tolist())
            target = item["features"]["target"]
            target_errors.extend(error[target].tolist())
            non_target_errors.extend(error[~target].tolist())
    return {
        "frames": len(all_errors),
        "mse": float(np.mean(all_errors)),
        "target_frames": len(target_errors),
        "target_mse": float(np.mean(target_errors)) if target_errors else None,
        "non_target_mse": float(np.mean(non_target_errors)) if non_target_errors else None,
    }


def fit_evaluator(rows: list[dict], items_by_id: dict[str, dict], mimi, phone_pair: tuple[str, str]) -> tuple[dict, object]:
    by_variant = {"real": defaultdict(list), "codec": defaultdict(list)}
    for row in rows:
        item = items_by_id[row["id"]]
        real = read_audio(item["path"])
        codec = decode(mimi, item["latent"][None])
        for variant, wave in (("real", real), ("codec", codec)):
            for phone in row.get("phones", []):
                if phone.get("ipa") not in phone_pair:
                    continue
                feature = stop_features(wave, phone["start_s"], phone["end_s"])
                if feature is not None:
                    by_variant[variant][row["speaker"]].append((feature, int(phone["ipa"] == phone_pair[1])))
    calibration = {}
    for variant, speakers in by_variant.items():
        calibration[variant] = {}
        for train_speaker in sorted(speakers):
            train = speakers[train_speaker]
            test = [item for speaker, values in speakers.items() if speaker != train_speaker for item in values]
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(
                np.stack([x[0] for x in train]), np.asarray([x[1] for x in train])
            )
            calibration[variant][f"train_{train_speaker}"] = {
                "records": len(test),
                "auc": float(roc_auc_score([x[1] for x in test], model.predict_proba(np.stack([x[0] for x in test]))[:, 1])),
            }
    all_items = [item for speakers in by_variant.values() for values in speakers.values() for item in values]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(
        np.stack([x[0] for x in all_items]), np.asarray([x[1] for x in all_items])
    )
    return calibration, model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--holdout", choices=["d", "ɡ"], default="d")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--decode-limit", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--expected-model-sha256")
    args = parser.parse_args()
    config = args.config.expanduser().absolute()
    model_path = config.parent / "model.safetensors"
    model_hash = sha256(model_path)
    if args.expected_model_sha256 and model_hash != args.expected_model_sha256:
        raise RuntimeError(f"model hash mismatch: {model_hash} != {args.expected_model_sha256}")
    pocket_root = os.environ.get("UPB_POCKET")
    if pocket_root:
        sys.path.insert(0, pocket_root)
    from pocket_tts import TTSModel

    old_cwd = Path.cwd()
    os.chdir(config.parent)
    try:
        tts = TTSModel.load_model(config=str(config)).eval()
    finally:
        os.chdir(old_cwd)
    mimi = tts.mimi.eval()
    device = torch.device("cpu")
    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    speakers = sorted({row["speaker"] for row in rows})
    speaker_to_id = {speaker: index for index, speaker in enumerate(speakers)}
    symbols = sorted({phone.get("ipa", "") for row in rows for phone in row.get("phones", [])})
    atom_to_id = {symbol: index + 2 for index, symbol in enumerate(symbols)}
    base_symbols = sorted({symbol for symbol in symbols if symbol not in STOPS} | {"STOP"})
    base_to_id = {symbol: index + 2 for index, symbol in enumerate(base_symbols)}
    base_to_id["STOP"] = base_to_id["STOP"]
    atom_count, base_count = len(atom_to_id) + 2, len(base_to_id) + 2
    mean, std = tts.flow_lm.emb_mean.detach().cpu(), tts.flow_lm.emb_std.detach().cpu()

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    cache_key = {"model_sha256": model_hash, "metadata": str(args.metadata.resolve()), "rows": len(rows)}
    items_by_id = {}
    if args.cache.is_file():
        cached = torch.load(args.cache, map_location="cpu", weights_only=False)
        if cached.get("key") == cache_key:
            items_by_id = cached["items"]
    if not items_by_id:
        for index, row in enumerate(rows, 1):
            path = resolve_audio(row["audio"], args.dataset_root)
            wave = read_audio(path)
            with torch.no_grad():
                latent = mimi.encode_to_latent(torch.from_numpy(wave)[None, None]).float()[0].cpu()
            items_by_id[row["id"]] = {"id": row["id"], "path": str(path), "latent": latent, "duration_s": len(wave) / SR}
            if index % 100 == 0:
                print(f"encoded {index}/{len(rows)}", flush=True)
        torch.save({"key": cache_key, "items": items_by_id}, args.cache)

    frame_rate = float(mimi.frame_rate)
    phone_pair = ("t", "d") if args.holdout == "d" else ("k", "ɡ")
    train_rows = [row for row in rows if row.get("split") == "train"]
    test_rows = [row for row in rows if row.get("split") == "test"]
    items = {}
    for factorized in (False, True):
        train_items, test_items = [], []
        for row in train_rows + test_rows:
            raw = items_by_id[row["id"]]
            features = timeline(row, raw["latent"].shape[0], base_to_id, atom_to_id, speaker_to_id, args.holdout, row.get("split") == "test" and factorized, factorized, frame_rate)
            item = {"id": row["id"], "row": row, "path": raw["path"], "latent": (raw["latent"] - mean) / std, "features": features}
            (train_items if row in train_rows else test_items).append(item)
        items[factorized] = (train_items, test_items)

    calibration, evaluator = fit_evaluator(rows, items_by_id, mimi, phone_pair)
    results = {"status": "DECODED_MINI_COMPOSITION", "holdout": args.holdout, "phone_pair": phone_pair, "model_sha256": model_hash, "latent_dim": int(mean.numel()), "train_rows": len(train_rows), "test_rows": len(test_rows), "calibration": calibration, "models": {}, "started": time.time()}
    decode_rows = [row for row in test_rows if any(phone.get("ipa") == args.holdout for phone in row.get("phones", []))]
    if args.decode_limit and len(decode_rows) > args.decode_limit:
        decode_rows = decode_rows[: args.decode_limit]
    for factorized in (False, True):
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        train_items, test_items = items[factorized]
        net = MiniNet(int(mean.numel()), atom_count, base_count, len(speakers), factorized).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        logs = []
        for step in range(1, args.steps + 1):
            item = train_items[(step * 37) % len(train_items)]
            prediction = net(as_batch(item["features"], device))[0]
            error = (prediction - item["latent"]).pow(2).mean(dim=1)
            loss = error.mean()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            if step in (1, 100, 500, args.steps):
                logs.append({"step": step, "loss": float(loss.detach())})
        train_eval = evaluate_latents(net, train_items, mean, std, device)
        test_eval = evaluate_latents(net, test_items, mean, std, device)
        model_name = "factorized" if factorized else "atomic"
        checkpoint_dir = args.checkpoint_dir or (args.out.parent / f"{args.out.stem}_checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"{model_name}.safetensors"
        safetensors.torch.save_file({key: value.detach().cpu() for key, value in net.state_dict().items()}, str(checkpoint_path))
        decoded = []
        all_scores, all_labels = [], []
        for row in decode_rows:
            item = next(value for value in test_items if value["id"] == row["id"])
            with torch.no_grad():
                prediction = net(as_batch(item["features"], device))[0].cpu() * std + mean
            wave = decode(mimi, prediction[None])
            codec_wave = decode(mimi, (item["latent"] * std + mean)[None])
            row_scores = []
            target_diffs, non_target_diffs = [], []
            for phone in row.get("phones", []):
                if phone.get("ipa") not in phone_pair:
                    continue
                feature = stop_features(wave, phone["start_s"], phone["end_s"])
                codec_feature = stop_features(codec_wave, phone["start_s"], phone["end_s"])
                if feature is None or codec_feature is None:
                    continue
                score = float(evaluator.predict_proba(feature[None])[0, 1])
                label = int(phone["ipa"] == phone_pair[1])
                all_scores.append(score); all_labels.append(label)
                feature_delta = float(np.mean((feature - codec_feature) ** 2))
                (target_diffs if label else non_target_diffs).append(feature_delta)
                row_scores.append({"phone": phone["ipa"], "score": score, "start_s": phone["start_s"], "end_s": phone["end_s"]})
            decoded.append({"id": row["id"], "scores": row_scores, "target_feature_mse_vs_codec": float(np.mean(target_diffs)) if target_diffs else None, "non_target_stop_feature_mse_vs_codec": float(np.mean(non_target_diffs)) if non_target_diffs else None, "duration_s": len(wave) / SR})
        decoded_target_mse = [row["target_feature_mse_vs_codec"] for row in decoded if row["target_feature_mse_vs_codec"] is not None]
        decoded_non_target_mse = [row["non_target_stop_feature_mse_vs_codec"] for row in decoded if row["non_target_stop_feature_mse_vs_codec"] is not None]
        counterfactuals = []
        control_symbol = "t" if args.holdout == "d" else "k"
        for row in decode_rows:
            target_index = next((index for index, phone in enumerate(row.get("phones", [])) if phone.get("ipa") == args.holdout), None)
            if target_index is None:
                continue
            control_row = copy.deepcopy(row)
            control_row["phones"][target_index]["ipa"] = control_symbol
            scores = {}
            phone = row["phones"][target_index]
            for variant, variant_row in (("target", row), ("control", control_row)):
                features = timeline(variant_row, items_by_id[row["id"]]["latent"].shape[0], base_to_id, atom_to_id, speaker_to_id, args.holdout, factorized and variant == "target", factorized, frame_rate)
                with torch.no_grad():
                    prediction = net(as_batch(features, device))[0].cpu() * std + mean
                wave = decode(mimi, prediction[None])
                feature = stop_features(wave, phone["start_s"], phone["end_s"])
                scores[variant] = float(evaluator.predict_proba(feature[None])[0, 1]) if feature is not None else None
            if scores["target"] is not None and scores["control"] is not None:
                counterfactuals.append({"id": row["id"], "target": args.holdout, "control": control_symbol, "target_score": scores["target"], "control_score": scores["control"], "score_delta": scores["target"] - scores["control"]})
        deltas = [item["score_delta"] for item in counterfactuals]
        summary = {"train": train_eval, "test": test_eval, "decoded_rows": len(decoded), "decoded_stop_centers": len(all_scores), "decoded_positive_auc": float(roc_auc_score(all_labels, all_scores)) if len(set(all_labels)) == 2 else None, "decoded_positive_score_median": float(np.median([score for score, label in zip(all_scores, all_labels) if label == 1])) if any(all_labels) else None, "decoded_negative_score_median": float(np.median([score for score, label in zip(all_scores, all_labels) if label == 0])) if not all(label == 1 for label in all_labels) else None, "decoded_target_stop_feature_mse_vs_codec": float(np.mean(decoded_target_mse)) if decoded_target_mse else None, "decoded_non_target_stop_feature_mse_vs_codec": float(np.mean(decoded_non_target_mse)) if decoded_non_target_mse else None, "counterfactual_pairs": len(counterfactuals), "counterfactual_target_minus_control_median": float(np.median(deltas)) if deltas else None, "counterfactual_target_minus_control_positive_fraction": float(np.mean(np.asarray(deltas) > 0)) if deltas else None}
        results["models"][model_name] = {"factorized": factorized, "parameters": sum(parameter.numel() for parameter in net.parameters()), "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path), "logs": logs, "summary": summary, "decoded": decoded, "counterfactuals": counterfactuals}
    results["seed"] = args.seed
    results["elapsed_s"] = time.time() - results["started"]
    results["interpretation"] = "Decoded latent reconstruction and held-out stop-voicing scores test a miniature compositional capability. They do not establish Pocket free-running control, language transfer, or universal phonetic coverage."
    results.pop("started")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": results["status"], "holdout": args.holdout, "models": {key: value["summary"] for key, value in results["models"].items()}, "elapsed_s": results["elapsed_s"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Calibrate and apply a timestamp-free /a/-/i/ vowel frame localizer.

Natural/codec annotated speech supplies speaker-disjoint calibration. Generated
audio is scanned without CTC spans or oracle boundaries. This is a measurement
diagnostic; a detected vowel-like frame is not proof of the requested phone.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SR = 24_000
FRAME = 960
HOP = 240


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


def read_24k(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != SR:
        wave = resample_poly(wave, SR, rate).astype("float32")
    return np.asarray(wave, dtype="float32")


def frame_features(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(wave) < FRAME:
        wave = np.pad(wave, (0, FRAME - len(wave)))
    starts = np.arange(0, len(wave) - FRAME + 1, HOP)
    frames = np.stack([wave[start : start + FRAME] for start in starts], axis=0)
    centers = (starts + FRAME / 2) / SR
    windowed = frames * np.hanning(FRAME).astype("float32")
    power = np.abs(np.fft.rfft(windowed, axis=1)) ** 2
    frequency = np.fft.rfftfreq(FRAME, 1 / SR)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    centroid = (power * frequency[None, :]).sum(axis=1) / (power.sum(axis=1) + 1e-12)
    low = (frequency >= 200) & (frequency <= 1200)
    broad = (frequency >= 100) & (frequency <= 6000)
    low_ratio = power[:, low].sum(axis=1) / (power[:, broad].sum(axis=1) + 1e-12)
    zcr = np.mean(frames[:, 1:] * frames[:, :-1] < 0, axis=1)
    features = np.stack([np.log(rms), np.log1p(centroid), zcr, low_ratio], axis=1)
    return centers.astype("float32"), features.astype("float32")


def labels(centers: np.ndarray, phones: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    presence = np.zeros(len(centers), dtype="int8")
    quality = np.full(len(centers), -1, dtype="int8")
    for phone in phones:
        symbol = phone.get("ipa")
        mask = (centers >= float(phone["start_s"])) & (centers < float(phone["end_s"]))
        if symbol in ("a", "i"):
            presence[mask] = 1
            quality[mask] = int(symbol == "i")
    return presence, quality


def evaluate(model, x: np.ndarray, y: np.ndarray) -> dict:
    score = model.predict_proba(x)[:, 1]
    return {"records": int(len(y)), "positive": int(y.sum()), "auc": float(roc_auc_score(y, score)), "average_precision": float(average_precision_score(y, score))}


def fit(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(x, y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--generated-manifest", type=Path, required=True)
    parser.add_argument("--generated-wav-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pocket-config", type=Path)
    parser.add_argument("--negative-multiplier", type=int, default=4)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    by_variant = {"real": defaultdict(list)}
    if args.pocket_config:
        by_variant["codec"] = defaultdict(list)
    failures = []
    mimi = None
    if args.pocket_config:
        pocket_root = os.environ.get("UPB_POCKET")
        if pocket_root:
            import sys
            sys.path.insert(0, pocket_root)
        from pocket_tts import TTSModel
        from pocket_tts.modules.stateful_module import init_states
        config = args.pocket_config.expanduser().absolute()
        old = Path.cwd()
        os.chdir(config.parent)
        try:
            tts = TTSModel.load_model(config=str(config)).eval()
        finally:
            os.chdir(old)
        mimi = (tts.mimi.eval(), init_states)

    rng = np.random.default_rng(0)
    for row in rows:
        try:
            wave = read_24k(resolve_audio(row["audio"], args.dataset_root))
            variants = [("real", wave)]
            if mimi:
                mimi_model, init_states = mimi
                with torch.no_grad():
                    latent = mimi_model.encode_to_latent(torch.from_numpy(wave)[None, None]).float()
                    steps = int(mimi_model.encoder_frame_rate / mimi_model.frame_rate)
                    state = init_states(mimi_model, 1, latent.shape[1] * steps + 256)
                    restored = mimi_model.decode_from_latent(latent, state).detach().cpu().numpy().reshape(-1)
                variants.append(("codec", restored[: len(wave)]))
            for variant, variant_wave in variants:
                centers, features = frame_features(variant_wave)
                presence, quality = labels(centers, row.get("phones", []))
                positive = np.flatnonzero(presence == 1)
                negative = np.flatnonzero(presence == 0)
                keep = min(len(negative), max(1, len(positive)) * args.negative_multiplier)
                negative = rng.choice(negative, size=keep, replace=False)
                selected = np.concatenate([positive, negative])
                by_variant[variant][row["speaker"]].append((features[selected], presence[selected], features[quality >= 0], quality[quality >= 0]))
        except Exception as exc:
            failures.append({"id": row.get("id"), "error": f"{type(exc).__name__}: {exc}"})

    calibration = {}
    for variant, speakers in by_variant.items():
        directions = {}
        for train_speaker in sorted(speakers):
            train = [item for speaker, values in speakers.items() if speaker == train_speaker for item in values]
            test = [item for speaker, values in speakers.items() if speaker != train_speaker for item in values]
            train_x = np.concatenate([item[0] for item in train]); train_presence = np.concatenate([item[1] for item in train])
            test_x = np.concatenate([item[0] for item in test]); test_presence = np.concatenate([item[1] for item in test])
            train_qx = np.concatenate([item[2] for item in train]); train_q = np.concatenate([item[3] for item in train])
            test_qx = np.concatenate([item[2] for item in test]); test_q = np.concatenate([item[3] for item in test])
            directions[f"train_{train_speaker}"] = {"presence": evaluate(fit(train_x, train_presence), test_x, test_presence), "quality": evaluate(fit(train_qx, train_q), test_qx, test_q)}
        calibration[variant] = directions

    all_items = [item for speakers in by_variant.values() for values in speakers.values() for item in values]
    presence_model = fit(np.concatenate([item[0] for item in all_items]), np.concatenate([item[1] for item in all_items]))
    quality_model = fit(np.concatenate([item[2] for item in all_items]), np.concatenate([item[3] for item in all_items]))
    generated = []
    for item in json.loads(args.generated_manifest.read_text())["records"]:
        try:
            centers, features = frame_features(read_24k(args.generated_wav_root / item["file"]))
            presence = presence_model.predict_proba(features)[:, 1]
            quality = quality_model.predict_proba(features)[:, 1]
            target_score = presence * (quality if item["target"] == "i" else 1.0 - quality)
            active = target_score >= 0.5
            runs = []
            start = None
            for index, value in enumerate(np.r_[active, False]):
                if value and start is None: start = index
                elif not value and start is not None:
                    runs.append({"start_s": float(centers[start] - FRAME / 2 / SR), "end_s": float(centers[index - 1] + FRAME / 2 / SR), "frames": index - start, "max_score": float(np.max(target_score[start:index]))})
                    start = None
            peak = int(np.argmax(target_score)) if len(target_score) else 0
            generated.append({"voice": item["voice"], "context": item["context"], "target": item["target"], "seed": item["seed"], "file": item["file"], "runs": runs, "total_predicted_frames": int(active.sum()), "peak_time_s": float(centers[peak]), "peak_score": float(target_score[peak])})
        except Exception as exc:
            generated.append({"voice": item.get("voice"), "context": item.get("context"), "target": item.get("target"), "seed": item.get("seed"), "error": f"{type(exc).__name__}: {exc}"})
    result = {"status": "TIMESTAMP_FREE_VOWEL_LOCALIZER", "experiment": "vowel_frame_localizer", "frame_s": HOP / SR, "calibration": calibration, "calibration_failures": failures, "generated_records": generated, "interpretation": "The localizer scans generated audio without CTC or oracle boundaries. Speaker-disjoint natural/codec calibration and generated transfer are necessary but not sufficient for phonetic realization."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "calibration_failures": len(failures), "generated": len(generated), "calibration": calibration}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

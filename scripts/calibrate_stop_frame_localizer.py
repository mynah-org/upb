#!/usr/bin/env python3
"""Calibrate and apply a timestamp-free acoustic stop localizer.

Natural/codec phone annotations train the localizer.  Generated inference scans
the complete waveform and does not consume CTC spans or oracle boundaries.
Post-hoc CTC centers, when supplied, are reporting references only.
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
FRAME = 480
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
    wave, sample_rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sample_rate != SR:
        wave = resample_poly(wave, SR, sample_rate).astype("float32")
    return np.asarray(wave, dtype="float32")


def frame_features(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(wave) < FRAME:
        wave = np.pad(wave, (0, FRAME - len(wave)))
    starts = np.arange(0, len(wave) - FRAME + 1, HOP)
    frames = np.stack([wave[start : start + FRAME] for start in starts], axis=0)
    centers = (starts + FRAME / 2) / SR
    window = np.hanning(FRAME).astype("float32")
    windowed = frames * window
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    spectrum = np.abs(np.fft.rfft(windowed, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(FRAME, 1 / SR)
    centroid = (spectrum * frequencies[None, :]).sum(axis=1) / (spectrum.sum(axis=1) + 1e-12)
    zcr = np.mean(frames[:, 1:] * frames[:, :-1] < 0, axis=1)
    low = (frequencies >= 200) & (frequencies <= 1200)
    broad = (frequencies >= 100) & (frequencies <= 6000)
    low_ratio = (spectrum[:, low] * 1.0).sum(axis=1) / (spectrum[:, broad].sum(axis=1) + 1e-12)
    features = np.stack([np.log(rms), np.log1p(centroid), zcr, low_ratio], axis=1)
    return centers.astype("float32"), features.astype("float32")


def labels(centers: np.ndarray, phones: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    stop = np.zeros(len(centers), dtype="int8")
    voiced = np.full(len(centers), -1, dtype="int8")
    for phone in phones:
        symbol = phone.get("ipa")
        mask = (centers >= float(phone["start_s"])) & (centers < float(phone["end_s"]))
        if symbol in ("t", "d"):
            stop[mask] = 1
            voiced[mask] = int(symbol == "d")
    return stop, voiced


def evaluate(model, x: np.ndarray, y: np.ndarray) -> dict:
    score = model.predict_proba(x)[:, 1]
    return {"records": int(len(y)), "positive": int(y.sum()), "auc": float(roc_auc_score(y, score)), "average_precision": float(average_precision_score(y, score))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--generated-manifest", type=Path, required=True)
    parser.add_argument("--generated-wav-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pocket-config", type=Path)
    parser.add_argument("--ctc-audit", type=Path, help="Optional post-hoc CTC reference; never used by the localizer.")
    parser.add_argument("--negative-multiplier", type=int, default=4)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    by_variant: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {"real": defaultdict(list)}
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
        previous_cwd = Path.cwd()
        os.chdir(config.parent)
        try:
            tts = TTSModel.load_model(config=str(config)).eval()
        finally:
            os.chdir(previous_cwd)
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
                    state = init_states(mimi_model, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
                    restored = mimi_model.decode_from_latent(latent, state).detach().cpu().numpy().reshape(-1)
                variants.append(("codec", restored[: len(wave)]))
            for variant, variant_wave in variants:
                centers, features = frame_features(variant_wave)
                stop, voiced = labels(centers, row.get("phones", []))
                positive = np.flatnonzero(stop == 1)
                negative = np.flatnonzero(stop == 0)
                keep = min(len(negative), max(1, len(positive)) * args.negative_multiplier)
                if keep < len(negative):
                    negative = rng.choice(negative, size=keep, replace=False)
                selected = np.concatenate([positive, negative])
                by_variant[variant][row["speaker"]].append((features[selected], stop[selected], voiced[selected]))
        except Exception as exc:
            failures.append({"id": row.get("id"), "error": f"{type(exc).__name__}: {exc}"})

    calibration = {}
    for variant, speakers in by_variant.items():
        directions = {}
        for train_speaker in sorted(speakers):
            train = [item for speaker, values in speakers.items() if speaker == train_speaker for item in values]
            test = [item for speaker, values in speakers.items() if speaker != train_speaker for item in values]
            train_x = np.concatenate([item[0] for item in train])
            train_stop = np.concatenate([item[1] for item in train])
            test_x = np.concatenate([item[0] for item in test])
            test_stop = np.concatenate([item[1] for item in test])
            stop_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(train_x, train_stop)
            train_positive = np.concatenate([item[0][item[2] >= 0] for item in train])
            train_voiced = np.concatenate([item[2][item[2] >= 0] for item in train])
            test_positive = np.concatenate([item[0][item[2] >= 0] for item in test])
            test_voiced = np.concatenate([item[2][item[2] >= 0] for item in test])
            voiced_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(train_positive, train_voiced)
            directions[f"train_{train_speaker}"] = {"stop": evaluate(stop_model, test_x, test_stop), "voicing_on_stop": evaluate(voiced_model, test_positive, test_voiced)}
        calibration[variant] = directions

    all_items = [item for speakers in by_variant.values() for values in speakers.values() for item in values]
    final_x = np.concatenate([item[0] for item in all_items])
    final_stop = np.concatenate([item[1] for item in all_items])
    final_stop_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(final_x, final_stop)
    final_positive = np.concatenate([item[0][item[2] >= 0] for item in all_items])
    final_voiced = np.concatenate([item[2][item[2] >= 0] for item in all_items])
    final_voiced_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(final_positive, final_voiced)

    ctc = {}
    if args.ctc_audit:
        ctc_rows = json.loads(args.ctc_audit.read_text())["generated_records"]
        ctc = {(row["voice"], row["context"], row["seed"], row["target"]): row for row in ctc_rows}
    generated = []
    for item in json.loads(args.generated_manifest.read_text())["records"]:
        try:
            path = args.generated_wav_root / item["file"]
            centers, features = frame_features(read_24k(path))
            stop_probability = final_stop_model.predict_proba(features)[:, 1]
            voiced_probability = final_voiced_model.predict_proba(features)[:, 1]
            active = stop_probability >= 0.5
            runs = []
            start = None
            for index, value in enumerate(np.r_[active, False]):
                if value and start is None:
                    start = index
                elif not value and start is not None:
                    runs.append({"start_s": float(centers[start] - FRAME / 2 / SR), "end_s": float(centers[index - 1] + FRAME / 2 / SR), "frames": index - start, "max_stop_probability": float(np.max(stop_probability[start:index])), "max_voicing_probability": float(np.max(voiced_probability[start:index]))})
                    start = None
            max_stop = int(np.argmax(stop_probability)) if len(stop_probability) else 0
            ctc_row = ctc.get((item["voice"], item["context"], item["seed"], item["target"]), {})
            generated.append({"voice": item["voice"], "context": item["context"], "target": item["target"], "seed": item["seed"], "file": item["file"], "runs": runs, "total_predicted_frames": int(active.sum()), "max_stop_time_s": float(centers[max_stop]) if len(centers) else None, "max_stop_probability": float(stop_probability[max_stop]) if len(stop_probability) else None, "voicing_probability_at_max_stop": float(voiced_probability[max_stop]) if len(voiced_probability) else None, "posthoc_ctc_target_center_s": (0.5 * (ctc_row["alignment"]["spans"][1]["start_s"] + ctc_row["alignment"]["spans"][1]["end_s"]) if ctc_row.get("alignment", {}).get("status") == "OK" else None)})
        except Exception as exc:
            generated.append({"voice": item.get("voice"), "context": item.get("context"), "target": item.get("target"), "seed": item.get("seed"), "file": item.get("file"), "error": f"{type(exc).__name__}: {exc}"})

    result = {"status": "TIMESTAMP_FREE_STOP_LOCALIZER", "experiment": "stop_frame_localizer", "frame_s": HOP / SR, "calibration": calibration, "calibration_failures": failures, "generated_records": generated, "interpretation": "Generated predictions scan the full waveform without CTC or oracle boundaries. Natural/codec speaker-disjoint calibration is necessary but generated-domain validity and phonetic correctness remain open; post-hoc CTC centers are references only."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "calibration_failures": len(failures), "generated": len(generated), "calibration": calibration}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

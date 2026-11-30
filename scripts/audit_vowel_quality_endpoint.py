#!/usr/bin/env python3
"""Calibrate and audit an independent vowel spectral-quality evaluator."""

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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_stop_voicing_endpoint import forced_align, resolve_audio


SR = 24_000
WINDOW_S = 0.040
BANDS = ((200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000))


def read_24k(path: Path) -> np.ndarray:
    wave, sample_rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sample_rate != SR:
        wave = resample_poly(wave, SR, sample_rate).astype("float32")
    return np.asarray(wave, dtype="float32")


def quality_features(wave: np.ndarray, center_s: float) -> np.ndarray | None:
    half = WINDOW_S / 2
    lo = max(0, int(round((center_s - half) * SR)))
    hi = min(len(wave), max(lo + 64, int(round((center_s + half) * SR))))
    if hi - lo < 64:
        return None
    x = wave[lo:hi].astype("float64")
    x -= x.mean()
    window = np.hanning(len(x))
    power = np.abs(np.fft.rfft(x * window, n=1024)) ** 2
    frequency = np.fft.rfftfreq(1024, 1 / SR)
    energies = []
    for low, high in BANDS:
        mask = (frequency >= low) & (frequency < high)
        energies.append(float(np.log(np.sum(power[mask]) + 1e-12)))
    total = float(np.log(np.sum(power[(frequency >= 200) & (frequency <= 8000)]) + 1e-12))
    centroid = float(np.sum(power * frequency) / (np.sum(power) + 1e-12))
    return np.asarray([*energies, total, np.log1p(centroid)], dtype="float32")


def fit_model(train_x, train_y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(train_x, train_y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--generated-manifest", type=Path, required=True)
    parser.add_argument("--generated-wav-root", type=Path, required=True)
    parser.add_argument("--ctc-model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pocket-config", type=Path)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    by_variant: dict[str, dict[str, list[tuple[np.ndarray, int]]]] = {"real": defaultdict(list)}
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
                for phone in row.get("phones", []):
                    if phone.get("ipa") not in ("a", "i"):
                        continue
                    center = 0.5 * (float(phone["start_s"]) + float(phone["end_s"]))
                    feature = quality_features(variant_wave, center)
                    if feature is not None:
                        by_variant[variant][row["speaker"]].append((feature, int(phone["ipa"] == "i")))
        except Exception as exc:
            failures.append({"id": row.get("id"), "error": f"{type(exc).__name__}: {exc}"})

    calibration = {}
    for variant, speakers in by_variant.items():
        calibration[variant] = {}
        directions = {}
        for train_speaker in sorted(speakers):
            train = [item for speaker, values in speakers.items() if speaker == train_speaker for item in values]
            test = [item for speaker, values in speakers.items() if speaker != train_speaker for item in values]
            train_x = np.stack([item[0] for item in train]); train_y = np.asarray([item[1] for item in train])
            test_x = np.stack([item[0] for item in test]); test_y = np.asarray([item[1] for item in test])
            model = fit_model(train_x, train_y)
            directions[f"train_{train_speaker}"] = {"records": len(test_y), "positive": int(test_y.sum()), "auc": float(roc_auc_score(test_y, model.predict_proba(test_x)[:, 1]))}
        calibration[variant] = directions

    all_items = [item for speakers in by_variant.values() for values in speakers.values() for item in values]
    final_model = fit_model(np.stack([item[0] for item in all_items]), np.asarray([item[1] for item in all_items]))

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    ctc_dir = args.ctc_model_dir
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(ctc_dir).eval()
    vocab = {token: int(value) for token, value in json.loads((ctc_dir / "vocab.json").read_text()).items()}
    frame_s = float(ctc_model.config.inputs_to_logits_ratio) / 16_000
    generated = []
    for item in json.loads(args.generated_manifest.read_text())["records"]:
        try:
            path = args.generated_wav_root / item["file"]
            wave16, sample_rate = sf.read(path, dtype="float32")
            if wave16.ndim == 2: wave16 = wave16.mean(axis=1)
            if sample_rate != 16_000: wave16 = resample_poly(wave16, 16_000, sample_rate).astype("float32")
            with torch.no_grad():
                logits = ctc_model(extractor(wave16, sampling_rate=16_000, return_tensors="pt").input_values).logits[0].cpu()
            alignment = forced_align(logits, [vocab[item["context"]], vocab[item["target"]], vocab[item["context"]]], vocab["<pad>"], frame_s)
            row = {"voice": item["voice"], "context": item["context"], "target": item["target"], "seed": item["seed"], "file": item["file"], "duration_s": item["duration_s"], "alignment": alignment}
            if alignment["status"] == "OK":
                wave24 = read_24k(path); spans = alignment["spans"]
                target_center = 0.5 * (spans[1]["start_s"] + spans[1]["end_s"])
                target_feature = quality_features(wave24, target_center)
                row["target_feature"] = target_feature.tolist()
                row["quality_score"] = float(final_model.predict_proba(np.asarray([target_feature]))[0, 1])
                row["neighbor_scores"] = [float(final_model.predict_proba(np.asarray([quality_features(wave24, 0.5 * (span["start_s"] + span["end_s"]))]))[0, 1]) for span in (spans[0], spans[2])]
            generated.append(row)
        except Exception as exc:
            generated.append({"voice": item.get("voice"), "context": item.get("context"), "target": item.get("target"), "seed": item.get("seed"), "file": item.get("file"), "error": f"{type(exc).__name__}: {exc}"})

    grouped = defaultdict(dict)
    for row in generated:
        if "quality_score" in row:
            grouped[(row["voice"], row["context"], row["seed"])][row["target"]] = row
    pairs = [value for value in grouped.values() if set(value) == {"a", "i"}]
    deltas = [pair["i"]["quality_score"] - pair["a"]["quality_score"] for pair in pairs]
    spans = [row["alignment"]["spans"][1]["frames"] for row in generated if row.get("alignment", {}).get("status") == "OK"]
    result = {"status": "DIAGNOSTIC_VOWEL_QUALITY", "experiment": "vowel_quality_endpoint_audit", "calibration": calibration, "calibration_failures": failures, "generated_records": generated, "summary": {"pairs": len(pairs), "valid_alignments": len(spans), "one_frame_fraction": float(np.mean(np.asarray(spans) <= 1)) if spans else None, "i_minus_a_score_median": float(np.median(deltas)) if deltas else None, "i_minus_a_positive_fraction": float(np.mean(np.asarray(deltas) > 0)) if deltas else None, "duration_i_minus_a_median_s": float(np.median([pair["i"]["duration_s"] - pair["a"]["duration_s"] for pair in pairs])) if pairs else None}, "interpretation": "Natural/codec spectral calibration is independent of the generator. Generated scores use transcript-forced CTC spans for localization and remain diagnostic; one-frame spans fail the local phonetic promotion gate."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "calibration_failures": len(failures), "generated": len(generated), "summary": result["summary"], "calibration": calibration}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

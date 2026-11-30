#!/usr/bin/env python3
"""Calibrate a temporal CTC-feature localizer and apply it to generated audio.

The localizer is trained only from annotated natural speech (and, optionally,
Mimi reconstructions).  It predicts whether a CTC frame belongs to the target
quantity vowel; it does not receive generated phone boundaries or timeline
centers.  Generated run lengths are diagnostic until a separate generated
positive control validates the localizer in-domain.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
    if sample_rate != 24_000:
        wave = resample_poly(wave, 24_000, sample_rate).astype("float32")
    return np.asarray(wave, dtype="float32")


def ctc_features(logits: torch.Tensor, short_id: int, long_id: int) -> np.ndarray:
    """Build temporal features from current and neighboring CTC frames."""
    logp = torch.log_softmax(logits, dim=-1).numpy()
    active = np.logaddexp(logp[:, short_id], logp[:, long_id])
    base = np.stack([logp[:, short_id], logp[:, long_id], active], axis=1)
    columns = []
    for offset in (-2, -1, 0, 1, 2):
        shifted = np.roll(base, offset, axis=0)
        if offset < 0:
            shifted[offset:] = shifted[offset - 1]
        elif offset > 0:
            shifted[:offset] = shifted[offset]
        columns.append(shifted)
    return np.concatenate(columns, axis=1).astype("float32")


def frame_labels(frame_count: int, frame_s: float, targets: list[dict]) -> np.ndarray:
    centers = (np.arange(frame_count) + 0.5) * frame_s
    labels = np.zeros(frame_count, dtype=np.int8)
    for target in targets:
        lo, hi = float(target["start_s"]), float(target["end_s"])
        labels[(centers >= lo) & (centers < hi)] = 1
    return labels


def contiguous_runs(active: np.ndarray) -> list[tuple[int, int]]:
    runs = []
    start = None
    for index, value in enumerate(active.tolist() + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    return runs


def evaluate(model, data: list[dict]) -> dict:
    if not data:
        return {"status": "INSUFFICIENT", "frames": len(data), "auc": None, "average_precision": None}
    x = np.concatenate([row["features"] for row in data], axis=0)
    y = np.concatenate([row["labels"] for row in data], axis=0)
    if len(np.unique(y)) < 2:
        return {"status": "INSUFFICIENT", "frames": len(y), "auc": None, "average_precision": None}
    score = model.predict_proba(x)[:, 1]
    return {
        "status": "OK",
        "frames": int(len(y)),
        "positive_frames": int(y.sum()),
        "auc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "threshold_0_5_positive_fraction": float(np.mean(score >= 0.5)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--ctc-model-dir", type=Path, required=True)
    parser.add_argument("--generated-manifest", type=Path,
                        help="C11-style generated manifest with a file field.")
    parser.add_argument(
        "--generated-intervention-results", type=Path,
        help="C15 results.json; apply the localizer to target/control WAVs and compare with known insertion windows.",
    )
    parser.add_argument("--generated-wav-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pocket-config", type=Path, help="Optional immutable Pocket config for Mimi calibration.")
    parser.add_argument("--negative-multiplier", type=int, default=4)
    args = parser.parse_args()

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    ctc_dir = args.ctc_model_dir
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(ctc_dir)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(ctc_dir).eval()
    vocab = json.loads((ctc_dir / "vocab.json").read_text())
    short_id, long_id = int(vocab["a"]), int(vocab["aː"])
    frame_s = float(ctc_model.config.inputs_to_logits_ratio) / 16_000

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

    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    by_variant: dict[str, dict[str, list[dict]]] = {"real": {}}
    if mimi is not None:
        by_variant["codec"] = {}
    failures = []
    rng = np.random.default_rng(0)
    for row in rows:
        try:
            wave = read_24k(resolve_audio(row["audio"], args.dataset_root))
            variants = [("real", wave)]
            if mimi is not None:
                mimi_model, init_states = mimi
                with torch.no_grad():
                    latent = mimi_model.encode_to_latent(torch.from_numpy(wave)[None, None]).float()
                    steps = int(mimi_model.encoder_frame_rate / mimi_model.frame_rate)
                    state = init_states(mimi_model, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
                    restored = mimi_model.decode_from_latent(latent, state).detach().cpu().numpy().reshape(-1)
                variants.append(("codec", restored[: len(wave)]))
            for variant, variant_wave in variants:
                ctc_wave = resample_poly(variant_wave, 16_000, 24_000).astype("float32")
                with torch.no_grad():
                    logits = ctc_model(extractor(ctc_wave, sampling_rate=16_000, return_tensors="pt").input_values).logits[0].cpu()
                features = ctc_features(logits, short_id, long_id)
                labels = frame_labels(len(features), frame_s, row.get("targets", []))
                positive = np.flatnonzero(labels == 1)
                negative = np.flatnonzero(labels == 0)
                keep_negative = min(len(negative), max(1, len(positive)) * args.negative_multiplier)
                if keep_negative < len(negative):
                    negative = rng.choice(negative, size=keep_negative, replace=False)
                selected = np.concatenate([positive, negative])
                bucket = by_variant[variant].setdefault(row["speaker"], [])
                bucket.append({"features": features[selected], "labels": labels[selected]})
        except Exception as exc:
            failures.append({"id": row.get("id"), "error": f"{type(exc).__name__}: {exc}"})

    speakers = sorted(by_variant["real"])
    calibration = {}
    for variant, speaker_data in by_variant.items():
        directions = {}
        for train_speaker in speakers:
            train = [item for speaker, items in speaker_data.items() if speaker == train_speaker for item in items]
            test = [item for speaker, items in speaker_data.items() if speaker != train_speaker for item in items]
            train_x = np.concatenate([item["features"] for item in train], axis=0)
            train_y = np.concatenate([item["labels"] for item in train], axis=0)
            test_data = [{"features": item["features"], "labels": item["labels"], "label": int(item["labels"].sum() > 0)} for item in test]
            localizer = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0))
            localizer.fit(train_x, train_y)
            directions[f"train_{train_speaker}"] = evaluate(localizer, test_data)
        calibration[variant] = directions

    # Fit the final diagnostic localizer on all calibrated real/codec frames.
    all_train = [item for speaker_items in by_variant["real"].values() for item in speaker_items]
    if "codec" in by_variant:
        all_train += [item for speaker_items in by_variant["codec"].values() for item in speaker_items]
    final_x = np.concatenate([item["features"] for item in all_train], axis=0)
    final_y = np.concatenate([item["labels"] for item in all_train], axis=0)
    final_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)).fit(final_x, final_y)

    if bool(args.generated_manifest) == bool(args.generated_intervention_results):
        raise SystemExit("provide exactly one of --generated-manifest or --generated-intervention-results")

    def predict_generated(path: Path) -> dict:
        wave, sample_rate = sf.read(path, dtype="float32")
        if wave.ndim == 2:
            wave = wave.mean(axis=1)
        if sample_rate != 16_000:
            wave = resample_poly(wave, 16_000, sample_rate).astype("float32")
        with torch.no_grad():
            logits = ctc_model(extractor(wave, sampling_rate=16_000, return_tensors="pt").input_values).logits[0].cpu()
        features = ctc_features(logits, short_id, long_id)
        probability = final_model.predict_proba(features)[:, 1]
        runs = contiguous_runs(probability >= 0.5)
        return {
            "runs": [{"start_s": start * frame_s, "end_s": end * frame_s, "frames": end - start} for start, end in runs],
            "total_predicted_frames": int(sum(end - start for start, end in runs)),
            "max_run_frames": int(max((end - start for start, end in runs), default=0)),
            "max_probability": float(probability.max()) if len(probability) else 0.0,
        }

    generated_manifest = json.loads(args.generated_manifest.read_text()) if args.generated_manifest else None
    generated = []
    if generated_manifest is not None:
        for item in generated_manifest["records"]:
            prediction = predict_generated(args.generated_wav_root / item["file"])
            generated.append({
                "voice": item["voice"], "context": item["context"], "quantity": item["quantity"], "seed": item["seed"],
                **prediction,
            })
    else:
        intervention = json.loads(args.generated_intervention_results.read_text())
        for item in intervention["records"]:
            window_start_s = (int(item["target_frame"]) + 1) / float(intervention["frame_rate_hz"])
            window_end_s = window_start_s + 1 / float(intervention["frame_rate_hz"])
            for kind, file_key, frame_key in (
                ("target", "target_file", "target_frame"),
                ("control", "control_file", "control_frame"),
            ):
                prediction = predict_generated(args.generated_wav_root / item[file_key])
                overlap = []
                for run in prediction["runs"]:
                    overlap_s = max(0.0, min(run["end_s"], window_end_s) - max(run["start_s"], window_start_s))
                    if overlap_s > 0:
                        overlap.append({"run": run, "overlap_s": overlap_s})
                generated.append({
                    "voice": item["voice"], "context": item["context"], "quantity": item["quantity"], "seed": item["seed"],
                    "intervention": kind, "file": item[file_key],
                    "known_frame": int(item[frame_key]),
                    "known_window_s": [window_start_s, window_end_s],
                    "known_window_overlap": overlap,
                    **prediction,
                })

    result = {
        "status": "DIAGNOSTIC_LOCALIZER",
        "evaluator": "ctc_logprob_temporal_localizer",
        "ctc_model_snapshot": ctc_dir.name,
        "ctc_frame_s": frame_s,
        "calibration": calibration,
        "calibration_failures": failures,
        "generated_records": generated,
        "generated_input": str(args.generated_intervention_results or args.generated_manifest),
        "interpretation": "Speaker-disjoint natural/codec frame calibration is required but not sufficient. Generated runs remain diagnostic until a generated positive control demonstrates localizer validity and neighboring preservation.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "calibration_failures": len(failures), "generated": len(generated), "calibration": calibration}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

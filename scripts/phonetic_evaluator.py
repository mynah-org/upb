#!/usr/bin/env python3
"""Modular acoustic evaluator for annotated phonetic spans.

The localization contract is explicit: annotation centers select a fixed local
window, while all features are measured from waveform samples only. This makes
the calibration valid for measuring a capability, but not yet a generated-speech
localizer. The latter can be plugged in later (Allosaurus/CTC/forced alignment)
without changing the property measurer.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError:
    LogisticRegression = None

try:
    import parselmouth
except ModuleNotFoundError:
    parselmouth = None


def read_audio(path, target_sr=16000):
    path = str(path).replace("/root/upb-remote", os.environ.get("UPB_ROOT", "/root/upb-remote"))
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != target_sr:
        x = resample_poly(x, target_sr, sr).astype("float32")
    return np.asarray(x, dtype=np.float64), target_sr


def _frames(x, sr, frame_s=0.020, hop_s=0.005):
    n = max(8, int(round(frame_s * sr)))
    h = max(1, int(round(hop_s * sr)))
    if len(x) < n:
        return np.zeros((0, n), dtype=np.float64), np.zeros(0)
    starts = np.arange(0, len(x) - n + 1, h, dtype=int)
    return np.stack([x[i:i + n] for i in starts]), (starts + n / 2) / sr


def _periodicity(frame, sr):
    frame = frame - np.mean(frame)
    norm = np.sqrt(np.sum(frame * frame) + 1e-12)
    if norm < 1e-6:
        return 0.0, None
    ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = max(1, int(sr / 500)), min(len(ac) - 1, int(sr / 50))
    if hi <= lo:
        return 0.0, None
    lag = lo + int(np.argmax(ac[lo:hi + 1]))
    return float(ac[lag]), float(sr / lag)


def measure_waveform(x, sr, center_s, window_s=0.18):
    """Measure a fixed center window; no annotated duration is used."""
    center = int(round(center_s * sr))
    radius = int(round(window_s * sr))
    lo, hi = max(0, center - radius), min(len(x), center + radius)
    y = x[lo:hi]
    frames, times = _frames(y, sr)
    if len(frames) == 0:
        return {"status": "INVALID", "reason": "too_short"}
    energy = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    q10, q90 = np.percentile(energy, [10, 90])
    threshold = max(q10 * 2.5, q10 + 0.20 * (q90 - q10))
    active = energy >= threshold
    absolute_times = times + lo / sr
    mid = int(np.argmin(np.abs(absolute_times - center_s)))
    if not bool(active[mid]):
        local_active_s = 0.0
    else:
        a = b = mid
        while a > 0 and active[a - 1]:
            a -= 1
        while b + 1 < len(active) and active[b + 1]:
            b += 1
        local_active_s = float(absolute_times[b] - absolute_times[a] + 0.020)
    center_frame = frames[mid] * np.hanning(len(frames[mid]))
    periodicity, f0 = _periodicity(center_frame, sr)
    spec = np.abs(np.fft.rfft(center_frame)) ** 2
    freqs = np.fft.rfftfreq(len(center_frame), 1 / sr)
    spectral_centroid = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))
    result = {
        "status": "OK",
        "active_duration_s": local_active_s,
        "active_fraction": float(np.mean(active)),
        "rms_center": float(np.sqrt(np.mean(center_frame * center_frame) + 1e-12)),
        "rms_q90_q10": float((q90 + 1e-12) / (q10 + 1e-12)),
        "periodicity": periodicity,
        "f0_hz": f0,
        "spectral_centroid_hz": spectral_centroid,
        "window_s": window_s,
    }
    if parselmouth is not None:
        try:
            snd = parselmouth.Sound(y, sampling_frequency=sr)
            pitch = snd.to_pitch(time_step=0.01, pitch_floor=50, pitch_ceiling=500)
            vals = pitch.selected_array["frequency"]
            vals = vals[np.isfinite(vals) & (vals > 0)]
            result["praat_f0_median_hz"] = float(np.median(vals)) if len(vals) else None
        except Exception as exc:
            result["praat_error"] = f"{type(exc).__name__}: {exc}"
    return result


def targets_from_row(row):
    if row.get("targets"):
        return row["targets"]
    out = []
    for phone in row.get("phones", []):
        xs = phone.get("xsampa")
        if xs in {"a", "a:"}:
            out.append({"type": "long" if xs == "a:" else "short", "start_s": phone["start_s"], "end_s": phone["end_s"]})
    return out


def safe_auc(labels, scores):
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    good = np.isfinite(scores)
    labels, scores = labels[good], scores[good]
    return float(roc_auc_score(labels, scores)) if len(set(labels.tolist())) == 2 else None


def classifier_auc(records, speakers):
    if LogisticRegression is None:
        return {"status": "UNAVAILABLE", "reason": "scikit-learn missing"}
    feature_names = ["active_duration_s", "active_fraction", "rms_center", "rms_q90_q10", "periodicity", "f0_hz", "spectral_centroid_hz"]
    out = {}
    for train_speaker in speakers:
        test_speakers = [s for s in speakers if s != train_speaker]
        train = [r for r in records if r["speaker"] == train_speaker and r["measurement"]["status"] == "OK"]
        test = [r for r in records if r["speaker"] in test_speakers and r["measurement"]["status"] == "OK"]
        train = [r for r in train if all(r["measurement"].get(k) is not None for k in feature_names)]
        test = [r for r in test if all(r["measurement"].get(k) is not None for k in feature_names)]
        if not train or not test or len({r["label"] for r in train}) < 2:
            out[train_speaker] = {"status": "INSUFFICIENT", "train": len(train), "test": len(test)}
            continue
        X = np.asarray([[r["measurement"][k] for k in feature_names] for r in train])
        Xt = np.asarray([[r["measurement"][k] for k in feature_names] for r in test])
        y = np.asarray([r["label"] for r in train], dtype=int)
        yt = np.asarray([r["label"] for r in test], dtype=int)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))
        model.fit(X, y)
        out[train_speaker] = {"status": "OK", "train": len(train), "test": len(test), "auc": safe_auc(yt, model.predict_proba(Xt)[:, 1]), "test_speakers": test_speakers}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--window-s", type=float, default=0.18)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    if args.max_rows:
        rows = rows[:args.max_rows]
    records = []
    failures = []
    for row in rows:
        try:
            x, sr = read_audio(row["audio"])
            for target in targets_from_row(row):
                center = 0.5 * (float(target["start_s"]) + float(target["end_s"]))
                measurement = measure_waveform(x, sr, center, window_s=args.window_s)
                records.append({"id": row["id"], "speaker": row["speaker"], "label": int(target["type"] == "long"), "label_name": target["type"], "center_s": center, "measurement": measurement})
        except Exception as exc:
            failures.append({"id": row.get("id"), "speaker": row.get("speaker"), "error": f"{type(exc).__name__}: {exc}"})
    speakers = sorted({r["speaker"] for r in records})
    feature_names = ["active_duration_s", "active_fraction", "rms_center", "rms_q90_q10", "periodicity", "f0_hz", "spectral_centroid_hz"]
    feature_auc = {k: safe_auc([r["label"] for r in records], [r["measurement"].get(k, np.nan) for r in records]) for k in feature_names}
    result = {"status": "CALIBRATION", "localizer": f"annotated center + fixed {2 * args.window_s:.3f}-s waveform window", "window_s": args.window_s, "measurer": "RMS envelope, periodicity, spectral centroid, autocorrelation F0" + (" + Parselmouth F0" if parselmouth is not None else ""), "praat_available": parselmouth is not None, "rows": len(rows), "target_occurrences": len(records), "failures": failures, "speakers": speakers, "short": sum(r["label"] == 0 for r in records), "long": sum(r["label"] == 1 for r in records), "feature_auc_pooled": feature_auc, "speaker_disjoint_classifier": classifier_auc(records, speakers), "records": records, "limitations": ["annotation center supplies localization", "quantity class is DoReCo annotation", "generated audio requires a separate localizer", "features are exploratory until validated on counterfactual controls"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "rows", "target_occurrences", "short", "long", "feature_auc_pooled", "speaker_disjoint_classifier")}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Speaker-normalized acoustic quantity calibration.

The existing evaluator classifies a target-centered waveform window directly.
This control asks whether within-utterance contrasts against nearby windows
remove enough speaker/recording variation to transfer across the two Beja
speakers. Annotation centers are used only for localization; the features are
computed from waveform samples. This remains a calibration experiment, not a
generated-speech localizer or phonetic promotion result.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phonetic_evaluator import measure_waveform, read_audio, targets_from_row


FEATURES = (
    "active_duration_s",
    "active_fraction",
    "rms_center",
    "rms_q90_q10",
    "periodicity",
    "f0_hz",
    "spectral_centroid_hz",
)


def resolve_context_centers(center_s, duration_s, offset_s):
    candidates = [center_s - offset_s, center_s + offset_s]
    return [x for x in candidates if offset_s <= x <= duration_s - offset_s]


def relative_features(target, contexts):
    out = {}
    for key in FEATURES:
        target_value = float(target.get(key, np.nan))
        values = [float(x.get(key, np.nan)) for x in contexts]
        values = [x for x in values if np.isfinite(x)]
        if not np.isfinite(target_value) or not values:
            out[key + "_delta"] = np.nan
            out[key + "_ratio"] = np.nan
            continue
        background = float(np.mean(values))
        out[key + "_delta"] = target_value - background
        out[key + "_ratio"] = (target_value + 1e-6) / (background + 1e-6)
    return out


def auc(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    good = np.isfinite(scores)
    labels, scores = labels[good], scores[good]
    if len(set(labels.tolist())) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def bootstrap_ci(labels, scores, seed=0, draws=1000):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        idx = rng.integers(0, len(labels), len(labels))
        value = auc(labels[idx], scores[idx])
        if value is not None:
            values.append(value)
    if not values:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def grouped_bootstrap_ci(labels, scores, groups, seed=0, draws=1000):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == group) for group in chosen])
        value = auc(labels[idx], scores[idx])
        if value is not None:
            values.append(value)
    if not values:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def classifier_auc(records, speakers, feature_names):
    result = {}
    for train_speaker in speakers:
        train = [r for r in records if r["speaker"] == train_speaker]
        test = [r for r in records if r["speaker"] != train_speaker]
        train = [r for r in train if all(np.isfinite(r["features"].get(k, np.nan)) for k in feature_names)]
        test = [r for r in test if all(np.isfinite(r["features"].get(k, np.nan)) for k in feature_names)]
        if len({r["label"] for r in train}) < 2 or len({r["label"] for r in test}) < 2:
            result[train_speaker] = {"status": "INSUFFICIENT", "train": len(train), "test": len(test)}
            continue
        x = np.asarray([[r["features"][k] for k in feature_names] for r in train])
        xt = np.asarray([[r["features"][k] for k in feature_names] for r in test])
        y = np.asarray([r["label"] for r in train], dtype=int)
        yt = np.asarray([r["label"] for r in test], dtype=int)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))
        model.fit(x, y)
        scores = model.predict_proba(xt)[:, 1]
        test_groups = np.asarray([r["id"] for r in test])
        result[train_speaker] = {
            "status": "OK",
            "train": len(train),
            "test": len(test),
            "auc": auc(yt, scores),
            "auc_bootstrap_ci95": bootstrap_ci(yt, scores),
            "auc_group_bootstrap_ci95": grouped_bootstrap_ci(yt, scores, test_groups),
            "test_speakers": sorted({r["speaker"] for r in test}),
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window-s", type=float, default=0.18)
    ap.add_argument("--context-offset-s", type=float, default=0.32)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    records, failures = [], []
    for row in rows:
        try:
            wave, sr = read_audio(row["audio"])
            duration_s = len(wave) / sr
            for target in targets_from_row(row):
                center = 0.5 * (float(target["start_s"]) + float(target["end_s"]))
                centers = resolve_context_centers(center, duration_s, args.context_offset_s)
                if not centers:
                    continue
                target_measurement = measure_waveform(wave, sr, center, args.window_s)
                context_measurements = [measure_waveform(wave, sr, c, args.window_s) for c in centers]
                features = relative_features(target_measurement, context_measurements)
                records.append({
                    "id": row["id"],
                    "file_id": row.get("file_id"),
                    "speaker": row["speaker"],
                    "label": int(target["type"] == "long"),
                    "label_name": target["type"],
                    "center_s": center,
                    "context_centers_s": centers,
                    "features": features,
                })
        except Exception as exc:
            failures.append({"id": row.get("id"), "speaker": row.get("speaker"), "error": f"{type(exc).__name__}: {exc}"})

    delta_names = [k + "_delta" for k in FEATURES]
    ratio_names = [k + "_ratio" for k in FEATURES]
    speakers = sorted({r["speaker"] for r in records})
    result = {
        "status": "RELATIVE_CALIBRATION",
        "window_s": args.window_s,
        "context_offset_s": args.context_offset_s,
        "localizer": "annotated target center plus fixed nearby waveform windows",
        "rows": len(rows),
        "target_occurrences": len(records),
        "failures": failures,
        "speakers": speakers,
        "short": sum(r["label"] == 0 for r in records),
        "long": sum(r["label"] == 1 for r in records),
        "speaker_disjoint_delta_classifier": classifier_auc(records, speakers, delta_names),
        "speaker_disjoint_ratio_classifier": classifier_auc(records, speakers, ratio_names),
        "limitations": [
            "annotation center supplies localization",
            "nearby windows are not annotated non-target phone controls",
            "quantity class is DoReCo annotation",
            "generated audio requires a separate localizer",
        ],
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "rows", "target_occurrences", "short", "long", "speaker_disjoint_delta_classifier", "speaker_disjoint_ratio_classifier")}, indent=2))


if __name__ == "__main__":
    main()

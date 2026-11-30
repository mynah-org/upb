#!/usr/bin/env python3
"""Probe quantity composition on independently measured natural-speech features.

The held-out task removes every long token of one base vowel while retaining
its short tokens. An atomic base-times-quantity code has no representation for
the missing combination; a factorized code shares one quantity channel across
base vowels. This is a representation diagnostic, not a speech generator or
evidence of free-running transfer.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder

from phonetic_evaluator import measure_waveform, read_audio


BASE_VOWELS = ("a", "e", "i", "o", "u")
TARGET_FEATURES = ("active_duration_s", "periodicity", "spectral_centroid_hz")


def encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def extract(metadata):
    rows = [json.loads(line) for line in metadata.read_text().splitlines()]
    records = []
    for row in rows:
        wave, sr = read_audio(row["audio"])
        for phone in row.get("phones", []):
            xs = phone.get("xsampa", "")
            base = xs[:-1] if xs.endswith(":") else xs
            if base not in BASE_VOWELS or xs not in {base, base + ":"}:
                continue
            center = 0.5 * (float(phone["start_s"]) + float(phone["end_s"]))
            measurement = measure_waveform(wave, sr, center, window_s=0.18)
            if measurement.get("status") != "OK":
                continue
            if any(measurement.get(key) is None for key in TARGET_FEATURES):
                continue
            records.append({
                "id": row["id"],
                "speaker": row["speaker"],
                "base": base,
                "quantity": int(xs.endswith(":")),
                "quantity_name": "long" if xs.endswith(":") else "short",
                "features": {key: float(measurement[key]) for key in TARGET_FEATURES},
            })
    return records


def design(train, test, factorized):
    speakers = encoder()
    speaker_train = speakers.fit_transform(np.asarray([[r["speaker"]] for r in train]))
    speaker_test = speakers.transform(np.asarray([[r["speaker"]] for r in test]))
    if factorized:
        bases = encoder()
        base_train = bases.fit_transform(np.asarray([[r["base"]] for r in train]))
        base_test = bases.transform(np.asarray([[r["base"]] for r in test]))
        return np.concatenate([base_train, speaker_train, np.asarray([[r["quantity"]] for r in train])], axis=1), np.concatenate([base_test, speaker_test, np.asarray([[r["quantity"]] for r in test])], axis=1)
    pairs = encoder()
    pair_train = pairs.fit_transform(np.asarray([[f"{r['base']}|{r['quantity']}"] for r in train]))
    pair_test = pairs.transform(np.asarray([[f"{r['base']}|{r['quantity']}"] for r in test]))
    return np.concatenate([pair_train, speaker_train], axis=1), np.concatenate([pair_test, speaker_test], axis=1)


def fit_eval(train, test, key, factorized):
    x_train, x_test = design(train, test, factorized)
    y_train = np.asarray([r["features"][key] for r in train])
    y_test = np.asarray([r["features"][key] for r in test])
    model = Ridge(alpha=1.0).fit(x_train, y_train)
    prediction = model.predict(x_test)
    by_quantity = {}
    for quantity, name in ((0, "short"), (1, "long")):
        mask = np.asarray([r["quantity"] == quantity for r in test])
        if mask.any():
            by_quantity[name] = {
                "n": int(mask.sum()),
                "true_mean": float(y_test[mask].mean()),
                "predicted_mean": float(prediction[mask].mean()),
                "mae": float(mean_absolute_error(y_test[mask], prediction[mask])),
            }
    return {
        "mse": float(mean_squared_error(y_test, prediction)),
        "mae": float(mean_absolute_error(y_test, prediction)),
        "by_quantity": by_quantity,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    records = extract(args.metadata)
    results = {}
    speakers = sorted({r["speaker"] for r in records})
    for heldout in BASE_VOWELS:
        train = [r for r in records if not (r["base"] == heldout and r["quantity"] == 1)]
        test = [r for r in records if r["base"] == heldout]
        speaker_disjoint = {}
        for train_speaker in speakers:
            train_sd = [r for r in train if r["speaker"] == train_speaker]
            test_sd = [r for r in test if r["speaker"] != train_speaker]
            speaker_disjoint[f"train_{train_speaker}"] = {
                "train_records": len(train_sd),
                "test_records": len(test_sd),
                "test_short": sum(r["quantity"] == 0 for r in test_sd),
                "test_long": sum(r["quantity"] == 1 for r in test_sd),
                "models": {
                    "atomic_pair": {key: fit_eval(train_sd, test_sd, key, False) for key in TARGET_FEATURES},
                    "factorized_quantity": {key: fit_eval(train_sd, test_sd, key, True) for key in TARGET_FEATURES},
                },
            }
        results[heldout] = {
            "train_records": len(train),
            "test_records": len(test),
            "test_short": sum(r["quantity"] == 0 for r in test),
            "test_long": sum(r["quantity"] == 1 for r in test),
            "models": {
                "atomic_pair": {key: fit_eval(train, test, key, False) for key in TARGET_FEATURES},
                "factorized_quantity": {key: fit_eval(train, test, key, True) for key in TARGET_FEATURES},
            },
            "speaker_disjoint": speaker_disjoint,
        }
    result = {
        "status": "COMPOSITIONAL_ACOUSTIC_PROBE",
        "metadata": args.metadata.name,
        "records": len(records),
        "base_vowels": BASE_VOWELS,
        "target_features": TARGET_FEATURES,
        "holdout": "all long tokens of one base vowel; short tokens retained",
        "results": results,
        "limitations": [
            "natural DoReCo labels provide supervision and localization",
            "linear acoustic probe is not a generative model",
            "speaker and context variation are only partially controlled",
            "held-out quantity composition does not establish decoded or free-running transfer",
        ],
        "interpretation": "Factorized-versus-atomic error differences test whether a shared quantity channel extrapolates across a held-out base-vowel combination; no UPB promotion follows without decoded acoustic realization and independent held-out controls.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "records": result["records"], "results": result["results"]}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Test factorized place/voicing coding on independently measured stop audio.

This is a compact representation diagnostic.  It does not train or decode a
speech generator and cannot establish free-running phonetic composition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder

from audit_stop_voicing_endpoint import read_24k, resolve_audio, stop_features


PHONES = {"t": ("alveolar", 0), "d": ("alveolar", 1), "k": ("velar", 0), "ɡ": ("velar", 1)}
FEATURES = ("log_energy", "periodicity", "low_frequency_ratio")


def make_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def design(train: list[dict], test: list[dict], factorized: bool) -> tuple[np.ndarray, np.ndarray]:
    speaker_encoder = make_encoder().fit(np.asarray([[row["speaker"]] for row in train], dtype=object))
    speakers_train = speaker_encoder.transform(np.asarray([[row["speaker"]] for row in train], dtype=object))
    speakers_test = speaker_encoder.transform(np.asarray([[row["speaker"]] for row in test], dtype=object))
    if factorized:
        place_encoder = make_encoder().fit(np.asarray([[row["place"]] for row in train], dtype=object))
        places_train = place_encoder.transform(np.asarray([[row["place"]] for row in train], dtype=object))
        places_test = place_encoder.transform(np.asarray([[row["place"]] for row in test], dtype=object))
        voicing_train = np.asarray([[row["voicing"]] for row in train], dtype="float32")
        voicing_test = np.asarray([[row["voicing"]] for row in test], dtype="float32")
        return np.concatenate([places_train, voicing_train, speakers_train], axis=1), np.concatenate([places_test, voicing_test, speakers_test], axis=1)
    phone_encoder = make_encoder().fit(np.asarray([[row["phone"]] for row in train], dtype=object))
    phones_train = phone_encoder.transform(np.asarray([[row["phone"]] for row in train], dtype=object))
    phones_test = phone_encoder.transform(np.asarray([[row["phone"]] for row in test], dtype=object))
    return np.concatenate([phones_train, speakers_train], axis=1), np.concatenate([phones_test, speakers_test], axis=1)


def fit_eval(train: list[dict], test: list[dict], feature: int, factorized: bool) -> dict:
    x_train, x_test = design(train, test, factorized)
    model = Ridge(alpha=1.0).fit(x_train, np.asarray([row["features"][feature] for row in train]))
    truth = np.asarray([row["features"][feature] for row in test])
    prediction = model.predict(x_test)
    return {"mse": float(mean_squared_error(truth, prediction)), "mae": float(mean_absolute_error(truth, prediction)), "truth_mean": float(truth.mean()), "prediction_mean": float(prediction.mean()), "records": len(test)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    records = []
    failures = []
    for row in rows:
        try:
            wave = read_24k(resolve_audio(row["audio"], args.dataset_root))
            for phone in row.get("phones", []):
                symbol = phone.get("ipa")
                if symbol not in PHONES:
                    continue
                feature = stop_features(wave, phone["start_s"], phone["end_s"])
                if feature is not None:
                    place, voicing = PHONES[symbol]
                    records.append({"id": row["id"], "speaker": row["speaker"], "phone": symbol, "place": place, "voicing": voicing, "features": feature.tolist()})
        except Exception as exc:
            failures.append({"id": row.get("id"), "error": f"{type(exc).__name__}: {exc}"})

    speakers = sorted({row["speaker"] for row in records})
    results = {}
    for heldout in ("d", "ɡ"):
        train = [row for row in records if row["phone"] != heldout]
        test = [row for row in records if row["phone"] == heldout]
        pooled = {"atomic_phone": {}, "factorized_place_voicing": {}}
        for index, feature in enumerate(FEATURES):
            pooled["atomic_phone"][feature] = fit_eval(train, test, index, False)
            pooled["factorized_place_voicing"][feature] = fit_eval(train, test, index, True)
        speaker_disjoint = {}
        for train_speaker in speakers:
            train_sd = [row for row in train if row["speaker"] == train_speaker]
            test_sd = [row for row in test if row["speaker"] != train_speaker]
            speaker_disjoint[f"train_{train_speaker}"] = {
                "train_records": len(train_sd), "test_records": len(test_sd),
                "atomic_phone": {feature: fit_eval(train_sd, test_sd, index, False) for index, feature in enumerate(FEATURES)},
                "factorized_place_voicing": {feature: fit_eval(train_sd, test_sd, index, True) for index, feature in enumerate(FEATURES)},
            }
        results[heldout] = {"train_records": len(train), "test_records": len(test), "pooled": pooled, "speaker_disjoint": speaker_disjoint}

    result = {
        "status": "COMPOSITIONAL_STOP_VOICING_PROBE",
        "records": len(records),
        "phone_counts": {phone: sum(row["phone"] == phone for row in records) for phone in PHONES},
        "features": FEATURES,
        "holdouts": "held out d or ɡ while retaining the other place/voicing combinations",
        "results": results,
        "failures": failures,
        "interpretation": "Factorized place/voicing versus atomic phone coding is a natural-speech representation diagnostic. It does not prove a generated UPB capability, speaker-independent decoding, or free-running composition.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "records": len(records), "phone_counts": result["phone_counts"], "failures": len(failures)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

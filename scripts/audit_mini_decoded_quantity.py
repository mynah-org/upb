#!/usr/bin/env python3
"""Audit decoded outputs from the historical miniature acoustic laboratory.

The audit uses the independent waveform measurer and fixed expected timeline
centers. It is a decoded-outcome diagnostic, not a generated-speech promotion
test: the mini lab's short and long controls have different target centers and
the audit cannot infer alignment from the waveform alone.
"""
import argparse
import json
from pathlib import Path

from phonetic_evaluator import measure_waveform, read_audio


FEATURES = (
    "active_duration_s",
    "active_fraction",
    "periodicity",
    "spectral_centroid_hz",
    "rms_center",
)


def measure_file(path, centers, window_s):
    wave, sr = read_audio(path)
    return {
        "duration_s": len(wave) / sr,
        "windows": {
            name: {key: measurement.get(key) for key in FEATURES}
            for name, center in centers.items()
            for measurement in [measure_waveform(wave, sr, center, window_s)]
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window-s", type=float, default=0.18)
    args = ap.parse_args()
    centers = {
        "phone1_b": {"short": 0.18, "long": 0.18},
        "target": {"short": 0.54, "long": 0.72},
        "phone3_b": {"short": 0.90, "long": 1.26},
    }
    results = {}
    for model in ("atomic", "factorized"):
        results[model] = {}
        for quantity in ("short", "long"):
            path = args.root / f"{model}_{quantity}.wav"
            if not path.exists():
                raise FileNotFoundError(path)
            results[model][quantity] = measure_file(
                path,
                {name: values[quantity] for name, values in centers.items()},
                args.window_s,
            )

    target_deltas = {}
    for model in results:
        target_deltas[model] = {
            key: results[model]["long"]["windows"]["target"][key]
            - results[model]["short"]["windows"]["target"][key]
            for key in FEATURES
        }
    result = {
        "status": "DECODED_MINI_LAB_ACOUSTIC_AUDIT",
        "source_artifact": "phase8_mini_phonetic_lab",
        "files": [f"{model}_{quantity}.wav" for model in results for quantity in results[model]],
        "window_s": args.window_s,
        "expected_timeline_centers_s": centers,
        "results": results,
        "target_long_minus_short": target_deltas,
        "limitations": [
            "expected timeline centers are supplied by the mini-lab control, not inferred independently",
            "short and long controls use different target centers and residual trailing context",
            "no natural or codec-matched reference is included",
            "this audit does not establish free-running phonetic realization or compositionality",
        ],
        "interpretation": "The independent audit records decoded acoustic outcomes and neighboring windows; target differences must not be interpreted as quantity learning unless placement, silence, speaker, and natural/codec controls are separately passed.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "target_long_minus_short", "limitations")}, indent=2))


if __name__ == "__main__":
    main()

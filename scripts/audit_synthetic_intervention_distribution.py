#!/usr/bin/env python3
"""Compare controlled waveform interventions with natural acoustic distributions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from phonetic_evaluator import measure_waveform, read_audio


FEATURES = ("active_duration_s", "periodicity", "spectral_centroid_hz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--counterfactual", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    natural = {feature: {"short": [], "long": []} for feature in FEATURES}
    for line in args.metadata.read_text().splitlines():
        row = json.loads(line)
        wave, sr = read_audio(row["audio"])
        for target in row.get("targets", []):
            center = 0.5 * (float(target["start_s"]) + float(target["end_s"]))
            measurement = measure_waveform(wave, sr, center, 0.18)
            label = target["type"]
            for feature in FEATURES:
                natural[feature][label].append(float(measurement[feature]))

    records = json.loads(args.counterfactual.read_text())["records"]
    results = {}
    for feature in FEATURES:
        short = np.asarray(natural[feature]["short"])
        long = np.asarray(natural[feature]["long"])
        results[feature] = {
            "natural": {
                "short_n": len(short),
                "long_n": len(long),
                "short_median": float(np.median(short)),
                "long_median": float(np.median(long)),
            },
            "intervention": {},
        }
        for label in ("short", "long"):
            selected = [r for r in records if r["label"] == label and r.get("balanced_non_target_up")]
            base = np.asarray([r["base"][feature] for r in selected])
            transformed = np.asarray([r["balanced_target_up"][feature] for r in selected])
            results[feature]["intervention"][label] = {
                "n": len(selected),
                "base_median": float(np.median(base)),
                "transformed_median": float(np.median(transformed)),
                "ks_base_vs_natural_long": float(ks_2samp(base, long).statistic),
                "ks_transformed_vs_natural_long": float(ks_2samp(transformed, long).statistic),
                "ks_base_vs_natural_short": float(ks_2samp(base, short).statistic),
                "ks_transformed_vs_natural_short": float(ks_2samp(transformed, short).statistic),
            }
    result = {
        "status": "SYNTHETIC_INTERVENTION_DISTRIBUTION_AUDIT",
        "metadata": args.metadata.name,
        "counterfactual": args.counterfactual.name,
        "features": FEATURES,
        "results": results,
        "limitations": [
            "KS comparisons use annotation-localized natural speech",
            "resampling changes more than the intended articulatory property",
            "distribution proximity does not validate naturalness or training use",
            "no generated-speech localizer is evaluated",
        ],
        "interpretation": "The audit tests whether a synthetic duration-neutral edit remains in the natural acoustic distribution; divergence in non-duration features is evidence against treating the edit as validated controlled supervision.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

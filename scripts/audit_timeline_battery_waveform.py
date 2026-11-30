#!/usr/bin/env python3
"""Independent waveform audit of the preserved Phase 9 timeline battery.

The centers come from the planned phone timeline, not from a generated-speech
localizer. Baseline/active and neighboring-window deltas are therefore useful
diagnostics of side effects, but cannot establish free-running realization.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from phonetic_evaluator import measure_waveform, read_audio


PATTERN = re.compile(r"(?P<arm>baseline|atomic|factorized)_(?P<prompt>[^_]+)_(?P<context>[^_]+)_(?P<case>short|long)_s(?P<seed>\d+)\.wav$")
FEATURES = ("active_duration_s", "active_fraction", "periodicity", "spectral_centroid_hz", "rms_center")


def centers(case):
    duration = 0.28 if case == "short" else 0.56
    target_start = 0.28
    target_end = target_start + duration
    return {
        "phone1_context": 0.14,
        "target": 0.5 * (target_start + target_end),
        "phone3_context": 0.5 * (target_end + 0.70 + duration),
    }


def measure(path, case, window_s):
    wave, sr = read_audio(path)
    duration_s = len(wave) / sr
    output = {"duration_s": duration_s, "windows": {}}
    for name, center in centers(case).items():
        if center >= duration_s:
            output["windows"][name] = {"status": "OUT_OF_RANGE", "center_s": center}
            continue
        measurement = measure_waveform(wave, sr, center, window_s)
        output["windows"][name] = {
            "center_s": center,
            **{feature: measurement.get(feature) for feature in FEATURES},
        }
    return output


def waveform_l1(path_active, path_baseline, center, window_s):
    active, sr = read_audio(path_active)
    baseline, baseline_sr = read_audio(path_baseline)
    if sr != baseline_sr:
        raise ValueError("baseline and active sample rates differ")
    n = min(len(active), len(baseline))
    center_i = int(round(center * sr))
    radius = int(round(window_s * sr))
    lo, hi = max(0, center_i - radius), min(n, center_i + radius)
    if hi <= lo:
        return None
    return float(np.mean(np.abs(active[lo:hi] - baseline[lo:hi])))


def delta(active, baseline, feature):
    a = active.get(feature)
    b = baseline.get(feature)
    return float(a - b) if a is not None and b is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window-s", type=float, default=0.18)
    args = ap.parse_args()
    grouped = {}
    for path in sorted(args.root.glob("*.wav")):
        match = PATTERN.match(path.name)
        if match:
            key = tuple(match.group(k) for k in ("prompt", "context", "case", "seed"))
            grouped.setdefault(key, {})[match.group("arm")] = path

    records, failures = [], []
    for key, paths in sorted(grouped.items()):
        prompt, context, case, seed = key
        if not all(arm in paths for arm in ("baseline", "atomic", "factorized")):
            failures.append({"key": key, "error": "incomplete arm set", "arms": sorted(paths)})
            continue
        try:
            measured = {arm: measure(path, case, args.window_s) for arm, path in paths.items()}
            records.append({
                "prompt": prompt,
                "context": context,
                "case": case,
                "seed": int(seed),
                "measurements": measured,
                "deltas_vs_baseline": {
                    arm: {
                        window: {feature: delta(measured[arm]["windows"].get(window, {}), measured["baseline"]["windows"].get(window, {}), feature) for feature in FEATURES}
                        for window in ("phone1_context", "target", "phone3_context")
                    }
                    for arm in ("atomic", "factorized")
                },
                "waveform_l1_vs_baseline": {
                    arm: {
                        window: waveform_l1(paths[arm], paths["baseline"], center, args.window_s)
                        for window, center in centers(case).items()
                    }
                    for arm in ("atomic", "factorized")
                },
            })
        except Exception as exc:
            failures.append({"key": key, "error": f"{type(exc).__name__}: {exc}"})

    summary = {}
    for arm in ("atomic", "factorized"):
        summary[arm] = {}
        for case in ("short", "long"):
            subset = [r for r in records if r["case"] == case]
            summary[arm][case] = {}
            for window in ("phone1_context", "target", "phone3_context"):
                summary[arm][case][window] = {}
                for feature in FEATURES:
                    values = [r["deltas_vs_baseline"][arm][window][feature] for r in subset if r["deltas_vs_baseline"][arm][window][feature] is not None]
                    summary[arm][case][window][feature] = {
                        "n": len(values),
                        "median": float(np.median(values)) if values else None,
                        "mean": float(np.mean(values)) if values else None,
                        "positive_fraction": float(np.mean(np.asarray(values) > 0)) if values else None,
                    }
                l1_values = [r["waveform_l1_vs_baseline"][arm][window] for r in subset if r["waveform_l1_vs_baseline"][arm][window] is not None]
                summary[arm][case][window]["waveform_l1"] = {
                    "n": len(l1_values),
                    "median": float(np.median(l1_values)) if l1_values else None,
                    "mean": float(np.mean(l1_values)) if l1_values else None,
                    "p90": float(np.percentile(l1_values, 90)) if l1_values else None,
                }
    result = {
        "status": "ORACLE_TIMELINE_DECODED_WAVEFORM_AUDIT",
        "source_artifact": "phase9_timeline_reg_battery",
        "files": len(list(args.root.glob("*.wav"))),
        "matched_conditions": len(records),
        "failures": failures,
        "window_s": args.window_s,
        "planned_centers": {case: centers(case) for case in ("short", "long")},
        "summary_deltas_vs_baseline": summary,
        "records": records,
        "limitations": [
            "planned centers are oracle timeline locations, not generated-speech localization",
            "baseline and active outputs can have different timing and EOS behavior",
            "waveform features are calibrated on natural/codec speech but not a generated localizer",
            "this audit cannot establish phonetic realization or promotion",
        ],
        "interpretation": "Independent target and neighboring-window deltas quantify whether timeline arms alter local or surrounding acoustics; any positive target delta remains diagnostic until an independent generated-speech localizer and preservation control pass.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "files", "matched_conditions", "failures", "summary_deltas_vs_baseline", "limitations")}, indent=2))


if __name__ == "__main__":
    main()

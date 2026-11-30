#!/usr/bin/env python3
"""Audit locality of matched generated /t/-/d/ counterfactuals.

The waveform comparison does not use oracle phone timestamps.  It uses only
matched voice/context/seed pairs and constrained DTW over acoustic features.
CTC target centers are reported afterward as a diagnostic reference, never as
the locality measurement itself.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


SR = 24_000
HOP = 240  # 10 ms
FRAME = 480  # 20 ms
LOCAL_FRAMES = 12  # 120 ms
DTW_BAND = 20  # 200 ms Sakoe-Chiba band


def acoustic_features(path: Path) -> np.ndarray:
    wave, sample_rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sample_rate != SR:
        wave = resample_poly(np.asarray(wave), SR, sample_rate)
    wave = np.asarray(wave, dtype="float32")
    if len(wave) < FRAME:
        wave = np.pad(wave, (0, FRAME - len(wave)))
    starts = np.arange(0, len(wave) - FRAME + 1, HOP)
    frames = np.stack([wave[start : start + FRAME] for start in starts], axis=0)
    window = np.hanning(FRAME).astype("float32")
    windowed = frames * window
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    spectrum = np.abs(np.fft.rfft(windowed, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(FRAME, 1 / SR)
    centroid = (spectrum * frequencies[None, :]).sum(axis=1) / (spectrum.sum(axis=1) + 1e-12)
    zcr = np.mean(frames[:, 1:] * frames[:, :-1] < 0, axis=1)
    values = np.stack([np.log(rms + 1e-7), np.log1p(centroid), zcr], axis=1)
    values = (values - values.mean(axis=0, keepdims=True)) / (values.std(axis=0, keepdims=True) + 1e-6)
    return values.astype("float32")


def dtw_curve(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    local = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
    band = max(DTW_BAND, abs(len(left) - len(right)) + DTW_BAND)
    cost = np.full((len(left), len(right)), np.inf, dtype="float64")
    previous = np.full((len(left), len(right), 2), -1, dtype="int32")
    cost[0, 0] = local[0, 0]
    for i in range(len(left)):
        lo = max(0, i - band)
        hi = min(len(right), i + band + 1)
        for j in range(lo, hi):
            if i == 0 and j == 0:
                continue
            options = []
            if i:
                options.append((cost[i - 1, j], i - 1, j))
            if j:
                options.append((cost[i, j - 1], i, j - 1))
            if i and j:
                options.append((cost[i - 1, j - 1], i - 1, j - 1))
            value, pi, pj = min(options, key=lambda item: item[0])
            cost[i, j] = local[i, j] + value
            previous[i, j] = (pi, pj)
    if not np.isfinite(cost[-1, -1]):
        raise RuntimeError("dtw_terminal_unreachable")
    path = []
    i, j = len(left) - 1, len(right) - 1
    while True:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        i, j = previous[i, j]
    path = np.asarray(path[::-1], dtype="int32")
    distances = local[path[:, 0], path[:, 1]]
    curve = np.zeros(left.shape[0], dtype="float64")
    counts = np.zeros(left.shape[0], dtype="float64")
    for index, value in zip(path[:, 0], distances):
        curve[index] += float(value)
        counts[index] += 1
    return curve / np.maximum(counts, 1)


def locality(curve: np.ndarray) -> dict:
    total = float(curve.sum() + 1e-12)
    window = min(LOCAL_FRAMES, len(curve))
    sums = np.convolve(curve, np.ones(window), mode="valid")
    start = int(np.argmax(sums)) if len(sums) else 0
    return {
        "frames": int(len(curve)),
        "total_distance": total,
        "max_120ms_distance_fraction": float(sums[start] / total) if len(sums) else None,
        "max_window_start_s": start * HOP / SR,
        "max_window_end_s": (start + window) * HOP / SR,
        "peak_time_s": float(np.argmax(curve) * HOP / SR) if len(curve) else None,
        "prefix_quarter_fraction": float(curve[: max(1, len(curve) // 4)].sum() / total),
        "middle_half_fraction": float(curve[len(curve) // 4 : 3 * len(curve) // 4].sum() / total),
        "suffix_quarter_fraction": float(curve[3 * len(curve) // 4 :].sum() / total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, required=True)
    parser.add_argument("--voicing-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--left-target", default="t")
    parser.add_argument("--right-target", default="d")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    ctc_rows = json.loads(args.voicing_audit.read_text())["generated_records"]
    ctc = {(row["voice"], row["context"], row["seed"], row["target"]): row for row in ctc_rows}
    grouped = defaultdict(dict)
    for item in manifest["records"]:
        grouped[(item["voice"], item["context"], item["seed"])][item["target"]] = item

    records = []
    failures = []
    def duration(item: dict) -> float:
        if "duration_s" in item:
            return float(item["duration_s"])
        return float(item["audio"]["duration_s"])

    for key, pair in sorted(grouped.items()):
        if set(pair) != {args.left_target, args.right_target}:
            failures.append({"pair": key, "error": "missing_matched_targets"})
            continue
        try:
            left = acoustic_features(args.wav_root / pair[args.left_target]["file"])
            right = acoustic_features(args.wav_root / pair[args.right_target]["file"])
            curve = dtw_curve(left, right)
            measure = locality(curve)
            reference = ctc.get((*key, args.right_target), {}).get("alignment", {}).get("spans", [])
            target_center = None
            if len(reference) >= 2:
                target_center = 0.5 * (reference[1]["start_s"] + reference[1]["end_s"])
            measure["ctc_d_target_center_s"] = target_center
            measure["peak_to_ctc_d_target_s"] = abs(measure["peak_time_s"] - target_center) if target_center is not None else None
            records.append({"voice": key[0], "context": key[1], "seed": key[2], "measure": measure, "left_duration_s": duration(pair[args.left_target]), "right_duration_s": duration(pair[args.right_target])})
        except Exception as exc:
            failures.append({"pair": key, "error": f"{type(exc).__name__}: {exc}"})

    def median(field: str):
        values = [row["measure"][field] for row in records if row["measure"].get(field) is not None]
        return float(np.median(values)) if values else None

    result = {
        "status": "COUNTERFACTUAL_LOCALITY_DIAGNOSTIC",
        "experiment": "stop_voicing_pair_locality",
        "method": "constrained DTW over normalized log-RMS, spectral centroid and zero-crossing features; no oracle phone timestamps in the distance curve",
        "records": records,
        "failures": failures,
        "summary": {
            "pairs": len(records),
            "failure_count": len(failures),
            "median_max_120ms_distance_fraction": median("max_120ms_distance_fraction"),
            "median_prefix_quarter_fraction": median("prefix_quarter_fraction"),
            "median_middle_half_fraction": median("middle_half_fraction"),
            "median_suffix_quarter_fraction": median("suffix_quarter_fraction"),
            "median_peak_to_ctc_d_target_s": median("peak_to_ctc_d_target_s"),
            "peak_within_120ms_of_ctc_target_fraction": float(np.mean([row["measure"]["peak_to_ctc_d_target_s"] <= 0.12 for row in records if row["measure"].get("peak_to_ctc_d_target_s") is not None])) if records else None,
            "duration_right_minus_left_median_s": float(np.median([row["right_duration_s"] - row["left_duration_s"] for row in records])) if records else None,
            "left_target": args.left_target,
            "right_target": args.right_target,
        },
        "interpretation": "A concentrated matched-pair difference is necessary but not sufficient for phonetic realization. CTC centers are post-hoc references; they do not turn the DTW distance into independent phone ground truth.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "summary": result["summary"], "failures": len(failures)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

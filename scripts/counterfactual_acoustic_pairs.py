#!/usr/bin/env python3
"""Construct and measure controlled waveform counterfactuals.

The source target is selected from DoReCo annotations, but the evaluator
features are extracted from waveform samples. Local, global and non-target
stretch controls test whether a measurement is sensitive to the intended local
property rather than merely to utterance duration or recording identity.
These outputs are diagnostic counterfactuals, not natural-speech training data.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import resample

from phonetic_evaluator import measure_waveform, read_audio, targets_from_row


def stretch_segment(x, start_s, end_s, factor):
    sr = int(os.environ.get("UPB_SAMPLE_RATE", "16000"))
    a, b = max(0, int(round(start_s * sr))), min(len(x), int(round(end_s * sr)))
    if b <= a + 4:
        raise ValueError("segment too short")
    segment = x[a:b]
    new_len = max(8, int(round(len(segment) * factor)))
    stretched = resample(segment, new_len).astype(x.dtype)
    out = np.concatenate([x[:a], stretched, x[b:]])
    delta_s = (new_len - len(segment)) / sr
    return out, {"start_s": start_s, "end_s": end_s + delta_s}


def global_stretch(x, factor, span):
    out = resample(x, max(8, int(round(len(x) * factor))).astype if False else max(8, int(round(len(x) * factor))))
    return out.astype(x.dtype), {"start_s": span["start_s"] * factor, "end_s": span["end_s"] * factor}


def measure_pair(wave, span):
    center = 0.5 * (span["start_s"] + span["end_s"])
    return measure_waveform(wave, 16000, center)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows-per-speaker", type=int, default=20)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    chosen = []
    for speaker in sorted({r["speaker"] for r in rows}):
        speaker_rows = [r for r in rows if r["speaker"] == speaker and targets_from_row(r)]
        chosen.extend(speaker_rows[: args.rows_per_speaker])
    records, failures = [], []
    for row in chosen:
        try:
            x, sr = read_audio(row["audio"], target_sr=16000)
            targets = targets_from_row(row)
            for target in targets[:2]:
                span = {"start_s": float(target["start_s"]), "end_s": float(target["end_s"])}
                base = measure_pair(x, span)
                local_up, local_span_up = stretch_segment(x, span["start_s"], span["end_s"], 1.5)
                local_down, local_span_down = stretch_segment(x, span["start_s"], span["end_s"], 0.67)
                global_up, global_span_up = global_stretch(x, 1.5, span)
                # Stretch the first non-target phone; account for its shift of
                # the target center when it occurs before the target.
                phones = [p for p in row.get("phones", []) if p.get("xsampa") not in {"a", "a:"}]
                if phones:
                    other = phones[0]
                    non_wave, _ = stretch_segment(x, float(other["start_s"]), float(other["end_s"]), 1.5)
                    delta = float(other["end_s"] - other["start_s"]) * 0.5 if other["end_s"] <= span["start_s"] else 0.0
                    non_span = {"start_s": span["start_s"] + delta, "end_s": span["end_s"] + delta}
                    non_measure = measure_pair(non_wave, non_span)
                else:
                    non_measure = None
                records.append({"id": row["id"], "speaker": row["speaker"], "label": target["type"], "base": base, "local_up": measure_pair(local_up, local_span_up), "local_down": measure_pair(local_down, local_span_down), "global_up": measure_pair(global_up, global_span_up), "non_target_up": non_measure})
        except Exception as exc:
            failures.append({"id": row.get("id"), "speaker": row.get("speaker"), "error": f"{type(exc).__name__}: {exc}"})

    def delta(kind, feature):
        vals = [r[kind][feature] - r["base"][feature] for r in records if r.get(kind) and r[kind].get(feature) is not None and r["base"].get(feature) is not None]
        return {"n": len(vals), "mean": float(np.mean(vals)) if vals else None, "median": float(np.median(vals)) if vals else None, "p10": float(np.percentile(vals, 10)) if vals else None, "p90": float(np.percentile(vals, 90)) if vals else None}

    result = {"status": "COUNTERFACTUAL_CALIBRATION", "rows": len(chosen), "target_pairs": len(records), "failures": failures, "interventions": {kind: {feature: delta(kind, feature) for feature in ("active_duration_s", "active_fraction", "periodicity", "spectral_centroid_hz")} for kind in ("local_up", "local_down", "global_up", "non_target_up")}, "records": records, "interpretation": "Known waveform interventions test measurement sensitivity and locality. They do not certify that a transformed waveform is natural speech or valid training supervision."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "rows", "target_pairs", "failures", "interventions")}, indent=2))


if __name__ == "__main__": main()

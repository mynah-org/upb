#!/usr/bin/env python3
"""Measure duration-neutral local and non-target waveform counterfactuals.

The intervention stretches one annotated phone and compresses a disjoint
context segment by the same number of samples. Total utterance duration is
therefore held fixed. This is a diagnostic calibration experiment, not
validated natural speech or training supervision.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from counterfactual_acoustic_pairs import measure_pair
from phonetic_evaluator import read_audio, targets_from_row


def resample_segment(x, start, end, new_len):
    from scipy.signal import resample

    segment = x[start:end]
    if len(segment) < 5 or new_len < 8:
        raise ValueError("segment too short for duration-neutral edit")
    return resample(segment, new_len).astype(x.dtype)


def apply_edits(x, edits):
    """Apply non-overlapping (start, end, new_length) edits in sample space."""
    edits = sorted(edits)
    out = []
    cursor = 0
    for start, end, new_len in edits:
        if start < cursor or end <= start or end > len(x):
            raise ValueError("overlapping or invalid edit")
        out.append(x[cursor:start])
        out.append(resample_segment(x, start, end, new_len))
        cursor = end
    out.append(x[cursor:])
    return np.concatenate(out)


def fixed_total_edit(x, target, compensation, factor, sr):
    ta, tb = [int(round(v * sr)) for v in target]
    ca, cb = [int(round(v * sr)) for v in compensation]
    target_len = tb - ta
    comp_len = cb - ca
    delta = int(round(target_len * (factor - 1.0)))
    new_comp = comp_len - delta
    if new_comp < 8:
        raise ValueError("compensation segment too short")
    out = apply_edits(x, [(ta, tb, target_len + delta), (ca, cb, new_comp)])
    shift = (new_comp - comp_len) / sr if ca < ta else 0.0
    new_start = ta / sr + shift
    new_end = new_start + (target_len + delta) / sr
    return out, {"start_s": new_start, "end_s": new_end}


def choose_tail_compensation(start, end, n, min_len):
    if n - end >= min_len:
        return end, n
    if start >= min_len:
        return 0, start
    return None


def delta(records, kind, feature):
    values = [r[kind][feature] - r["base"][feature] for r in records if r.get(kind)]
    return {
        "n": len(values),
        "mean": float(np.mean(values)) if values else None,
        "median": float(np.median(values)) if values else None,
        "p10": float(np.percentile(values, 10)) if values else None,
        "p90": float(np.percentile(values, 90)) if values else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows-per-speaker", type=int, default=30)
    ap.add_argument("--factor", type=float, default=1.5)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.metadata.read_text().splitlines()]
    chosen = []
    for speaker in sorted({r["speaker"] for r in rows}):
        speaker_rows = [r for r in rows if r["speaker"] == speaker and targets_from_row(r)]
        chosen.extend(speaker_rows[: args.rows_per_speaker])

    records, failures = [], []
    features = ("active_duration_s", "active_fraction", "periodicity", "spectral_centroid_hz")
    for row in chosen:
        try:
            x, sr = read_audio(row["audio"], target_sr=16000)
            phones = row.get("phones", [])
            non_targets = [
                p for p in phones
                if p.get("xsampa") not in {"a", "a:"}
            ]
            for target in targets_from_row(row)[:2]:
                span = (float(target["start_s"]), float(target["end_s"]))
                base = measure_pair(x, {"start_s": span[0], "end_s": span[1]})
                ta, tb = [int(round(v * sr)) for v in span]
                compensation = choose_tail_compensation(ta, tb, len(x), max(8, tb - ta))
                if compensation is None:
                    raise ValueError("no duration-neutral target compensation segment")
                target_wave, target_span = fixed_total_edit(x, span, tuple(v / sr for v in compensation), args.factor, sr)
                target_measure = measure_pair(target_wave, target_span)

                after = [
                    p for p in non_targets
                    if float(p["start_s"]) * sr >= tb
                ]
                non_measure = None
                non_span = None
                if after:
                    other = after[0]
                    oa, ob = [int(round(float(other[k]) * sr)) for k in ("start_s", "end_s")]
                    non_compensation = choose_tail_compensation(oa, ob, len(x), max(8, ob - oa))
                    if non_compensation is not None:
                        non_wave, _ = fixed_total_edit(
                            x,
                            (float(other["start_s"]), float(other["end_s"])),
                            tuple(v / sr for v in non_compensation),
                            args.factor,
                            sr,
                        )
                        non_span = {"start_s": span[0], "end_s": span[1]}
                        non_measure = measure_pair(non_wave, non_span)
                records.append({
                    "id": row["id"],
                    "speaker": row["speaker"],
                    "label": target["type"],
                    "base": base,
                    "balanced_target_up": target_measure,
                    "balanced_non_target_up": non_measure,
                    "target_span_after_edit": target_span,
                    "non_target_span": non_span,
                    "total_duration_base_s": len(x) / sr,
                    "total_duration_target_s": len(target_wave) / sr,
                })
        except Exception as exc:
            failures.append({"id": row.get("id"), "speaker": row.get("speaker"), "error": f"{type(exc).__name__}: {exc}"})

    result = {
        "status": "DURATION_NEUTRAL_COUNTERFACTUAL_CALIBRATION",
        "rows": len(chosen),
        "target_pairs": len(records),
        "failures": failures,
        "factor": args.factor,
        "total_duration_max_abs_error_s": max(
            [abs(r["total_duration_target_s"] - r["total_duration_base_s"]) for r in records] or [None]
        ),
        "interventions": {
            kind: {feature: delta(records, kind, feature) for feature in features}
            for kind in ("balanced_target_up", "balanced_non_target_up")
        },
        "interpretation": "Duration-neutral waveform interventions test target locality while holding utterance length fixed; they do not certify naturalness, generated-speech localization, or training validity.",
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "rows", "target_pairs", "failures", "total_duration_max_abs_error_s", "interventions")}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Duration-neutral counterfactuals using pitch-preserving Rubber Band edits."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from balanced_counterfactual_acoustic_pairs import choose_tail_compensation
from counterfactual_acoustic_pairs import measure_pair
from phonetic_evaluator import read_audio, targets_from_row


def rubberband_segment(x, start, end, new_len, sr, directory, index):
    if end <= start or new_len < 8:
        raise ValueError("segment too short for Rubber Band edit")
    source = directory / f"source_{index}.wav"
    target = directory / f"target_{index}.wav"
    sf.write(source, x[start:end], sr, subtype="PCM_16")
    ratio = new_len / (end - start)
    subprocess.run(
        ["rubberband", "--quiet", "-t", f"{ratio:.12g}", str(source), str(target)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    y, out_sr = sf.read(target, dtype="float32")
    if out_sr != sr:
        raise ValueError(f"Rubber Band changed sample rate {out_sr} != {sr}")
    if len(y) != new_len:
        raise ValueError(f"Rubber Band length {len(y)} != {new_len}")
    return np.asarray(y, dtype=x.dtype)


def fixed_total_edit(x, target, compensation, factor, sr, directory, index):
    ta, tb = [int(round(v * sr)) for v in target]
    ca, cb = [int(round(v * sr)) for v in compensation]
    target_len = tb - ta
    comp_len = cb - ca
    delta = int(round(target_len * (factor - 1.0)))
    new_comp = comp_len - delta
    if new_comp < 8:
        raise ValueError("compensation segment too short")
    edits = sorted([(ta, tb, target_len + delta, "target"), (ca, cb, new_comp, "compensation")])
    output = []
    cursor = 0
    lengths = {}
    for start, end, new_len, label in edits:
        if start < cursor:
            raise ValueError("overlapping edit")
        output.append(x[cursor:start])
        output.append(rubberband_segment(x, start, end, new_len, sr, directory, f"{index}_{label}"))
        cursor = end
        lengths[label] = new_len
    output.append(x[cursor:])
    out = np.concatenate(output)
    shift = (new_comp - comp_len) / sr if ca < ta else 0.0
    new_start = ta / sr + shift
    return out, {"start_s": new_start, "end_s": new_start + lengths["target"] / sr}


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
        chosen.extend([r for r in rows if r["speaker"] == speaker and targets_from_row(r)][: args.rows_per_speaker])
    records, failures = [], []
    features = ("active_duration_s", "active_fraction", "periodicity", "spectral_centroid_hz")
    with tempfile.TemporaryDirectory(prefix="upb-rubberband-") as tmp:
        directory = Path(tmp)
        for row in chosen:
            try:
                x, sr = read_audio(row["audio"], target_sr=16000)
                non_targets = [p for p in row.get("phones", []) if p.get("xsampa") not in {"a", "a:"}]
                for target in targets_from_row(row)[:2]:
                    span = (float(target["start_s"]), float(target["end_s"]))
                    base = measure_pair(x, {"start_s": span[0], "end_s": span[1]})
                    ta, tb = [int(round(v * sr)) for v in span]
                    comp = choose_tail_compensation(ta, tb, len(x), max(8, tb - ta))
                    if comp is None:
                        raise ValueError("no target compensation segment")
                    target_wave, target_span = fixed_total_edit(x, span, tuple(v / sr for v in comp), args.factor, sr, directory, f"{row['id']}_target")
                    non_measure = None
                    non_span = None
                    after = [p for p in non_targets if float(p["start_s"]) * sr >= tb]
                    if after:
                        other = after[0]
                        oa, ob = [int(round(float(other[k]) * sr)) for k in ("start_s", "end_s")]
                        non_comp = choose_tail_compensation(oa, ob, len(x), max(8, ob - oa))
                        if non_comp is not None:
                            non_wave, _ = fixed_total_edit(x, (float(other["start_s"]), float(other["end_s"])), tuple(v / sr for v in non_comp), args.factor, sr, directory, f"{row['id']}_non_target")
                            non_span = {"start_s": span[0], "end_s": span[1]}
                            non_measure = measure_pair(non_wave, non_span)
                    records.append({
                        "id": row["id"],
                        "speaker": row["speaker"],
                        "label": target["type"],
                        "base": base,
                        "balanced_target_up": measure_pair(target_wave, target_span),
                        "balanced_non_target_up": non_measure,
                        "target_span_after_edit": target_span,
                        "non_target_span": non_span,
                        "total_duration_base_s": len(x) / sr,
                        "total_duration_target_s": len(target_wave) / sr,
                    })
            except Exception as exc:
                failures.append({"id": row.get("id"), "speaker": row.get("speaker"), "error": f"{type(exc).__name__}: {exc}"})
    result = {
        "status": "PITCH_PRESERVING_DURATION_NEUTRAL_COUNTERFACTUAL_CALIBRATION",
        "engine": "Rubber Band R2 CLI",
        "rows": len(chosen),
        "target_pairs": len(records),
        "failures": failures,
        "factor": args.factor,
        "total_duration_max_abs_error_s": max([abs(r["total_duration_target_s"] - r["total_duration_base_s"]) for r in records] or [None]),
        "interventions": {kind: {feature: delta(records, kind, feature) for feature in features} for kind in ("balanced_target_up", "balanced_non_target_up")},
        "interpretation": "Rubber Band pitch-preserving duration-neutral edits test whether a more natural controlled intervention preserves non-duration acoustics; this remains a diagnostic and not training supervision without naturalness validation.",
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "rows", "target_pairs", "failures", "total_duration_max_abs_error_s", "interventions")}, indent=2))


if __name__ == "__main__":
    main()

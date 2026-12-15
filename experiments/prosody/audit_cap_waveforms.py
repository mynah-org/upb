#!/usr/bin/env python3
"""CPU-only, fail-closed forensics for saved frame-cap waveforms.

This is a waveform diagnostic, not a speech recognizer or a calibrated VAD.  It
compares every capped generation with its saved seed-11 twin when available and
reports deterministic RMS, spectral-flux, zero-crossing and short-lag
periodicity summaries.  The flags are deliberately descriptive heuristics; no
flag is a completeness, naturalness or EOS verdict.

Usage:
    audit_cap_waveforms.py MULTI_RESULTS BASELINE_RESULTS MULTI_AUDIO_ROOT BASELINE_AUDIO_ROOT OUT.json

The two audio roots contain the relative ``wav_file`` values in their respective
result JSON files.  The script never writes beside input files and refuses to
overwrite its output.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def load_results(path: Path, *, require_cap_field: bool = True) -> dict[tuple[str, int], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: JSON root is not an object")
    rows = payload.get("records")
    if not isinstance(rows, list):
        raise ValueError(f"{path}: missing records list")
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: non-object record")
        filename, wav_file = row.get("filename"), row.get("wav_file")
        seed, cap = row.get("seed"), row.get("hit_max_frames")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"{path}: filename must be a non-empty string")
        if not isinstance(wav_file, str) or not wav_file:
            raise ValueError(f"{path}: wav_file must be a non-empty string for {filename}")
        if Path(wav_file).is_absolute() or any(part == ".." for part in Path(wav_file).parts):
            raise ValueError(f"{path}: wav_file must be relative and root-contained: {wav_file}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"{path}: seed must be an integer for {filename}")
        if require_cap_field and not isinstance(cap, bool):
            raise ValueError(f"{path}: hit_max_frames must be a boolean for {filename}")
        key = (filename, seed)
        if key in out:
            raise ValueError(f"{path}: duplicate record {key}")
        out[key] = row
    return out


def read_mono(path: Path):
    import soundfile as sf
    import numpy as np

    wave, sr = sf.read(path, dtype="float64", always_2d=True)
    if wave.size == 0 or sr < 1000:
        raise ValueError(f"empty/invalid audio: {path}")
    if not np.all(np.isfinite(wave)):
        raise ValueError(f"non-finite audio: {path}")
    return wave.mean(axis=1), int(sr)


def frame_features(wave, sr: int) -> dict[str, float | int | None]:
    import numpy as np

    frame = max(4, int(round(sr * 0.040)))
    hop = max(1, int(round(sr * 0.010)))
    if len(wave) < frame:
        return {"frames": 0, "active_frame_fraction": None,
                "rms_q10_db": None, "rms_q50_db": None, "rms_q90_db": None,
                "tail_window_s": round(float(len(wave) / sr), 4),
                "tail_q50_db": None, "tail_q90_db": None,
                "tail_1s_below_q90_minus_35db_fraction": None,
                "spectral_flux_mean": None, "spectral_flux_q95": None,
                "zcr_mean": None, "periodicity_q50": None}
    starts = range(0, len(wave) - frame + 1, hop)
    chunks = np.stack([wave[i:i + frame] for i in starts])
    chunks = chunks - chunks.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(chunks * chunks, axis=1) + 1e-14)
    db = 20.0 * np.log10(rms + 1e-12)
    active = db > -60.0
    window = np.hanning(frame)
    spec = np.abs(np.fft.rfft(chunks * window[None, :], axis=1))
    scale = np.maximum(spec.sum(axis=1, keepdims=True), 1e-12)
    spec /= scale
    adjacent_active = active[1:] & active[:-1]
    flux = np.sqrt(np.mean(np.maximum(spec[1:] - spec[:-1], 0.0) ** 2, axis=1))[adjacent_active] if len(spec) > 1 else np.array([])
    zcr = np.array([np.count_nonzero(chunk[:-1] * chunk[1:] < 0) / max(1, len(chunk) - 1)
                    for chunk in chunks[active]])
    # A descriptive short-lag periodicity proxy, not a pitch detector.  It uses
    # only active frames and normalizes by the overlapping segment energies.
    periodicity = []
    min_lag, max_lag = max(1, int(sr * 0.002)), max(2, int(sr * 0.020))
    for chunk in chunks[active]:
        vals = []
        for lag in range(min_lag, min(max_lag, len(chunk) - 1) + 1):
            left, right = chunk[:-lag], chunk[lag:]
            denom = float(np.sqrt(np.dot(left, left) * np.dot(right, right)) + 1e-14)
            vals.append(float(np.dot(left, right) / denom))
        periodicity.append(max(vals) if vals else 0.0)
    # Relative level is intentionally only a waveform description.  Absolute
    # dBFS summaries prevent a digital-silence file from looking active.
    ref = float(np.percentile(db, 90))
    tail_n = max(1, int(round(sr * 1.0 / hop)))
    tail = db[-tail_n:]
    relative_tail = None if ref <= -60.0 else float(np.mean(tail < ref - 35.0))
    return {
        "frames": int(len(chunks)),
        "active_frame_fraction": round(float(np.mean(active)), 4),
        "rms_q10_db": round(float(np.percentile(db, 10)), 3),
        "rms_q50_db": round(float(np.percentile(db, 50)), 3),
        "rms_q90_db": round(float(np.percentile(db, 90)), 3),
        "tail_window_s": round(float(min(1.0, len(wave) / sr)), 4),
        "tail_q50_db": round(float(np.percentile(tail, 50)), 3),
        "tail_q90_db": round(float(np.percentile(tail, 90)), 3),
        "tail_1s_below_q90_minus_35db_fraction": round(relative_tail, 4) if relative_tail is not None else None,
        "spectral_flux_mean": round(float(np.mean(flux)), 6) if len(flux) else None,
        "spectral_flux_q95": round(float(np.percentile(flux, 95)), 6) if len(flux) else None,
        "zcr_mean": round(float(np.mean(zcr)), 6) if len(zcr) else None,
        "periodicity_q50": round(float(np.percentile(periodicity, 50)), 6) if periodicity else None,
    }


def delta(a: dict[str, Any], b: dict[str, Any] | None, *, sample_rate_mismatch: bool) -> dict[str, float | bool | None] | None:
    if b is None:
        return None
    out = {}
    keys = ["rms_q50_db", "tail_1s_below_q90_minus_35db_fraction", "periodicity_q50"]
    if not sample_rate_mismatch:
        keys += ["spectral_flux_mean", "spectral_flux_q95", "zcr_mean"]
    for key in keys:
        if a.get(key) is not None and b.get(key) is not None:
            out[key] = round(float(a[key]) - float(b[key]), 6)
    out["sample_rate_mismatch"] = sample_rate_mismatch
    return out


def safe_audio(root: Path, value: str) -> Path | None:
    root = root.resolve()
    if Path(value).is_absolute():
        return None
    candidate = (root / value).resolve(strict=False)
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        raise SystemExit(__doc__)
    multi_path, baseline_path, multi_audio_root, baseline_audio_root, output = map(Path, argv)
    multi_audio_root = multi_audio_root.resolve()
    baseline_audio_root = baseline_audio_root.resolve()
    if not multi_audio_root.is_dir() or not baseline_audio_root.is_dir():
        raise SystemExit("audio roots must be existing directories")
    out_path = Path(output)
    if os.path.lexists(out_path) or not out_path.parent.is_dir():
        raise SystemExit(f"refusing to overwrite {out_path}")
    out_resolved = out_path.resolve(strict=False)
    multi_results_resolved, baseline_results_resolved = multi_path.resolve(), baseline_path.resolve()
    if multi_results_resolved == baseline_results_resolved:
        raise SystemExit("multi and baseline result files must be distinct")
    if out_resolved.parent in {multi_results_resolved.parent, baseline_results_resolved.parent}:
        raise SystemExit("output must not be beside an input result file")
    for root in (multi_audio_root, baseline_audio_root):
        try:
            out_resolved.relative_to(root)
        except ValueError:
            pass
        else:
            raise SystemExit("output must not be inside an input audio root")
    multi, baseline = load_results(multi_path), load_results(baseline_path)
    caps = sorted((key, row) for key, row in multi.items() if bool(row.get("hit_max_frames")))
    report: list[dict[str, Any]] = []
    missing_multi_audio, missing_twin_audio, missing_twin_records = [], [], []
    twin_records_matched = 0
    for (filename, seed), row in caps:
        path = safe_audio(multi_audio_root, str(row["wav_file"]))
        if path is None:
            missing_multi_audio.append(str(row["wav_file"]))
            continue
        wave, sr = read_mono(path)
        features = frame_features(wave, sr)
        twin = baseline.get((filename, 11))
        twin_features = None
        twin_path = None
        if twin is not None:
            twin_records_matched += 1
            twin_path = safe_audio(baseline_audio_root, str(twin["wav_file"]))
            if twin_path is not None:
                twin_wave, twin_sr = read_mono(twin_path)
                twin_features = frame_features(twin_wave, twin_sr)
            else:
                missing_twin_audio.append(str(twin["wav_file"]))
        else:
            missing_twin_records.append({"filename": filename, "seed": 11})
        sample_rate_mismatch = bool(twin_features is not None and sr != twin_sr)
        report.append({
            "filename": filename, "language": row.get("language"), "seed": seed,
            "segments": row.get("segments"), "duration_s": row.get("duration_s"),
            "wav_file": row.get("wav_file"), "wav_duration_s": round(len(wave) / sr, 6), "sample_rate": sr,
            "features": features, "seed11_twin_available": twin_features is not None,
            "seed11_twin_wav_file": str(twin.get("wav_file")) if twin else None,
            "seed11_twin_features": twin_features, "seed11_twin_sample_rate": twin_sr if twin_features is not None else None,
            "seed11_twin_wav_duration_s": round(len(twin_wave) / twin_sr, 6) if twin_features is not None else None,
            "seed11_twin_hit_max_frames": bool(twin.get("hit_max_frames")) if twin else None,
            "sample_rate_mismatch": sample_rate_mismatch,
            "delta_vs_seed11": delta(features, twin_features, sample_rate_mismatch=sample_rate_mismatch),
        })
    if missing_multi_audio or missing_twin_audio:
        status = "INCOMPLETE_MISSING_AUDIO"
    elif missing_twin_records:
        status = "INCOMPLETE_MISSING_TWIN_RECORD"
    else:
        status = "COMPLETE_PROVISIONAL_WAVEFORM_FORENSICS"
    result = {
        "status": status,
        "method": "40-ms frames / 10-ms hop; RMS, active-frame normalized spectral flux, zero crossing, short-lag autocorrelation proxy",
        "limitations": [
            "not calibrated VAD, ASR, forced alignment or human listening",
            "heuristic features cannot classify loop, babble, silence or completion",
            "missing audio is reported and never treated as a negative result",
        ],
        "multi_results": str(multi_path), "baseline_results": str(baseline_path),
        "multi_audio_root": str(multi_audio_root), "baseline_audio_root": str(baseline_audio_root),
        "capped_attempted": len(caps), "audited": len(report),
        "seed11_twin_records_matched": twin_records_matched,
        "missing_twin_records": missing_twin_records,
        "missing_multi_audio": missing_multi_audio, "missing_twin_audio": missing_twin_audio, "records": report,
    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(encoded)
    print(json.dumps({"status": result["status"], "capped_attempted": len(caps),
                      "audited": len(report), "missing_multi_audio": len(missing_multi_audio),
                      "missing_twin_audio": len(missing_twin_audio), "missing_twin_records": len(missing_twin_records),
                      "output": str(out_path)}))
    return 0 if status.startswith("COMPLETE") else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

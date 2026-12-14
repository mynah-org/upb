#!/usr/bin/env python3
"""Fail-closed CPU readout of the existing C1 dose audio.

This is a readout, not an evaluator. The expected roster comes from the M000
token export (all token rows, before status filtering). Audio for every
strength is resolved from that strength's file records, never from its CTC
token rows, so a failed high-strength alignment cannot remove the waveform
from the denominator. All strengths use the M000 centre for the primary
window; the target arm's own centre is retained only as drift metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf


STRENGTHS = ((0.0, "M000"), (0.5, "M050"), (0.75, "M075"),
             (1.0, ""), (1.25, "M125"), (1.5, "M150"))
METRICS = ("consonant_centroid_hz", "following_vowel_centroid_hz",
           "sibilance_share", "voicing_share")
BOUNDS = {
    "consonant_centroid_hz": (1000.0, 8000.0),
    "following_vowel_centroid_hz": (500.0, 3000.0),
    "sibilance_share": (0.0, 1.0),
    "voicing_share": (0.0, 1.0),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rows(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def records(path: Path, model: str, kind: str):
    if not path.is_file():
        raise FileNotFoundError(path)
    out = {}
    for row in rows(path):
        if row.get("rec") != kind or row.get("model") != model:
            continue
        key = (row["filename"], int(row["j"])) if kind == "token" else row["filename"]
        if key in out:
            raise ValueError(f"duplicate {kind} key {key} in {path}")
        out[key] = row
    return out


def metric_audio(path: Path, centre_s: float):
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as exc:
        return None, f"read:{type(exc).__name__}"
    if sr < 16000 or not np.isfinite(audio).all():
        return None, "sample_rate_or_nonfinite"
    audio = audio.mean(axis=1)
    c0, c1 = int((centre_s - 0.05) * sr), int((centre_s + 0.05) * sr)
    v1 = int((centre_s + 0.13) * sr)
    if c0 < 0 or v1 > len(audio) or c1 <= c0:
        return None, "window_out_of_bounds"

    def spectrum(x):
        if len(x) < 256:
            return None
        power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        freq = np.fft.rfftfreq(len(x), 1 / sr)
        keep = freq < 8000
        power, freq = power[keep], freq[keep]
        if not np.isfinite(power).all() or power.sum() <= 0:
            return None
        return power, freq

    consonant, vowel = spectrum(audio[c0:c1]), spectrum(audio[c1:v1])
    if consonant is None or vowel is None:
        return None, "silent_or_short_window"
    power, freq = consonant
    vp, vf = vowel
    target = (freq >= 1000) & (freq < 8000)
    vowel_band = (vf >= 500) & (vf < 3000)
    if not target.any() or not vowel_band.any() or power[target].sum() <= 0 or vp[vowel_band].sum() <= 0:
        return None, "empty_metric_band"
    total = power.sum()
    values = np.array([
        (freq[target] * power[target]).sum() / power[target].sum(),
        (vf[vowel_band] * vp[vowel_band]).sum() / vp[vowel_band].sum(),
        power[freq >= 4000].sum() / total,
        power[freq < 400].sum() / total,
    ], dtype=float)
    if not np.isfinite(values).all():
        return None, "nonfinite_metric"
    return dict(zip(METRICS, map(float, values))), "ok"


def bootstrap(values: dict[tuple[str, int], float], draws=10000, seed=0):
    groups = defaultdict(list)
    for (filename, _), value in values.items():
        groups[filename].append(value)
    names = sorted(groups)
    if not names:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci95": None}
    point = float(np.mean(list(values.values())))
    if len(names) < 2:
        ci = None
    else:
        rng = np.random.default_rng(seed)
        sample = np.empty(draws)
        for i in range(draws):
            chosen = rng.choice(names, len(names), replace=True)
            sample[i] = np.mean([v for name in chosen for v in groups[name]])
        ci = [float(np.quantile(sample, 0.025)), float(np.quantile(sample, 0.975))]
    return {"n": len(values), "n_clusters": len(names), "mean": point, "ci95": ci}


def absolute_stats(values, expected, metric):
    lo, hi = BOUNDS[metric]
    observed = [v[metric] for v in values.values()]
    missing = len(expected) - len(observed)
    if not expected:
        return {"n": 0, "missing": 0, "mean": None, "missing_bounds": None}
    total = sum(observed)
    return {
        **bootstrap({k: v[metric] for k, v in values.items()}),
        "missing": missing,
        "missing_bounds": [(total + missing * lo) / len(expected), (total + missing * hi) / len(expected)],
    }


def paired_stats(base, target, expected, metric):
    lo, hi = BOUNDS[metric]
    observed = {}
    low, high = 0.0, 0.0
    for key in expected:
        b, t = base.get(key), target.get(key)
        if b is not None and t is not None:
            observed[key] = t[metric] - b[metric]
        else:
            blo, bhi = (b[metric], b[metric]) if b is not None else (lo, hi)
            tlo, thi = (t[metric], t[metric]) if t is not None else (lo, hi)
            low += tlo - bhi
            high += thi - blo
    point = bootstrap(observed)
    point["missing"] = len(expected) - len(observed)
    point["missing_bounds"] = [
        (sum(observed.values()) + low) / len(expected) if expected else None,
        (sum(observed.values()) + high) / len(expected) if expected else None,
    ]
    return point


def load_arm(root: Path, arm: str):
    token_path = root / arm / "gen_zx_tokens.jsonl"
    return {
        "arm": arm,
        "token_path": token_path,
        "tokens": records(token_path, arm, "token"),
        "files": records(token_path, arm, "file"),
    }


def arm_report(root: Path, seed: str):
    arms = {}
    for strength, suffix in STRENGTHS:
        arm = seed + (f"-{suffix}" if suffix else "")
        try:
            arms[strength] = load_arm(root, arm)
        except FileNotFoundError:
            arms[strength] = {"arm": arm, "missing": True, "token_path": root / arm / "gen_zx_tokens.jsonl"}
    present_arms = [arms[s]["arm"] for s, _ in STRENGTHS if not arms[s].get("missing")]
    missing_arms = [arms[s]["arm"] for s, _ in STRENGTHS if arms[s].get("missing")]
    incomplete_arms = [arms[s]["arm"] for s, _ in STRENGTHS
                       if not arms[s].get("missing") and (not arms[s].get("tokens") or not arms[s].get("files"))]
    base = arms[0.0]
    if base.get("missing"):
        return {"seed": seed, "status": "INCOMPLETE", "present_arms": present_arms,
                "missing_arms": missing_arms, "symbols": {}}
    if not base["tokens"] or not base["files"]:
        return {"seed": seed, "status": "INCOMPLETE", "present_arms": present_arms,
                "missing_arms": missing_arms, "reason": "M000 has no token/file records", "symbols": {}}

    expected_by_symbol = defaultdict(dict)
    for key, row in base["tokens"].items():
        symbol = row.get("sym")
        if symbol in {"zˤ", "z", "ðˤ", "tˤ"}:
            expected_by_symbol[symbol][key] = row
    # File-level failures have no token records. Reconstruct their expected
    # token keys from the recorded phone sequence so they remain in coverage
    # and missing-sample bounds.
    for filename, row in base["files"].items():
        for j, raw_symbol in enumerate(row.get("phones") or []):
            symbol = str(raw_symbol).replace("ː", "")
            if symbol in {"zˤ", "z", "ðˤ", "tˤ"}:
                expected_by_symbol[symbol].setdefault(
                    (filename, j), {"filename": filename, "j": j, "sym": symbol,
                                    "status": "m000_file:" + str(row.get("status", "unknown"))})
    centres = {key: float(row["centre_s"]) for key, row in base["tokens"].items()
               if isinstance(row.get("centre_s"), (int, float)) and math.isfinite(float(row["centre_s"]))}
    out = {"seed": seed, "status": "INCOMPLETE" if missing_arms or incomplete_arms else "COMPLETE",
           "present_arms": present_arms, "missing_arms": missing_arms,
           "incomplete_arms": incomplete_arms,
           "alignment": "M000 centre_s", "symbols": {}}
    for symbol in ("zˤ", "z", "ðˤ", "tˤ"):
        expected_rows = expected_by_symbol[symbol]
        expected = sorted(expected_rows)
        by_strength = {}
        for strength, _ in STRENGTHS:
            arm = arms[strength]
            values, reasons, drift = {}, defaultdict(int), []
            if arm.get("missing"):
                reasons["arm_missing"] = len(expected)
            else:
                base_files = base["files"]
                for key in expected:
                    centre = centres.get(key)
                    file_row = arm["files"].get(key[0])
                    base_file = base_files.get(key[0])
                    if centre is None:
                        reasons["m000_alignment_missing"] += 1
                        continue
                    if file_row is None:
                        reasons["file_record_missing"] += 1
                        continue
                    file_name = file_row.get("file") if file_row else None
                    base_name = base_file.get("file") if base_file else None
                    if (not isinstance(file_name, str) or not file_name
                            or not isinstance(base_name, str) or not base_name
                            or file_name != base_name or not file_row.get("role")
                            or file_row.get("role") != base_file.get("role")):
                        reasons["condition_or_seed_mismatch"] += 1
                        continue
                    own = arm["tokens"].get(key, {}).get("centre_s")
                    if isinstance(own, (int, float)) and math.isfinite(float(own)):
                        drift.append(float(own) - centre)
                    wav = root / arm["arm"] / "gen_zx" / "wav" / file_name
                    if not wav.is_file():
                        reasons["audio_missing"] += 1
                        continue
                    value, reason = metric_audio(wav, centre)
                    if value is None:
                        reasons[reason] += 1
                    else:
                        values[key] = value
            by_strength[str(strength)] = {
                "arm": arm["arm"], "attempted": len(expected),
                "token_records_all_status": sum(k in arm.get("tokens", {}) for k in expected),
                "audio_measured": len(values), "missing_or_invalid": len(expected) - len(values),
                "failure_reasons": dict(sorted(reasons.items())),
                "centre_drift_n": len(drift),
                "centre_drift_s_mean_abs": float(np.mean(np.abs(drift))) if drift else None,
                "centre_drift_s_max_abs": float(np.max(np.abs(drift))) if drift else None,
                "values": values,
            }
        base_values = by_strength["0.0"]["values"]
        symbol_out = {"attempted_m000": len(expected), "strengths": {}}
        for strength, _ in STRENGTHS:
            row = by_strength[str(strength)]
            abs_stats = {metric: absolute_stats(row["values"], expected, metric) for metric in METRICS}
            paired = None if strength == 0 else {metric: paired_stats(base_values, row["values"], expected, metric) for metric in METRICS}
            row = {k: v for k, v in row.items() if k != "values"}
            row["absolute"] = abs_stats
            if paired is not None:
                row["paired_vs_m000"] = paired
            symbol_out["strengths"][str(strength)] = row
        out["symbols"][symbol] = symbol_out
    return out


def real_calibration(root: Path, raw: Path):
    chosen = None
    token_rows = files = None
    for seed in ("PXZS1-M000", "PXZS2-M000", "PXZS3-M000", "PXZS4-M000"):
        candidate = root / seed / "gen_zx_tokens.jsonl"
        if not candidate.is_file():
            continue
        candidate_tokens = records(candidate, "real_reference", "token")
        candidate_files = records(candidate, "real_reference", "file")
        if candidate_tokens or candidate_files:
            chosen, token_rows, files = candidate, candidate_tokens, candidate_files
            break
    if chosen is None:
        return {"status": "MISSING_INPUT", "reason": "no M000 token export for real calibration"}
    path = chosen
    out = {"status": "INCOMPLETE", "source": str(path.parent.name)}
    for symbol in ("zˤ", "z"):
        expected = {key: row for key, row in token_rows.items() if row.get("sym") == symbol}
        for filename, row in files.items():
            for j, raw_symbol in enumerate(row.get("phones") or []):
                if str(raw_symbol).replace("ː", "") == symbol:
                    expected.setdefault((filename, j), {"filename": filename, "j": j, "sym": symbol,
                                                        "status": "real_file:" + str(row.get("status", "unknown"))})
        values, reasons = {}, defaultdict(int)
        for key, row in expected.items():
            file_row = files.get(key[0])
            if file_row is None:
                reasons["file_record_missing"] += 1
                continue
            file_name = file_row.get("file") if file_row else None
            if not isinstance(file_name, str) or not file_name:
                reasons["audio_path_missing"] += 1
                continue
            wav = raw / file_name
            centre = row.get("centre_s")
            if not isinstance(centre, (int, float)) or not math.isfinite(float(centre)):
                value, reason = None, "real_alignment_missing"
            else:
                value, reason = metric_audio(wav, float(centre)) if wav.is_file() else (None, "audio_missing")
            if value is None:
                reasons[reason] += 1
            else:
                values[key] = value
        out[symbol] = {
            "attempted": len(expected), "audio_measured": len(values),
            "failure_reasons": dict(sorted(reasons.items())),
            "absolute": {metric: absolute_stats(values, expected, metric) for metric in METRICS},
        }
    if all(out[s]["attempted"] > 0 and out[s]["audio_measured"] > 0 for s in ("zˤ", "z")):
        out["status"] = "COMPLETE"
        out["zˤ_minus_z_means"] = {
            metric: out["zˤ"]["absolute"][metric]["mean"] - out["z"]["absolute"][metric]["mean"]
            for metric in METRICS
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if os.path.lexists(args.output):
        raise SystemExit(f"refusing to overwrite {args.output}")
    seed_arms = [seed + (f"-{suffix}" if suffix else "") for seed in ("PXZS1", "PXZS2", "PXZS3", "PXZS4") for _, suffix in STRENGTHS]
    input_paths = [args.root / arm / "gen_zx_tokens.jsonl" for arm in seed_arms if (args.root / arm / "gen_zx_tokens.jsonl").is_file()]
    if not input_paths:
        raise SystemExit("no dose token exports found")
    report = {
        "schema": "upb-dose-cpu-fixed-m000/2",
        "status": "PROVISIONAL_ACOUSTIC_ONLY",
        "alignment": "primary windows use M000 centre_s; target own alignment is drift metadata only",
        "window": {"consonant": "centre ±50 ms", "following_vowel": "centre+50..130 ms", "fft_hz": "<8000"},
        "metrics": list(METRICS), "identity": "NOT_MEASURED: current export has no calibrated decode_symbol",
        "seeds": [arm_report(args.root, seed) for seed in ("PXZS1", "PXZS2", "PXZS3", "PXZS4")],
        "real_calibration": real_calibration(args.root, args.raw),
        "provenance": {"script_sha256": sha256(Path(__file__)), "input_sha256": {str(p): sha256(p) for p in input_paths}},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=args.output.name + ".", dir=args.output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
            fh.flush(); os.fsync(fh.fileno())
        os.link(tmp, args.output)
        os.unlink(tmp)
        dir_fd = os.open(args.output.parent, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(json.dumps({"schema": report["schema"], "status": report["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()

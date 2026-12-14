#!/usr/bin/env python3
"""Exploratory timing readout for existing C1 dose audio.

This is deliberately not a gate or identity evaluator. It uses the M000 token
centres to select plain-z tokens, compares the same generated item at M000 and
M150, and reports whether an apparent acoustic shift is reduced at the target
arm's own centre or at a local sibilance peak. It is fail-closed about missing
records and never writes over an output.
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


METRICS = ("centroid_hz", "sibilance_share")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def index(path: Path, kind: str, model: str):
    if not path.is_file():
        raise FileNotFoundError(path)
    out = {}
    for row in read_jsonl(path):
        if row.get("rec") != kind or row.get("model") != model:
            continue
        key = (row["filename"], int(row["j"])) if kind == "token" else row["filename"]
        if key in out:
            raise ValueError(f"duplicate {kind} key {key} in {path}")
        out[key] = row
    return out


def audio_metric(path: Path, centre_s: float):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr < 16000 or not np.isfinite(audio).all():
        raise ValueError("sample_rate_or_nonfinite")
    audio = audio.mean(axis=1)
    c0 = int((centre_s - 0.05) * sr)
    c1 = int((centre_s + 0.05) * sr)
    if c0 < 0 or c1 > len(audio) or c1 <= c0:
        raise ValueError("window_out_of_bounds")
    window = audio[c0:c1]
    power = np.abs(np.fft.rfft(window * np.hanning(len(window)))) ** 2
    freq = np.fft.rfftfreq(len(window), 1 / sr)
    keep = freq < 8000
    power, freq = power[keep], freq[keep]
    if not np.isfinite(power).all() or power.sum() <= 0:
        raise ValueError("silent_or_short_window")
    band = (freq >= 1000) & (freq < 8000)
    if not band.any() or power[band].sum() <= 0:
        raise ValueError("empty_metric_band")
    return {
        "centroid_hz": float((freq[band] * power[band]).sum() / power[band].sum()),
        "sibilance_share": float(power[freq >= 4000].sum() / power.sum()),
    }


def mean(values):
    return float(np.mean(values)) if values else None


def resolve_audio(root: Path, arm: str, files: dict, filename: str):
    row = files.get(filename)
    if row is None or not isinstance(row.get("file"), str) or not row["file"]:
        raise ValueError("file_record_missing")
    path = root / arm / "gen_zx" / "wav" / row["file"]
    if not path.is_file():
        raise ValueError("audio_missing")
    return path


def one_seed(root: Path, seed: str):
    m000 = seed + "-M000"
    m150 = seed + "-M150"
    base_path = root / m000 / "gen_zx_tokens.jsonl"
    hi_path = root / m150 / "gen_zx_tokens.jsonl"
    base_tokens = index(base_path, "token", m000)
    base_files = index(base_path, "file", m000)
    hi_tokens = index(hi_path, "token", m150)
    hi_files = index(hi_path, "file", m150)
    if not base_tokens or not base_files or not hi_files:
        raise ValueError(f"empty_index:{seed}")
    z_rows = {k: v for k, v in base_tokens.items() if v.get("sym") == "z"}
    z_emphatic_positions = defaultdict(list)
    all_emphatic_positions = defaultdict(list)
    for filename, file_row in base_files.items():
        phones = file_row.get("phones")
        if not isinstance(phones, list):
            phones = [row.get("sym") for (name, _), row in base_tokens.items() if name == filename]
        for j, raw_symbol in enumerate(phones):
            symbol = str(raw_symbol).replace("ː", "")
            if "ˤ" in symbol:
                all_emphatic_positions[filename].append(j)
                if symbol == "zˤ":
                    z_emphatic_positions[filename].append(j)
    groups = {"before_zˤ": [], "after_zˤ": [], "other_emphatic": [], "none": []}
    attempted = defaultdict(int)
    failures = defaultdict(lambda: defaultdict(int))
    for key, row in sorted(z_rows.items()):
        filename, j = key
        z_positions = z_emphatic_positions[filename]
        all_positions = all_emphatic_positions[filename]
        if z_positions:
            group = "after_zˤ" if any(p < j for p in z_positions) else "before_zˤ"
        else:
            group = "other_emphatic" if all_positions else "none"
        attempted[group] += 1
        m000_centre = row.get("centre_s")
        hi_centre = hi_tokens.get(key, {}).get("centre_s")
        if not isinstance(m000_centre, (int, float)) or not math.isfinite(float(m000_centre)):
            failures[group]["m000_alignment_missing"] += 1
            continue
        hi_row = hi_tokens.get(key)
        if hi_row is not None and hi_row.get("sym") != "z":
            failures[group]["condition_or_symbol_mismatch"] += 1
            continue
        try:
            base_file = base_files.get(filename)
            target_file = hi_files.get(filename)
            if (base_file is None or target_file is None
                    or base_file.get("file") != target_file.get("file")
                    or not base_file.get("role")
                    or base_file.get("role") != target_file.get("role")):
                raise ValueError("condition_or_file_pair_mismatch")
            m000_path = resolve_audio(root, m000, base_files, filename)
            hi_path = resolve_audio(root, m150, hi_files, filename)
            b = audio_metric(m000_path, float(m000_centre))
            target_m000 = audio_metric(hi_path, float(m000_centre))
            def local_peak(path):
                candidates = []
                for offset in (i / 100.0 for i in range(-15, 16)):
                    try:
                        metric = audio_metric(path, float(m000_centre) + offset)
                    except ValueError:
                        continue
                    candidates.append((metric["sibilance_share"], offset, metric))
                if not candidates:
                    raise ValueError("no_local_peak")
                return max(candidates, key=lambda x: x[0])

            _, m000_peak_offset, m000_peak = local_peak(m000_path)
            _, target_peak_offset, target_peak = local_peak(hi_path)
            target_own = None
            if isinstance(hi_centre, (int, float)) and math.isfinite(float(hi_centre)):
                try:
                    target_own = audio_metric(hi_path, float(hi_centre))
                except ValueError as exc:
                    failures[group][str(exc) + ":own"] += 1
            else:
                failures[group]["m150_alignment_missing"] += 1
        except (OSError, ValueError) as exc:
            failures[group][str(exc)] += 1
            continue
        groups[group].append({
            "filename": filename, "j": j, "m000_centre_s": float(m000_centre),
            "m150_centre_s": float(hi_centre) if isinstance(hi_centre, (int, float)) else None,
            "m000_peak_offset_s": m000_peak_offset, "m150_peak_offset_s": target_peak_offset,
            "m000": b, "target_at_m000": target_m000,
            "target_at_own": target_own, "target_at_peak": target_peak,
            "m000_at_peak": m000_peak,
        })

    out = {"seed": seed, "groups": {}}
    for group, rows in groups.items():
        deltas = {}
        for anchor, baseline in (("target_at_m000", "m000"),
                                 ("target_at_own", "m000"),
                                 ("target_at_peak", "m000_at_peak")):
            for metric in METRICS:
                vals = [r[anchor][metric] - r[baseline][metric] for r in rows
                        if r[anchor] is not None]
                deltas[f"{anchor}_minus_m000_{metric}"] = {
                    "n": len(vals), "mean": mean(vals),
                    "mean_abs": mean([abs(v) for v in vals]),
                }
        out["groups"][group] = {
            "attempted": attempted[group], "n": len(rows),
            "failures": dict(sorted(failures[group].items())),
            "drift_mean_s": mean([r["m150_centre_s"] - r["m000_centre_s"] for r in rows
                                   if r["m150_centre_s"] is not None]),
            "drift_mean_abs_s": mean([abs(r["m150_centre_s"] - r["m000_centre_s"]) for r in rows
                                      if r["m150_centre_s"] is not None]),
            "drift_max_abs_s": max((abs(r["m150_centre_s"] - r["m000_centre_s"])
                                     for r in rows if r["m150_centre_s"] is not None), default=None),
            "deltas": deltas,
            "items": rows,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="dose export root containing PXZS*-M000/M150")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit(f"refusing to overwrite {args.output}")
    inputs = []
    for seed in ("PXZS2", "PXZS3", "PXZS4"):
        for arm in (seed + "-M000", seed + "-M150"):
            path = args.root / arm / "gen_zx_tokens.jsonl"
            if not path.is_file():
                raise SystemExit(f"missing required input {path}")
            inputs.append(path)
    report = {
        "schema": "upb-exploratory-dose-timing/1",
        "status": "EXPLORATORY",
        "question": "does a plain-z acoustic shift persist when the target arm is measured at its own or local-peak timing?",
        "selection": "plain z tokens from M000; groups use all emphatic phones from the M000 file: before/after zˤ, other-emphatic, or no emphatic",
        "arms": "PXZS2-4 M000 and M150; same file/token keys",
        "window": "100 ms spectral window; local peak searches ±150 ms in 10 ms steps",
        "metrics": list(METRICS),
        "limitations": ["acoustic-only", "no calibrated identity decode", "three seeds", "generated audio only", "local peaks may latch onto adjacent sibilants"],
        "seeds": [one_seed(args.root, seed) for seed in ("PXZS2", "PXZS3", "PXZS4")],
        "provenance": {"script_sha256": sha256(Path(__file__)),
                       "input_sha256": {str(p): sha256(p) for p in inputs}},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=args.output.name + ".", dir=args.output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp_name, args.output)
        os.unlink(tmp_name)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

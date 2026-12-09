#!/usr/bin/env python3
"""Recogniser-independent preservation measurements on a free-running results.json.

For every adapted model against ``base`` on the same (role, filename, seed), per language:
  frames            generated length (paired delta and ratio)
  cap               share of generations that hit the frame limit
  voice_cos         cosine between the long-term log-mel statistics (mean and std per band) of the
                    generation and of the real recording of the same sentence by the same reader:
                    a coarse timbre/level proxy, not a speaker-verification score
  rms_db            level
The null of ``voice_cos`` is measured in the same call: each generation is also compared with the
real recording of a different reader of the same language (``voice_cos_other``); the measure can
tell preservation from damage only where base is clearly above that null.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from upb_iface.metrics import paired_bootstrap_delta  # noqa: E402


def logmel_stats(path: Path, sr_out: int = 16000, n_fft: int = 400, hop: int = 160, bands: int = 40) -> np.ndarray | None:
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != sr_out:
        x = resample_poly(x, sr_out, sr).astype("float32")
    if x.size < n_fft * 4:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    edges = np.floor((n_fft + 1) * _mel_points(bands + 2, sr_out) / sr_out).astype(int)
    fb = np.zeros((bands, power.shape[1]))
    for b in range(bands):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        if mid > lo:
            fb[b, lo:mid] = (np.arange(lo, mid) - lo) / (mid - lo)
        if hi > mid:
            fb[b, mid:hi] = (hi - np.arange(mid, hi)) / (hi - mid)
    mel = np.log(power @ fb.T + 1e-8)
    active = mel[mel.mean(1) > np.percentile(mel.mean(1), 30)]  # drop the quietest frames (pauses)
    if len(active) < 8:
        return None
    return np.concatenate([active.mean(0), active.std(0)])


def _mel_points(n: int, sr: int) -> np.ndarray:
    mel = np.linspace(0, 2595 * np.log10(1 + (sr / 2) / 700), n)
    return 700 * (10 ** (mel / 2595) - 1)


def cos(a, b) -> float | None:
    if a is None or b is None:
        return None
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def rms_db(path: Path) -> float:
    import soundfile as sf
    x, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="results.json of generate_acquisition.py")
    ap.add_argument("--reference-model", default="base")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run = json.loads(a.results.read_text(encoding="utf-8"))
    root = a.results.parent
    refs = {r["filename"]: r for r in run["references"]}
    real = {fn: logmel_stats(Path(r["audio"])) for fn, r in refs.items()}
    by_lang = defaultdict(list)
    for fn, r in refs.items():
        by_lang[r["language"]].append(fn)
    speaker = {rec["filename"]: rec["speaker"] for rec in run["records"]}

    def other_of(fn: str) -> str | None:
        pool = sorted(x for x in by_lang[refs[fn]["language"]] if speaker.get(x) != speaker.get(fn) and real[x] is not None)
        return pool[hash(fn) % len(pool)] if pool else None

    rows = {}
    for rec in run["records"]:
        st = logmel_stats(root / rec["file"])
        other = other_of(rec["filename"])
        rows[(rec["model"], rec["role"], rec["language"], rec["filename"], rec["seed"])] = {
            "frames": float(rec["frames"]), "cap": float(bool(rec["hit_max_frames"])),
            "voice_cos": cos(st, real[rec["filename"]]), "voice_cos_other": cos(st, real[other]) if other else None,
            "rms_db": rms_db(root / rec["file"])}
    cells = defaultdict(list)
    for (model, role, lang, fn, seed), v in rows.items():
        cells[(model, role, lang)].append(((fn, seed), v))
    table, deltas = {}, {}
    for (model, role, lang), items in sorted(cells.items()):
        def mean(k):
            vals = [v[k] for _, v in items if v[k] is not None]
            return sum(vals) / len(vals) if vals else None
        table[f"{model}@{role}|{lang}"] = {"items": len(items), **{k: mean(k) for k in ("frames", "cap", "voice_cos", "voice_cos_other", "rms_db")}}
        if model == a.reference_model or (a.reference_model, role, lang) not in cells:
            continue
        ref = dict(cells[(a.reference_model, role, lang)])
        for k in ("frames", "voice_cos", "rms_db"):
            x, y = [], []
            for key, v in items:
                if key in ref and v[k] is not None and ref[key][k] is not None:
                    x.append(v[k])
                    y.append(ref[key][k])
            if len(x) >= 2:
                deltas[f"{k}: {model} - {a.reference_model} @{role}|{lang}"] = {**paired_bootstrap_delta(x, y), "pairs": len(x)}
    out = {"schema": "upb-preservation/1", "source": str(a.results), "effective_config": run.get("effective_config"),
           "cells": table, "paired_deltas": deltas,
           "interpretation": "Length, level and a coarse long-term spectral proxy. voice_cos is usable as a "
                             "preservation signal only where the base model's value clearly exceeds voice_cos_other."}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(table), "deltas": len(deltas)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

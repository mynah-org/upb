#!/usr/bin/env python3
"""Independent exploratory diagnostics for decoded experiment WAVs.

These measurements detect truncation/silence/large global changes and make
short-vs-long matched outputs auditable. They are not a phonetic correctness
detector and must not be used as a promotion metric by themselves.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def metrics(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = np.asarray(x, dtype=np.float64)
    signs = np.signbit(x[1:]) != np.signbit(x[:-1]) if x.size > 1 else np.array([])
    return {
        "path": str(path),
        "sample_rate": int(sr),
        "samples": int(x.size),
        "duration_s": float(x.size / sr),
        "rms": float(np.sqrt(np.mean(x * x) + 1e-12)) if x.size else 0.0,
        "peak": float(np.max(np.abs(x))) if x.size else 0.0,
        "zero_crossings_per_s": float(signs.sum() / max(x.size / sr, 1e-9)),
        "nonzero_fraction": float(np.mean(np.abs(x) > 1e-5)) if x.size else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    records = [metrics(p) for p in sorted(args.directory.glob("*.wav"))]
    result = {
        "status": "EXPLORATORY_AUDIO_DIAGNOSTICS",
        "n": len(records),
        "records": records,
        "interpretation": "Waveform diagnostics only; no independent phonetic correctness claim.",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"n": len(records), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

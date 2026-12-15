#!/usr/bin/env python3
"""CPU-only exploratory audit of target audio and the G1 continuation contract.

This intentionally reports energy estimates, not calibrated VAD or completeness
ground truth. It is designed to run through the worker's ``cpu.sh`` wrapper.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def frame_bounds(x, sr: int) -> dict:
    """Return the existing exploratory 20-ms energy bounds in sample-safe form."""
    import numpy as np

    total = len(x) / float(sr) if sr else 0.0
    hop = max(1, int(round(0.02 * sr)))
    n = len(x) // hop
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if n < 3 or not np.isfinite(x).all() or peak == 0.0:
        return {"total_s": total, "active_s_est": 0.0, "leading_s_est": total, "trailing_s_est": 0.0,
                "internal_pause_s_est": 0.0, "internal_pause_count_est": 0, "valid": False}
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(float(rms.max()) * 0.05, 1e-4)
    active = rms > threshold
    idx = np.flatnonzero(active)
    if not len(idx):
        return {"total_s": total, "active_s_est": 0.0, "leading_s_est": total, "trailing_s_est": 0.0,
                "internal_pause_s_est": 0.0, "internal_pause_count_est": 0, "valid": False}
    first, last = int(idx[0]), int(idx[-1])
    gaps = []
    i = first
    while i <= last:
        if active[i]:
            i += 1
            continue
        j = i
        while j <= last and not active[j]:
            j += 1
        gaps.append((j - i) * hop / sr)
        i = j
    return {"total_s": total, "active_s_est": (last - first + 1) * hop / sr,
            "leading_s_est": first * hop / sr, "trailing_s_est": max(0.0, total - (last + 1) * hop / sr),
            "internal_pause_s_est": sum(g for g in gaps if g >= 0.04),
            "internal_pause_count_est": sum(g >= 0.04 for g in gaps),
            "first_frame": first, "last_frame": last, "hop": hop, "valid": True}


def measure(path: str) -> dict:
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return frame_bounds(x.mean(axis=1), sr)


def aggregate(records: list[dict]) -> dict:
    keys = ("total_s", "active_s_est", "leading_s_est", "trailing_s_est", "internal_pause_s_est", "internal_pause_count_est")
    return {"n": len(records), **{f"mean_{k}": statistics.fmean(float(r[k]) for r in records) if records else None for k in keys},
            "invalid": sum(not r["valid"] for r in records)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    by_lang = defaultdict(list)
    all_records = []
    self_prompt = 0
    boundaries = defaultdict(int)
    for line in a.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rec = measure(str(row["audio"]))
        rec.update({"filename": row["filename"], "language": row["language"], "duration_manifest": row.get("duration"),
                    "self_prompt": bool(row.get("self_prompt")), "prompt_s": (row.get("split") or {}).get("prompt_s"),
                    "target_start_s": (row.get("split") or {}).get("target_start_s")})
        events = row.get("boundary_events") or []
        for event in events:
            if event:
                boundaries[event] += 1
        by_lang[str(row["language"])].append(rec)
        all_records.append(rec)
        self_prompt += int(rec["self_prompt"])
    result = {"schema": "upb-prosody-stage0/1", "status": "EXPLORATORY", "instrument": "energy_20ms_peak5pct",
              "vad_ground_truth": False, "rows": len(all_records), "self_prompt_rows": self_prompt,
              "self_prompt_fraction": self_prompt / len(all_records) if all_records else None,
              "boundary_counts": dict(sorted(boundaries.items())), "overall": aggregate(all_records),
              "by_language": {lg: aggregate(rs) for lg, rs in sorted(by_lang.items())},
              "records": all_records}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "rows": len(all_records), "out": str(a.out),
                      "self_prompt_fraction": result["self_prompt_fraction"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

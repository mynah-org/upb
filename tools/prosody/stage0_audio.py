#!/usr/bin/env python3
"""CPU-only exploratory audit of target audio and the G1 continuation contract.

This intentionally reports energy estimates, not calibrated VAD or completeness
ground truth. It is designed to run through the worker's ``cpu.sh`` wrapper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


def frame_bounds(x, sr: int) -> dict:
    """Return the existing exploratory 20-ms energy bounds in sample-safe form."""
    import numpy as np

    total = len(x) / float(sr) if sr > 0 else 0.0
    if sr <= 0:
        return {"total_s": total, "active_s_est": 0.0, "leading_s_est": total, "trailing_s_est": 0.0,
                "internal_pause_s_est": 0.0, "internal_pause_count_est": 0, "sample_rate": sr, "valid": False}
    hop = max(1, int(round(0.02 * sr)))
    n = len(x) // hop
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if n < 3 or not np.isfinite(x).all() or peak == 0.0:
        return {"total_s": total, "active_s_est": 0.0, "leading_s_est": total, "trailing_s_est": 0.0,
                "internal_pause_s_est": 0.0, "internal_pause_count_est": 0, "sample_rate": sr, "valid": False}
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(float(rms.max()) * 0.05, 1e-4)
    active = rms > threshold
    idx = np.flatnonzero(active)
    if not len(idx):
        return {"total_s": total, "active_s_est": 0.0, "leading_s_est": total, "trailing_s_est": 0.0,
                "internal_pause_s_est": 0.0, "internal_pause_count_est": 0, "sample_rate": sr, "valid": False}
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
            "first_frame": first, "last_frame": last, "hop": hop, "sample_rate": sr, "valid": True}


def measure(path: str) -> dict:
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return frame_bounds(x.mean(axis=1), sr)


def aggregate(records: list[dict]) -> dict:
    keys = ("total_s", "active_s_est", "leading_s_est", "trailing_s_est", "internal_pause_s_est", "internal_pause_count_est")
    valid = [r for r in records if r["valid"]]
    return {"n": len(records), "valid_n": len(valid),
            **{f"mean_{k}": statistics.fmean(float(r[k]) for r in valid) if valid else None for k in keys},
            "invalid": len(records) - len(valid)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    by_lang = defaultdict(list)
    all_records = []
    self_prompt = 0
    self_prompt_known = 0
    split_formats = defaultdict(int)
    boundary_events_known = 0
    boundaries = defaultdict(int)
    manifest_bytes = a.manifest.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    for line in manifest_bytes.decode("utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("each manifest row must be an object")
        for key in ("filename", "language", "audio"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{key} must be a non-empty string")
        audio_path = Path(row["audio"])
        if not audio_path.is_absolute():
            audio_path = a.manifest.parent / audio_path
        rec = measure(str(audio_path))
        raw_split = row.get("split")
        if isinstance(raw_split, dict):
            split, split_format, split_label = raw_split, "structured", None
        elif isinstance(raw_split, str):
            split, split_format, split_label = {}, "legacy_string", raw_split
        elif raw_split is None:
            split, split_format, split_label = {}, ("null" if "split" in row else "missing"), None
        else:
            raise ValueError(f"unsupported split type for {row.get('filename')}: {type(raw_split).__name__}")
        raw_self_prompt = row.get("self_prompt")
        known_self_prompt = isinstance(raw_self_prompt, bool)
        if raw_self_prompt is not None and not known_self_prompt:
            raise ValueError(f"self_prompt must be bool or null for {row.get('filename')}")
        self_prompt_value = raw_self_prompt if known_self_prompt else None
        split_formats[split_format] += 1
        rec.update({"filename": row["filename"], "language": row["language"], "duration_manifest": row.get("duration"),
                    "self_prompt": self_prompt_value, "self_prompt_known": known_self_prompt,
                    "split_format": split_format, "split_label": split_label,
                    "prompt_s": split.get("prompt_s"), "target_start_s": split.get("target_start_s")})
        raw_events = row.get("boundary_events")
        if raw_events is None:
            events = []
        elif isinstance(raw_events, list):
            events = raw_events
            boundary_events_known += 1
        else:
            raise ValueError(f"boundary_events must be a list or null for {row.get('filename')}")
        for event in events:
            if not isinstance(event, str) or not event:
                raise ValueError(f"boundary_events must contain non-empty strings for {row.get('filename')}")
            boundaries[event] += 1
        rec["language"] = str(row["language"])
        by_lang[rec["language"]].append(rec)
        all_records.append(rec)
        if known_self_prompt:
            self_prompt_known += 1
            self_prompt += int(rec["self_prompt"])
    result = {"schema": "upb-prosody-stage0/2", "status": "EXPLORATORY", "instrument": "energy_20ms_peak5pct",
              "vad_ground_truth": False, "rows": len(all_records), "self_prompt_rows": self_prompt,
              "self_prompt_known_rows": self_prompt_known,
              "self_prompt_fraction": self_prompt / self_prompt_known if self_prompt_known else None,
              "boundary_events_known_rows": boundary_events_known,
              "manifest": str(a.manifest),
              "manifest_sha256": manifest_sha256,
              "split_formats": dict(sorted(split_formats.items())),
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

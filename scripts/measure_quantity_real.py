#!/usr/bin/env python3
"""Exploratory real-speech quantity calibration without CTC labels.

The annotation selects the local window, but the measured duration is obtained
from an energy/voicing envelope with a fixed thresholding rule. This is a
calibration diagnostic, not an independent phoneme recognizer.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read_audio(path, target_sr=24000):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != target_sr:
        x = resample_poly(x, target_sr, sr).astype("float32")
    return x, target_sr


def envelope_duration(x, sr, center, window=0.12, frame=0.020, hop=0.005):
    lo = max(0, int(round((center - window) * sr)))
    hi = min(len(x), int(round((center + window) * sr)))
    y = x[lo:hi]
    n = max(1, int(round(frame * sr)))
    h = max(1, int(round(hop * sr)))
    vals = []
    starts = []
    for i in range(0, max(1, len(y) - n + 1), h):
        z = y[i:i+n]
        if len(z) < n // 2:
            break
        vals.append(float(np.sqrt(np.mean(z * z) + 1e-12)))
        starts.append((lo + i + n / 2) / sr)
    env = np.asarray(vals, dtype=np.float64)
    if not len(env):
        return 0.0, 0.0
    noise = float(np.percentile(env, 10))
    peak = float(np.percentile(env, 90))
    threshold = max(noise * 2.5, noise + 0.20 * (peak - noise))
    active = env >= threshold
    mid = int(np.argmin(np.abs(np.asarray(starts) - center)))
    if not active[mid]:
        return 0.0, float(np.mean(active))
    a = mid
    b = mid + 1
    while a > 0 and active[a - 1]:
        a -= 1
    while b < len(active) and active[b]:
        b += 1
    return float(max(0.0, starts[b - 1] - starts[a] + frame)), float(np.mean(active))


def auc(labels, scores):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not len(pos) or not len(neg):
        return None
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.metadata.read_text().splitlines()]
    records = []
    for row in rows:
        audio_path = Path(row["audio"])
        try:
            present = audio_path.exists()
        except OSError:
            present = False
        if not present and "/root/upb-remote/" in str(audio_path):
            mapped = Path(os.environ.get("UPB_ROOT", "/root/upb-remote")) / str(audio_path).split("/root/upb-remote/", 1)[1]
            audio_path = mapped
        x, sr = read_audio(audio_path)
        for target in row["targets"]:
            center = 0.5 * (float(target["start_s"]) + float(target["end_s"]))
            measured, active_fraction = envelope_duration(x, sr, center)
            records.append({
                "id": row["id"], "speaker": row["speaker"], "type": target["type"],
                "annotated_s": float(target["duration_s"]),
                "measured_envelope_s": measured,
                "active_fraction": active_fraction,
            })
    labels = [r["type"] == "long" for r in records]
    scores = [r["measured_envelope_s"] for r in records]
    by_speaker = {}
    for sp in sorted({r["speaker"] for r in records}):
        rs = [r for r in records if r["speaker"] == sp]
        by_speaker[sp] = {
            "n": len(rs),
            "short_mean_s": float(np.mean([r["measured_envelope_s"] for r in rs if r["type"] == "short"])),
            "long_mean_s": float(np.mean([r["measured_envelope_s"] for r in rs if r["type"] == "long"])),
            "auc": auc([r["type"] == "long" for r in rs], [r["measured_envelope_s"] for r in rs]),
        }
    result = {
        "status": "EXPLORATORY_CALIBRATION",
        "measurement": "fixed local RMS envelope around independently annotated target center",
        "n": len(records), "short": sum(not x for x in labels), "long": sum(labels),
        "auc_pooled": auc(labels, scores), "by_speaker": by_speaker,
        "records": records,
        "limitations": ["annotation selects the window", "not a phone recognizer", "threshold can track coarticulation"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "n", "short", "long", "auc_pooled", "by_speaker")}, indent=2))


if __name__ == "__main__":
    main()

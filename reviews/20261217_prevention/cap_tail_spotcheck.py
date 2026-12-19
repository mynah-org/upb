#!/usr/bin/env python3
"""Spot-check: are PV cap tails silence or quiet babble? (worker, cpu.sh)
Frame RMS dBFS (stit.speech_bounds.frame_levels, 20 ms frames) over the last
20% of the wav for capped vs non-capped B3 PV500 generations."""
import json
import sys

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
import numpy as np
import soundfile as sf

from stit.speech_bounds import frame_levels

root = "/home/gabriele/upb-runtime/exp/nc1/B3DONOR25PV500-EMA/gen_pv"
rec = json.load(open(
    "/home/gabriele/upb-runtime/exp/nc1/B3DONOR25PV500-EMA/"
    "B3DONOR25PV500-EMA_preserve/recognition.json"))["items"]
caps = [i for i in rec if i.get("hit_max_frames")][:3]
non = [i for i in rec if not i.get("hit_max_frames")][:2]
for it in caps + non:
    p = f"{root}/wav/upb_true_cfg2__{it['filename']}__s{it['seed']}.wav"
    x, sr = sf.read(p, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    e = frame_levels(x, sr, 0.02)
    peak = float(np.percentile(e, 99))
    tail = e[int(len(e) * 0.8):]
    print(it["filename"], it["seed"], "cap", it.get("hit_max_frames"),
          "total_s", round(len(x) / sr, 2), "peak_p99", round(peak, 1),
          "tail20_med_dBFS", round(float(np.median(tail)), 1),
          "tail20_max_dBFS", round(float(np.max(tail)), 1),
          "frac_tail_below_peak-45dB", round(float(np.mean(tail < peak - 45)), 2))

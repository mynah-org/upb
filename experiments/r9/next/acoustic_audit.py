#!/usr/bin/env python3
"""Spectral measurements at probed tokens, independent of the recogniser's LABEL (numpy + soundfile; CPU; no model).

Only the token's POSITION comes from the recogniser (the inter-spike window written by identity_extract.py, 20 ms
frames): that is a stated dependence. On the audio within +-HALF_S of the window's centre (Hann, one spectrum):
  hf_share_db   energy at 4-8 kHz against all energy above 200 Hz, in dB           (sibilant frication)
  grave_db      energy at 200-1500 Hz against 2500-6000 Hz, in dB                  (grave against acute: q / p against k)
  cog_hz        spectral centre of gravity above 500 Hz
  level_db      RMS of the segment against the RMS of the whole file, in dB         (something is there at all)
One output row per input row that has a window and whose audio exists: the input row plus these fields.
usage: acoustic_audit.py EXTRACTION.jsonl AUDIO_ROOT OUT.jsonl
Calibration and application on real speech: identity_calib.py with --feature NAME (speaker-disjoint, same gate)."""
import json
import os
import sys

HALF_S = float(os.environ.get("UPB_AUDIT_HALF_S", "0.05"))
FRAME_S = 0.02


def band(spec, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return float(spec[m].sum()) + 1e-12


def main(a):
    import numpy as np
    import soundfile as sf
    src, root, out = a
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    cache = {}
    n = miss = 0
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for line in open(src, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            w = r.get("window")
            path = os.path.join(root, str(r.get("file")))
            if not w or not os.path.exists(path):
                miss += 1; continue
            if path not in cache:
                cache.clear()
                x, sr = sf.read(path, dtype="float64", always_2d=True)
                x = x.mean(axis=1)
                cache[path] = (x, sr, float(np.sqrt((x ** 2).mean()) + 1e-12))
            x, sr, rms = cache[path]
            c = (w[0] + w[1] + 1) / 2.0 * FRAME_S
            i0, i1 = max(0, int((c - HALF_S) * sr)), min(len(x), int((c + HALF_S) * sr))
            if i1 - i0 < int(0.03 * sr):
                miss += 1; continue
            seg = x[i0:i1]
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
            fr = np.fft.rfftfreq(len(seg), 1.0 / sr)
            top = min(8000.0, sr / 2.0)
            above = fr >= 500
            r.pop("max_post", None)
            r.update({"hf_share_db": round(10 * np.log10(band(spec, fr, 4000, top) / band(spec, fr, 200, sr / 2.0)), 3),
                      "grave_db": round(10 * np.log10(band(spec, fr, 200, 1500) / band(spec, fr, 2500, 6000)), 3),
                      "cog_hz": round(float((fr[above] * spec[above]).sum() / (spec[above].sum() + 1e-12)), 1),
                      "level_db": round(20 * np.log10(float(np.sqrt((seg ** 2).mean()) + 1e-12) / rms), 3), "samplerate": sr})
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    os.replace(out + ".tmp", out)
    print(json.dumps({"rows": n, "without_window_or_audio": miss, "out": out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

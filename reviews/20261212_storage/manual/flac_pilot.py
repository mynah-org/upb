#!/usr/bin/env python3
"""Lossless WAV -> FLAC pilot (read-only on the sources; encodes into a scratch directory, which it empties).

usage: flac_pilot.py OUT.json SCRATCH_DIR N_PER_TREE TREE [TREE ...]

For N files per tree (evenly spaced over the sorted list of *.wav): format and subtype; for integer PCM of 16 or 24
bits, encode to FLAC (same subtype), decode, and require sample-exact equality of the integer samples, equal rate,
channels and frame count. Floating-point and other subtypes are NOT converted (FLAC would quantise them): counted.
Reports bytes before / after and CPU seconds for encode and decode."""
import json
import os
import sys
import time

import numpy as np
import soundfile as sf


def main(a):
    out, scratch, n = a[0], a[1], int(a[2])
    os.makedirs(scratch, exist_ok=True)
    rep = {"schema": "upb-flac-pilot/1", "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__, "trees": {}}
    for tree in a[3:]:
        wavs = []
        for d, dirs, files in os.walk(tree):
            dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
            wavs += [os.path.join(d, f) for f in files if f.lower().endswith(".wav")]
            if len(wavs) > 200000:
                break
        wavs.sort()
        pick = [wavs[i] for i in sorted({int(k * (len(wavs) - 1) / max(1, n - 1)) for k in range(n)})] if wavs else []
        t = {"wav_files_seen": len(wavs), "sampled": len(pick), "subtypes": {}, "rates": {}, "channels": {}, "converted": 0, "identical": 0, "not_identical": [], "not_convertible": 0, "unreadable": 0,
             "header_inconsistent": 0, "wav_bytes": 0, "flac_bytes": 0, "encode_cpu_s": 0.0, "decode_cpu_s": 0.0, "audio_seconds": 0.0}
        for p in pick:
            try:
                info = sf.info(p)
            except Exception:
                t["unreadable"] += 1; continue
            t["subtypes"][info.subtype] = t["subtypes"].get(info.subtype, 0) + 1
            t["rates"][str(info.samplerate)] = t["rates"].get(str(info.samplerate), 0) + 1
            t["channels"][str(info.channels)] = t["channels"].get(str(info.channels), 0) + 1
            if info.format != "WAV" or info.subtype not in ("PCM_16", "PCM_24"):
                t["not_convertible"] += 1; continue
            dtype = "int16" if info.subtype == "PCM_16" else "int32"
            x, sr = sf.read(p, dtype=dtype, always_2d=True)
            if info.subtype == "PCM_24":
                x = x >> 8                                   # soundfile left-justifies 24-bit samples in int32
            if len(x) != info.frames:
                t["header_inconsistent"] += 1
            q = os.path.join(scratch, "pilot.flac")
            c0 = time.process_time()
            sf.write(q, x if info.subtype == "PCM_16" else (x << 8), sr, format="FLAC", subtype=info.subtype)
            c1 = time.process_time()
            y, sr2 = sf.read(q, dtype=dtype, always_2d=True)
            c2 = time.process_time()
            if info.subtype == "PCM_24":
                y = y >> 8
            i2 = sf.info(q)
            same = sr2 == sr and y.shape == x.shape and i2.subtype == info.subtype and np.array_equal(x, y)
            t["converted"] += 1; t["identical"] += int(same)
            if not same:
                t["not_identical"].append(p)
            t["wav_bytes"] += os.path.getsize(p); t["flac_bytes"] += os.path.getsize(q)
            t["encode_cpu_s"] += c1 - c0; t["decode_cpu_s"] += c2 - c1; t["audio_seconds"] += len(x) / sr
            os.unlink(q)
        if t["wav_bytes"]:
            t["flac_over_wav"] = round(t["flac_bytes"] / t["wav_bytes"], 4)
            t["encode_cpu_s_per_gib_wav"] = round(t["encode_cpu_s"] / (t["wav_bytes"] / 2**30), 1)
            t["decode_cpu_s_per_gib_wav"] = round(t["decode_cpu_s"] / (t["wav_bytes"] / 2**30), 1)
        rep["trees"][tree.replace(os.path.expanduser("~"), "~")] = t
        print(tree, {k: t[k] for k in ("wav_files_seen", "sampled", "subtypes", "rates", "converted", "identical", "not_convertible", "unreadable", "header_inconsistent")}, t.get("flac_over_wav"), t.get("encode_cpu_s_per_gib_wav"), flush=True)
    with open(out, "x") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
"""Lossless FLAC as the retained form of GENERATED audio of a finished standalone readout (CPU; numpy + soundfile).

The pinned evaluator writes WAV and the pinned scorer reads WAV: neither is changed. This runs AFTER scoring (and
after a listening pack was built from the directory, if one is wanted): every integer-PCM WAV under GEN_DIR is
encoded to FLAC with the same subtype, decoded again, and kept only if rate, channels, frame count and every integer
sample are equal. A manifest records, per file, the sha256 of the WAV and of the FLAC — the WAV's hash stays the
identity that readouts recorded. With --remove-wav the WAV is removed only after its own verification passed and the
manifest is on disk. Floating-point or other subtypes are never converted (FLAC would quantise them): they are
listed and left as they are.

usage: audio_to_flac.py GEN_DIR [--remove-wav]      (GEN_DIR must be under the standalone runtime root)
Restoring a WAV: `soundfile.write(path, *soundfile.read(flac, dtype='int32' or 'int16'), subtype=<recorded>)` gives
the same samples; the manifest's wav_sha256 tells whether the header bytes are also the same."""
import hashlib
import json
import os
import sys
import time

INT_SUBTYPES = {"PCM_16": "int16", "PCM_24": "int32"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def convert(wav: str) -> dict:
    import numpy as np
    import soundfile as sf
    info = sf.info(wav)
    row = {"wav": wav, "subtype": info.subtype, "samplerate": info.samplerate, "channels": info.channels, "frames": info.frames, "wav_bytes": os.path.getsize(wav)}
    if info.format != "WAV" or info.subtype not in INT_SUBTYPES:
        return row | {"status": "not_converted", "reason": f"format {info.format}, subtype {info.subtype}: not integer PCM of 16 or 24 bits"}
    dtype = INT_SUBTYPES[info.subtype]
    x, sr = sf.read(wav, dtype=dtype, always_2d=True)
    flac = wav[:-4] + ".flac"
    if os.path.exists(flac):
        return row | {"status": "not_converted", "reason": "a .flac of that name exists"}
    tmp = flac + ".tmp"
    sf.write(tmp, x, sr, format="FLAC", subtype=info.subtype)
    y, sr2 = sf.read(tmp, dtype=dtype, always_2d=True)
    back = sf.info(tmp)
    if sr2 != sr or y.shape != x.shape or back.subtype != info.subtype or not np.array_equal(x, y):
        os.remove(tmp)
        return row | {"status": "FAILED", "reason": "decoded FLAC differs from the WAV"}
    row |= {"wav_sha256": sha256(wav)}
    os.replace(tmp, flac)
    return row | {"status": "converted", "flac": flac, "flac_bytes": os.path.getsize(flac), "flac_sha256": sha256(flac)}


def main(argv: list[str]) -> int:
    if not argv or argv[0].startswith("-"):
        print(__doc__, file=sys.stderr); return 2
    gen, remove = os.path.realpath(argv[0]), "--remove-wav" in argv[1:]
    rt = os.path.realpath(os.environ["UPB_RUNTIME"])
    if not gen.startswith(rt + os.sep) or gen.count(os.sep) < rt.count(os.sep) + 2:
        print("refused: not a generation directory under the standalone runtime root", file=sys.stderr); return 3
    out = os.path.join(gen, "flac_manifest.json")
    if os.path.exists(out):
        print(f"{out} exists: this directory was already converted", file=sys.stderr); return 6
    wavs = []
    for d, dirs, files in os.walk(gen):
        dirs[:] = sorted(x for x in dirs if not os.path.islink(os.path.join(d, x)))
        wavs += [os.path.join(d, f) for f in sorted(files) if f.lower().endswith(".wav") and not os.path.islink(os.path.join(d, f))]
    rows = [convert(w) for w in wavs]
    failed = [r for r in rows if r["status"] == "FAILED"]
    conv = [r for r in rows if r["status"] == "converted"]
    rep = {"schema": "upb-flac-retention/1", "status": "FAILED" if failed else "COMPLETE", "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "files": len(rows), "converted": len(conv), "not_converted": sum(r["status"] == "not_converted" for r in rows), "failed": len(failed),
           "wav_bytes": sum(r["wav_bytes"] for r in conv), "flac_bytes": sum(r["flac_bytes"] for r in conv), "wav_removed": False, "rows": rows}
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(out + ".tmp", out)
    if remove and not failed:
        for r in conv:
            os.remove(r["wav"])
        rep["wav_removed"] = True
        with open(out + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
        os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}))
    return 4 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

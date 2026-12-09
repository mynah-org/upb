#!/usr/bin/env python3
"""Build the Arabic donor candidate pool (CPU): CV17-ar (CC0) train / validation / test + FLEURS ar_eg (CC-BY-4.0).

Audio: CV mp3 bytes from the fixie-ai/common_voice_17_0 parquets (revision 34f78a4) decoded at the NATIVE sample
rate, mono PCM16 -> OUT/wav/cv17/<name>.wav (existing ar_a1 wavs are 16 kHz only, so they are not reused for CV).
FLEURS ar_eg is 16 kHz at the source: the existing ar_a1 / ar_a2 wavs are referenced read-only, never copied.
Labels: ar_g2p.sentence(raw sentence) (MSA reading); rows whose text the G2P rejects are counted, not kept.
Per-word ipa_flags are re-checked against stit.ctc_tail.expected_phones; a mismatch -> flags_mismatch (row kept,
flags dropped, counted).

Output: OUT/pool_all.jsonl (every built row, Kabyle manifest fields + extra: vowels, n_vowel_guess, gender, accent,
split, sha1 of the audio bytes) and OUT/build_stats.json.
usage: ar_build.py OUT_DIR [--workers 5]
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HOME / "stit-integration/src")]
import ar_g2p as G  # noqa: E402

RAW = HOME / "disk/ft-audio/ar_donor_20261204/raw/cv17_ar"
OLD = {"train": sorted(glob.glob(str(HOME / "ft/data/ar_a0/cv_ar_train_*.parquet"))),
       "test": [str(HOME / "ft/data/ar_a1/cv_ar_test_0.parquet")]}
MAX_S, MIN_S = 20.0, 1.0


def shards():
    out = [("train", p) for p in OLD["train"]] + [("test", p) for p in OLD["test"]]
    out += [("test", p) for p in sorted(glob.glob(str(RAW / "test-*.parquet")))]
    out += [("validation", p) for p in sorted(glob.glob(str(RAW / "validation-*.parquet")))]
    return out


def check_flags(ipa, flags):
    from stit.ctc_tail import expected_phones
    for w, f in zip(ipa.split(), flags):
        if len(expected_phones(w)) != len(f):
            return False
    return True


def do_shard(args):
    split, path, out = args
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    wdir = Path(out) / "wav" / "cv17"
    wdir.mkdir(parents=True, exist_ok=True)
    st = collections.Counter()
    rows = []
    t = pq.read_table(path, columns=["client_id", "path", "audio", "sentence", "gender", "accent", "age"])
    for r in t.to_pylist():
        st["seen"] += 1
        g = G.sentence(r["sentence"] or "")
        if g is None:
            st["g2p_rejected"] += 1
            continue
        b = r["audio"]["bytes"]
        try:
            x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
        except Exception:
            st["decode_error"] += 1
            continue
        x = x.mean(1)
        dur = len(x) / sr
        if not MIN_S <= dur <= MAX_S:
            st["duration_out"] += 1
            continue
        name = Path(r["path"] or r["audio"]["path"]).stem
        wp = wdir / f"{name}.wav"
        if not wp.exists():
            sf.write(str(wp), np.clip(x, -1, 1), sr, subtype="PCM_16")
        ok = check_flags(g["ipa"], g["ipa_flags"])
        st["flags_mismatch"] += not ok
        rows.append({"filename": name, "audio": str(wp), "ipa": g["ipa"], "language": "ar",
                     "speaker": "ar-" + hashlib.sha1((r["client_id"] or "").encode()).hexdigest()[:12],
                     "duration": round(dur, 3), "text": r["sentence"], "ipa_g2p": g["ipa"],
                     "spelling": " ".join(g["words"]), "ipa_flags": g["ipa_flags"] if ok else None,
                     "sample_rate": sr, "source": f"cv17-{split}", "vowels": g["vowels"],
                     "n_vowel_guess": g["n_vowel_guess"], "gender": r["gender"] or "", "accent": r["accent"] or "",
                     "audio_sha1": hashlib.sha1(b).hexdigest()})
        st["kept"] += 1
    return split, path, rows, st


def fleurs_rows():
    """FLEURS ar_eg: train / dev (ar_a1 wavs, 16 kHz) and test (ar_a2 eval wavs), raw transcription from the tsvs."""
    import soundfile as sf
    st = collections.Counter()
    rows = []
    src = [("train", HOME / "ft/data/ar_a1/fleurs_ar_eg_train.tsv", HOME / "ft/audio/ar_a1/fleurs", "train_"),
           ("dev", HOME / "ft/data/ar_a1/fleurs_ar_eg_dev.tsv", HOME / "ft/audio/ar_a1/fleurs", "dev_")]
    for split, tsv, adir, pre in src:
        for line in open(tsv, encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) < 7:
                continue
            st[f"{split}_seen"] += 1
            wp = adir / f"{pre}{c[1]}"
            if not wp.exists():
                st[f"{split}_audio_absent"] += 1
                continue
            g = G.sentence(c[2])
            if g is None:
                st[f"{split}_g2p_rejected"] += 1
                continue
            info = sf.info(str(wp))
            ok = check_flags(g["ipa"], g["ipa_flags"])
            rows.append({"filename": f"fleurs_ar_eg_{split}_{Path(c[1]).stem}", "audio": str(wp), "ipa": g["ipa"],
                         "language": "ar", "speaker": "unknown-fleurs", "duration": round(info.duration, 3),
                         "text": c[2], "ipa_g2p": g["ipa"], "spelling": " ".join(g["words"]),
                         "ipa_flags": g["ipa_flags"] if ok else None, "sample_rate": info.samplerate,
                         "source": f"fleurs-ar_eg-{split}", "vowels": g["vowels"], "n_vowel_guess": g["n_vowel_guess"],
                         "gender": c[6] if len(c) > 6 else "", "accent": "Egypt (FLEURS ar_eg locale)",
                         "fleurs_sentence_id": c[0]})
            st[f"{split}_kept"] += 1
    return rows, st


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    allrows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for split, path, rows, st in ex.map(do_shard, [(s, p, str(a.out)) for s, p in shards()]):
            stats[Path(path).name + ":" + split] = dict(st)
            allrows += rows
            print(split, Path(path).name, dict(st), flush=True)
    fr, fst = fleurs_rows()
    stats["fleurs"] = dict(fst)
    allrows += fr
    with open(a.out / "pool_all.jsonl", "w", encoding="utf-8") as f:
        for r in allrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (a.out / "build_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print("AR_BUILD_DONE", len(allrows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build a target-end-trimmed copy of a UPB training manifest (H1 screen,
SUPERVISED_TRACK sec.67): the sec.44 manifest-route builder with two
preregistered changes, both receipted —

  1. Estimator: STIT ``speech_bounds.measure_file`` (level-independent
     bounds; ``speech_end_s_est``) instead of the sec.44 ``stit.audio``
     energy mask. The Phase-0 census (reviews/20261222_neon_h1/) measured
     the estimators disagreeing on the replay pool (median end delta
     -0.02 s but 33% of trim decisions flip) while agreeing on the
     already-trimmed Arabic donor (median +0.02 s, 3.6% flips). The
     estimator is part of the H1 treatment definition, not a detail.
  2. Energy guard: a row that would be trimmed stays VERBATIM when the
     removed tail is not near-silence — tail RMS within
     ``--guard-db`` (default -20 dB) of the speech-segment RMS. The
     census found 31% of would-trim replay tails and 10% of donor tails
     above that line; those rows keep their full audio and are counted
     separately, so the trim only ever removes measured silence.

Rule (per unique source audio, duplicates share the decision):
    end   = speech_bounds speech_end_s_est (None -> verbatim_no_speech)
    trail = exact_file_seconds - end
    trim  iff trail - pad_s > min_saving_s (strict; defaults pad 0.24,
            min-saving 0.10, so trail > 0.34 s) AND the energy guard
            passes; cut at end + pad_s with a --fade-ms (default 25 ms)
            raised-cosine fade-out on the kept tail.
    verbatim otherwise (source path/duration kept, prompt_audio untouched).

Outputs mirror experiments/r9/build_trim_manifests.py: new manifest
(same rows/order, only audio/duration changed on trimmed rows), new
PCM_16 FLACs for trimmed uniques, JSON receipt with per-row source/
target sha256, actions, trail stats and per-language seconds before/
after. Sources are never modified. Worker CPU only via $STAGE/cpu.sh.

Usage:
    $STAGE/cpu.sh build_trim_manifests_sb.py \\
        --input-manifest IN.jsonl --output-manifest OUT/replay_h1.jsonl \\
        --audio-dir OUT/audio --receipt OUT/replay_h1.receipt.json \\
        [--pad-s 0.24 --min-saving-s 0.10 --guard-db -20 --fade-ms 25] \\
        [--stit-src DIR] [--overwrite]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_trim_manifests import decide, trimmed_output_name  # noqa: E402


def tail_rel_db(tail_rms, speech_rms):
    """Removed-tail level relative to speech level, dB (None if undefined)."""
    if tail_rms is None or speech_rms is None or tail_rms <= 0 or speech_rms <= 0:
        return None
    return 20.0 * math.log10(tail_rms / speech_rms)


def guard_verbatim(rel_db, guard_db):
    """True when the tail is too loud to cut (unknown level -> verbatim)."""
    return rel_db is None or rel_db > guard_db


def apply_fade_out(data_int16, sr, fade_ms):
    """Raised-cosine fade-out over the last fade_ms of an int16 (n, C) array.
    Returns a new float64-scaled int16 array; fade_ms <= 0 is the identity."""
    if fade_ms <= 0 or len(data_int16) == 0:
        return data_int16
    n_fade = min(len(data_int16), int(round(fade_ms * sr / 1000.0)))
    if n_fade <= 1:
        return data_int16
    out = data_int16.astype("float64")
    ramp = 0.5 * (1.0 + np_cos(n_fade))
    out[-n_fade:] *= ramp[:, None]
    return out.round().clip(-32768, 32767).astype("int16")


def np_cos(n):
    import numpy as np
    return np.cos(np.linspace(0.0, math.pi, n))


def rms_of(segment):
    import numpy as np
    if segment is None or len(segment) == 0:
        return None
    x = segment.astype("float64")
    return float((x ** 2).mean() ** 0.5)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(args):
    input_manifest = os.path.abspath(args.input_manifest)
    output_manifest = os.path.abspath(args.output_manifest)
    audio_dir = os.path.abspath(args.audio_dir)
    receipt_path = os.path.abspath(args.receipt)
    if output_manifest == input_manifest:
        raise SystemExit("refused: output manifest is the input manifest")
    for p in (output_manifest, receipt_path):
        if os.path.exists(p) and not args.overwrite:
            raise SystemExit("refused: %s exists (pass --overwrite to rebuild)" % p)

    sys.path.insert(0, args.stit_src)
    import soundfile as sf  # noqa: E402
    from stit.speech_bounds import measure_file  # noqa: E402

    with open(input_manifest, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise SystemExit("refused: input manifest has no rows")
    for i, r in enumerate(rows):
        if "audio" not in r or "language" not in r:
            raise SystemExit("refused: row %d lacks audio/language" % i)

    by_audio = {}
    name_owner = {}
    for r in rows:
        src = r["audio"]
        if src in by_audio:
            continue
        if not os.path.exists(src):
            raise SystemExit("refused: source audio missing: %s" % src)
        info = sf.info(src)
        total_s = info.frames / info.samplerate if info.samplerate else 0.0
        prof = measure_file(src)
        dec = decide(total_s, prof.get("speech_end_s_est"),
                     pad_s=args.pad_s, min_saving_s=args.min_saving_s)
        entry = {"decision": dec, "samplerate": int(info.samplerate),
                 "frames": int(info.frames), "channels": int(info.channels),
                 "source_sha256": sha256_file(src), "tail_rel_db": None}
        if dec["action"] == "trim":
            # energy guard on the would-be removed tail
            data, sr = sf.read(src, dtype="float32", always_2d=True)
            if sr != entry["samplerate"]:
                raise SystemExit("refused: samplerate changed reading %s" % src)
            cut = dec["cut_s"]
            i0 = int(round(cut * sr))
            j0 = int(round((prof.get("speech_start_s_est") or 0.0) * sr))
            j1 = int(round(float(prof["speech_end_s_est"]) * sr))
            rel = tail_rel_db(rms_of(data[i0:]), rms_of(data[j0:j1]))
            entry["tail_rel_db"] = None if rel is None else round(rel, 3)
            if guard_verbatim(rel, args.guard_db):
                dec["action"] = "verbatim_energy_guard"
                dec["cut_s"] = None
            else:
                name = trimmed_output_name(r["language"], src)
                if name in name_owner and name_owner[name] != src:
                    raise SystemExit(
                        "refused: output name collision: %s for both %s and %s"
                        % (name, name_owner[name], src))
                name_owner[name] = src
                entry["output_name"] = name
                entry["target_audio"] = os.path.join(audio_dir, name)
        by_audio[src] = entry

    os.makedirs(audio_dir, exist_ok=True)
    for src, e in by_audio.items():
        if e["decision"]["action"] != "trim":
            continue
        tgt = e["target_audio"]
        if os.path.exists(tgt) and not args.overwrite:
            raise SystemExit("refused: %s exists (pass --overwrite)" % tgt)
        data, sr = sf.read(src, dtype="int16", always_2d=True)
        if sr != e["samplerate"]:
            raise SystemExit("refused: samplerate changed reading %s" % src)
        cut_samples = int(round(e["decision"]["cut_s"] * sr))
        if not (0 < cut_samples < len(data)):
            raise SystemExit("refused: cut %d samples outside %s (%d frames)"
                             % (cut_samples, src, len(data)))
        kept = apply_fade_out(data[:cut_samples], sr, args.fade_ms)
        tmp = tgt + ".tmp"
        sf.write(tmp, kept, sr, format="FLAC", subtype="PCM_16")
        os.replace(tmp, tgt)
        oinfo = sf.info(tgt)
        if int(oinfo.frames) != cut_samples:
            raise SystemExit("refused: written %s has %d frames, expected %d"
                             % (tgt, oinfo.frames, cut_samples))
        e["target_sha256"] = sha256_file(tgt)
        e["target_frames"] = int(oinfo.frames)
        e["target_duration_field"] = round(oinfo.frames / oinfo.samplerate, 2)

    out_rows = []
    per_lang = {}
    for r in rows:
        e = by_audio[r["audio"]]
        dec = e["decision"]
        lang = str(r["language"])
        st = per_lang.setdefault(lang, {"rows": 0, "seconds_before": 0.0,
                                        "seconds_after": 0.0})
        st["rows"] += 1
        st["seconds_before"] += float(r.get("duration") or 0.0)
        nr = dict(r)
        if dec["action"] == "trim":
            nr["audio"] = e["target_audio"]
            nr["duration"] = e["target_duration_field"]
        st["seconds_after"] += float(nr.get("duration") or 0.0)
        out_rows.append(nr)

    os.makedirs(os.path.dirname(output_manifest), exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as f:
        for nr in out_rows:
            f.write(json.dumps(nr, ensure_ascii=False) + "\n")

    receipt_rows = []
    for src, e in by_audio.items():
        dec = e["decision"]
        receipt_rows.append({
            "audio": src, "action": dec["action"],
            "trail_s": dec.get("trail_s"), "cut_s": dec.get("cut_s"),
            "saving_s": dec.get("saving_s"), "tail_rel_db": e["tail_rel_db"],
            "source_sha256": e["source_sha256"],
            "target_audio": e.get("target_audio"),
            "target_sha256": e.get("target_sha256"),
        })
    counts = {}
    for rr in receipt_rows:
        counts[rr["action"]] = counts.get(rr["action"], 0) + 1
    receipt = {
        "schema": "upb-trim-sb/1",
        "estimator": "stit.speech_bounds.measure_file (speech_end_s_est)",
        "stit_src": args.stit_src,
        "pad_s": args.pad_s, "min_saving_s": args.min_saving_s,
        "guard_db": args.guard_db, "fade_ms": args.fade_ms,
        "input_manifest": input_manifest,
        "input_manifest_sha256": sha256_file(input_manifest),
        "output_manifest_sha256": sha256_file(output_manifest),
        "n_rows": len(rows), "n_unique_audio": len(by_audio),
        "action_counts_unique_audio": counts,
        "per_language": {k: {**v,
                             "seconds_before": round(v["seconds_before"], 3),
                             "seconds_after": round(v["seconds_after"], 3),
                             "saved_s": round(v["seconds_before"]
                                              - v["seconds_after"], 3)}
                         for k, v in sorted(per_lang.items())},
        "rows": receipt_rows,
    }
    with open(receipt_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(json.dumps({"output_manifest": output_manifest,
                      "n_rows": len(rows), "counts": counts}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input-manifest", required=True)
    ap.add_argument("--output-manifest", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--pad-s", type=float, default=0.24)
    ap.add_argument("--min-saving-s", type=float, default=0.10)
    ap.add_argument("--guard-db", type=float, default=-20.0)
    ap.add_argument("--fade-ms", type=float, default=25.0)
    ap.add_argument("--stit-src",
                    default=os.path.expanduser("~/upb-runtime/stit/8b9631f/src"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    sys.exit(main())

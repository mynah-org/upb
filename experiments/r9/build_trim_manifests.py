#!/usr/bin/env python3
"""Build a target-end-trimmed copy of a UPB training manifest (SUPERVISED_TRACK sec44).

Rule (the rule the night-5 TRIM build actually applied, reproduced exactly on
both surviving precedent manifests -- frtrim_dose 489/489 cuts and pooltrim
1925/1925 cuts, zero classification mismatches on 3722 rows):

    end     = stit.audio.analyze(path)["speech_end_est"]   (20 ms frames,
              a frame counts as speech when its RMS is within 35 dB of the
              loudest frame; end = (last speech frame + 1) * 0.02 s)
    trail   = exact_file_seconds - end       (frames / samplerate, not the
              frame-truncated analysed length)
    trim    iff  trail - pad_s  >  min_saving_s        (strict)
    cut at  end + pad_s  (pad_s = 0.15, min_saving_s = 0.10 by default, so
              the effective trail threshold is > 0.25 s)
    verbatim otherwise: the row keeps its source audio path and duration;
              no file is written.  Rows with no speech found are verbatim
              and counted separately in the receipt.

Note on sec44's shorthand "rows with trail < 0.1 s verbatim": read literally
as trail < 0.1 that does NOT reproduce the TRIM arm's training data.  The
measured precedent is the saving beyond the +0.15 s pad: a row is trimmed
only when at least 0.10 s is actually removed, e.g. trail = 0.25 s exactly
(saving exactly 0.10 s) stays verbatim in both precedent builds.  This
builder exposes both numbers (--pad-s / --min-saving-s) so the literal form
can be selected explicitly; the default is the measured TRIM treatment.

Estimator limits (stated, not hidden): stit.audio's energy mask counts any
frame within 35 dB of the loudest as speech, so on noisy recordings silence
is UNDER-estimated (noise above the floor extends the end), while breathy or
very quiet word endings below the floor count as silence (the end can be
early; the +0.15 s pad is the mitigation).  This is the energy estimator
``stit.audio.analyze``, not the level-independent ``stit.speech_bounds``
measure (the two disagree: on frtrim_dose sources speech_bounds ends a
median 0.02 s later and would classify 182 verbatim rows as trimmable).
Timing estimates at the 0.10-0.30 s scale are provisional (M1/boundary-gap
classes B0/B1; B2 >= 0.30 s usable) -- the 0.25 s decision edge sits in that
provisional band, which is why this builder mirrors the precedent estimator
exactly instead of substituting a "better" one for a matched screen.

Outputs: a new manifest (same rows, same order, all fields preserved except
``audio``/``duration`` on trimmed rows -- ``prompt_audio`` is never touched),
new FLAC (PCM_16) files for trimmed rows only, and a JSON receipt carrying
the source manifest sha256, the rule parameters, trail statistics and
per-row source/target sha256.  Source manifests and audio are never
modified.  Duplicate source rows (same audio) share one trimmed file and
one measurement; the output rows are NOT deduplicated.

Usage (worker, CPU only via the staging cpu.sh wrapper):
    $STAGE/cpu.sh build_trim_manifests.py \
        --input-manifest /path/in.jsonl \
        --output-manifest /path/out/replay_trim.jsonl \
        --audio-dir /path/out/audio \
        --receipt /path/out/replay_trim.receipt.json \
        [--language es --source "..." --licence "CC BY 4.0" \
         --licence-status RECORDED --dev-manifest /path/dev.jsonl] \
        [--pad-s 0.15 --min-saving-s 0.10] [--stit-src DIR] [--overwrite]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

EPS = 1e-9


# --- pure rule logic (no STIT / audio imports; unit-tested synthetically) ---

def decide(total_s, speech_end_s, pad_s=0.15, min_saving_s=0.10):
    """Trim decision for one file from exact total and estimated speech end.

    Returns a dict: action in {"trim", "verbatim", "verbatim_no_speech"},
    trail_s, cut_s (None unless trimming), saving_s.
    Trim iff the cut point end+pad leaves strictly more than min_saving_s
    seconds behind (saving = total - cut, compared after rounding to 1e-9
    so an exact 0.10 s saving is verbatim regardless of float noise), and
    the cut point is inside the file.
    """
    if speech_end_s is None:
        return {"action": "verbatim_no_speech", "trail_s": None,
                "cut_s": None, "saving_s": None, "speech_end_s": None,
                "total_s": float(total_s)}
    end = float(speech_end_s)
    total = float(total_s)
    trail = total - end
    cut = end + float(pad_s)
    saving = total - cut
    if cut < total and round(saving, 9) > float(min_saving_s):
        action = "trim"
    else:
        action = "verbatim"
    return {"action": action, "trail_s": round(trail, 9),
            "cut_s": round(cut, 9) if action == "trim" else None,
            "saving_s": round(saving, 9), "speech_end_s": end,
            "total_s": total}


_BAD_NAME = re.compile(r"[^A-Za-z0-9_.\-]")


def trimmed_output_name(language, source_audio):
    """Precedent file name for a trimmed copy: {language}__{stem}.flac."""
    stem = os.path.splitext(os.path.basename(str(source_audio)))[0]
    stem = _BAD_NAME.sub("_", stem)
    lang = _BAD_NAME.sub("_", str(language))
    return "%s__%s.flac" % (lang, stem)


def transform_row(row, decision, target_audio=None, target_duration=None):
    """Return a new row dict: trimmed rows point at the new audio/duration,
    every other field (including prompt_audio) is preserved verbatim."""
    out = dict(row)
    if decision["action"] == "trim":
        if target_audio is None:
            raise ValueError("trim decision requires target_audio")
        out["audio"] = target_audio
        if target_duration is not None:
            out["duration"] = target_duration
    return out


def percentile(sorted_vals, q):
    """Linear-interpolation percentile of an already-sorted sequence."""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def trail_stats(values):
    vals = sorted(values)
    return {"n": len(vals),
            "min_s": round(vals[0], 6) if vals else None,
            "median_s": round(percentile(vals, 0.5), 6) if vals else None,
            "p90_s": round(percentile(vals, 0.9), 6) if vals else None,
            "max_s": round(vals[-1], 6) if vals else None}


# --- worker-side I/O (STIT + soundfile imported lazily, only in main) -------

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
    if os.path.abspath(receipt_path) == input_manifest:
        raise SystemExit("refused: receipt would overwrite the input manifest")
    for p in (output_manifest, receipt_path):
        if os.path.exists(p) and not args.overwrite:
            raise SystemExit("refused: %s exists (pass --overwrite to rebuild)" % p)

    sys.path.insert(0, args.stit_src)
    import soundfile as sf  # noqa: E402
    from stit.audio import analyze  # noqa: E402

    with open(input_manifest, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise SystemExit("refused: input manifest has no rows")
    for i, r in enumerate(rows):
        if "audio" not in r or "language" not in r:
            raise SystemExit("refused: row %d lacks audio/language" % i)

    # Per-unique-source measurement + decision (duplicates share both).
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
        prof = analyze(src)
        dec = decide(total_s, prof.get("speech_end_est"),
                     pad_s=args.pad_s, min_saving_s=args.min_saving_s)
        entry = {"decision": dec, "samplerate": int(info.samplerate),
                 "frames": int(info.frames), "channels": int(info.channels),
                 "source_sha256": sha256_file(src)}
        if dec["action"] == "trim":
            name = trimmed_output_name(r["language"], src)
            if name in name_owner and name_owner[name] != src:
                raise SystemExit(
                    "refused: output name collision: %s for both %s and %s"
                    % (name, name_owner[name], src))
            name_owner[name] = src
            entry["output_name"] = name
            entry["target_audio"] = os.path.join(audio_dir, name)
        by_audio[src] = entry

    # Write trimmed audio once per unique source (exact sample slice, PCM_16 FLAC).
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
        tmp = tgt + ".tmp"
        sf.write(tmp, data[:cut_samples], sr, format="FLAC", subtype="PCM_16")
        os.replace(tmp, tgt)
        oinfo = sf.info(tgt)
        if int(oinfo.frames) != cut_samples:
            raise SystemExit("refused: written %s has %d frames, expected %d"
                             % (tgt, oinfo.frames, cut_samples))
        e["target_sha256"] = sha256_file(tgt)
        e["target_frames"] = int(oinfo.frames)
        e["target_duration_field"] = round(oinfo.frames / oinfo.samplerate, 2)

    # Output manifest rows + per-row receipt entries.
    out_rows = []
    per_row = []
    trails, trails_trim, trails_verb = [], [], []
    dur_before = dur_after = 0.0
    n_trim = n_verb = n_nospeech = 0
    lang_counts = {}
    for i, r in enumerate(rows):
        e = by_audio[r["audio"]]
        dec = e["decision"]
        exact_before = e["frames"] / e["samplerate"]
        if dec["action"] == "trim":
            out = transform_row(r, dec, target_audio=e["target_audio"],
                                target_duration=e["target_duration_field"])
            exact_after = e["target_frames"] / e["samplerate"]
            n_trim += 1
            target_hash = e["target_sha256"]
            if dec["trail_s"] is not None:
                trails_trim.append(dec["trail_s"])
        else:
            out = transform_row(r, dec)
            exact_after = exact_before
            target_hash = e["source_sha256"]
            if dec["action"] == "verbatim_no_speech":
                n_nospeech += 1
            else:
                n_verb += 1
            if dec["trail_s"] is not None:
                trails_verb.append(dec["trail_s"])
        if dec["trail_s"] is not None:
            trails.append(dec["trail_s"])
        out_rows.append(out)
        lang_counts[r["language"]] = lang_counts.get(r["language"], 0) + 1
        dur_before += exact_before
        dur_after += exact_after
        per_row.append({
            "row": i,
            "filename": r.get("filename"),
            "language": r["language"],
            "source_audio": r["audio"],
            "source_sha256": e["source_sha256"],
            "source_seconds_exact": round(exact_before, 6),
            "speech_end_est_s": dec["speech_end_s"],
            "trail_s_exact": dec["trail_s"],
            "action": dec["action"],
            "cut_s": dec["cut_s"],
            "target_audio": out["audio"],
            "target_sha256": target_hash,
            "target_seconds_exact": round(exact_after, 6),
        })

    os.makedirs(os.path.dirname(output_manifest), exist_ok=True)
    tmp_man = output_manifest + ".tmp"
    with open(tmp_man, "w", encoding="utf-8", newline="\n") as f:
        for out in out_rows:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    os.replace(tmp_man, output_manifest)
    manifest_sha = sha256_file(output_manifest)
    source_sha = sha256_file(input_manifest)

    receipt = {
        "manifest_sha256": manifest_sha,
        "source_manifest": input_manifest,
        "source_manifest_sha256": source_sha,
        "source": args.source or ("rows of %s with trailing silence trimmed "
                                  "per the rule below" % input_manifest),
        "rule": {
            "estimator": "stit.audio.analyze (speech_end_est)",
            "stit_src": os.path.abspath(args.stit_src),
            "stit_speech_bounds_measure_used": False,
            "frame_s": 0.02,
            "floor_db_rel_loudest_frame": 35.0,
            "pad_s": args.pad_s,
            "min_saving_s": args.min_saving_s,
            "decision": "trim iff (exact_total_s - speech_end_est_s) - pad_s "
                        "> min_saving_s (strict); cut at speech_end_est_s + pad_s; "
                        "no-speech rows verbatim and counted separately",
            "precedent": "night-5 sec44 builds (frtrim_dose + pooltrim) "
                         "reproduced exactly: estimator, cuts, strict >0.10s saving",
        },
        "rows": len(rows),
        "unique_source_audio": len(by_audio),
        "trimmed_rows": n_trim,
        "trimmed_unique_files": sum(1 for e in by_audio.values()
                                     if e["decision"]["action"] == "trim"),
        "verbatim_rows": n_verb,
        "verbatim_no_speech_rows": n_nospeech,
        "languages": dict(sorted(lang_counts.items())),
        "duration_seconds_exact_before_sum_per_row": round(dur_before, 6),
        "duration_seconds_exact_after_sum_per_row": round(dur_after, 6),
        "trail_s_exact": trail_stats(trails),
        "trail_s_exact_trimmed_rows": trail_stats(trails_trim),
        "trail_s_exact_verbatim_rows": trail_stats(trails_verb),
        "built_by": "experiments/r9/build_trim_manifests.py",
        "builder_sha256": sha256_file(os.path.abspath(__file__)),
        "per_row": per_row,
    }
    if args.language:
        receipt["language"] = args.language
    if args.licence:
        receipt["licence"] = args.licence
    if args.licence_status:
        receipt["licence_status"] = args.licence_status
    if args.dev_manifest:
        receipt["dev_manifest"] = os.path.abspath(args.dev_manifest)
        receipt["dev_manifest_sha256"] = sha256_file(os.path.abspath(args.dev_manifest))
        receipt["dev_manifest_handling"] = (
            args.dev_handling or "reused untrimmed as named (not trimmed, not copied)")
    if args.note:
        receipt["note"] = args.note
    os.makedirs(os.path.dirname(receipt_path), exist_ok=True)
    tmp_rec = receipt_path + ".tmp"
    with open(tmp_rec, "w", encoding="utf-8", newline="\n") as f:
        json.dump(receipt, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp_rec, receipt_path)
    print(json.dumps({
        "output_manifest": output_manifest,
        "manifest_sha256": manifest_sha,
        "rows": len(rows), "trimmed_rows": n_trim,
        "verbatim_rows": n_verb, "verbatim_no_speech_rows": n_nospeech,
        "duration_seconds_exact_before_sum_per_row": round(dur_before, 6),
        "duration_seconds_exact_after_sum_per_row": round(dur_after, 6),
        "receipt": receipt_path,
        "receipt_sha256": sha256_file(receipt_path),
    }, indent=1, ensure_ascii=False))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Build a sec44 target-end-trimmed manifest copy (see module docstring).")
    p.add_argument("--input-manifest", required=True)
    p.add_argument("--output-manifest", required=True)
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--stit-src", default="/home/gabriele/upb-runtime/stit/current/src")
    p.add_argument("--pad-s", type=float, default=0.15)
    p.add_argument("--min-saving-s", type=float, default=0.10,
                   help="trim only when more than this many seconds are removed "
                        "beyond the pad (precedent default 0.10)")
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacing outputs previously written by this builder")
    p.add_argument("--language", default=None, help="receipt language (donor receipts)")
    p.add_argument("--source", default=None, help="receipt source text")
    p.add_argument("--licence", default=None)
    p.add_argument("--licence-status", default=None)
    p.add_argument("--dev-manifest", default=None,
                   help="dev manifest named in the receipt (hashed, never trimmed/copied)")
    p.add_argument("--dev-handling", default=None, help="receipt text for dev handling")
    p.add_argument("--note", default=None)
    args = p.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""E-A trailing-silence census of TRAINING targets (CPU only, worker via cpu.sh).

Samples N rows deterministically (random.Random(seed).sample over file order)
from one manifest, measures each target audio file with
stit.speech_bounds.measure_file at the worker-pinned STITpin, and writes a
JSON with per-row measurements + summary statistics.

Word-end alignment (optional): if a row carries `words` (frag-donor rows) or
an external words manifest is given (--words-manifest, keyed by the row's
audio path), word_trail_s = measured_total_s - words[-1].end (last word with
a non-None end; punctuation-only trailing words are NOT skipped here --
that rule belongs to a future trim, it is not applied to the census).

Definitions (quoted verbatim from stit.speech_bounds/0 docstring):
"A frame is a speech candidate when e > max(noise + noise_margin_db,
peak - rel_range_db)" on 20 ms frames, peak=p99, noise=p10 of frame RMS
dBFS, span = first..last run of >=2 candidate frames. trail_s_est =
total_s - speech_end_s_est. These are energy ESTIMATES, not VAD.
Percentiles below are numpy linear-interpolation percentiles.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path


def pct(values, q):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return round(float(vals[0]), 3)
    pos = q / 100.0 * (len(vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return round(float(vals[lo] * (1 - frac) + vals[hi] * frac), 3)


def summarize(rows):
    trails = [r["trail_s_est"] for r in rows if r.get("trail_s_est") is not None]
    leads = [r["lead_s_est"] for r in rows if r.get("lead_s_est") is not None]
    durs = [r["total_s"] for r in rows if r.get("total_s") is not None]
    wt = [r["word_trail_s"] for r in rows if r.get("word_trail_s") is not None]
    n = len(rows)
    def frac(vals, thr):
        return round(sum(1 for v in vals if v > thr) / len(vals), 4) if vals else None
    return {
        "n_rows": n,
        "n_ok": len(trails),
        "n_speech_found": sum(1 for r in rows if r.get("speech_found")),
        "duration_median_s": pct(durs, 50),
        "duration_p90_s": pct(durs, 90),
        "trail_median_s": pct(trails, 50),
        "trail_p90_s": pct(trails, 90),
        "trail_mean_s": round(sum(trails) / len(trails), 3) if trails else None,
        "frac_trail_gt_0.3s": frac(trails, 0.3),
        "frac_trail_gt_1.0s": frac(trails, 1.0),
        "lead_median_s": pct(leads, 50),
        "lead_p90_s": pct(leads, 90),
        "frac_lead_gt_0.3s": frac(leads, 0.3),
        "frac_lead_gt_1.0s": frac(leads, 1.0),
        "word_trail_n": len(wt),
        "word_trail_median_s": pct(wt, 50),
        "word_trail_p90_s": pct(wt, 90),
        "frac_word_trail_gt_0.3s": frac(wt, 0.3),
        "frac_word_trail_gt_1.0s": frac(wt, 1.0),
    }


def last_word_end(words):
    for w in reversed(words or []):
        if w.get("end") is not None:
            return float(w["end"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words-manifest", default=None,
                    help="jsonl with path/audio + words, joined by audio path")
    ap.add_argument("--stit-src", default="/home/gabriele/upb-runtime/stit/current/src")
    args = ap.parse_args()

    sys.path.insert(0, args.stit_src)
    import stit
    from stit.speech_bounds import measure_file

    manifest_path = Path(args.manifest)
    rows_all = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]
    sample = random.Random(args.seed).sample(rows_all, min(args.n, len(rows_all)))

    words_by_path = {}
    if args.words_manifest:
        for l in Path(args.words_manifest).read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            key = r.get("path") or r.get("audio")
            if key and r.get("words"):
                words_by_path[key] = r["words"]

    out_rows = []
    for r in sample:
        audio = r.get("audio") or r.get("path")
        rec = {"filename": r.get("filename"), "audio": audio,
               "language": r.get("language"), "duration_manifest_s": r.get("duration")}
        words = r.get("words") or words_by_path.get(audio)
        rec["words_source"] = "row" if r.get("words") else ("external" if words else None)
        lwe = last_word_end(words)
        rec["last_word_end_s"] = lwe
        rec["n_words"] = len(words) if words else 0
        try:
            m = measure_file(audio)
            rec.update(m)
            rec["status"] = "ok"
        except Exception as e:  # record, do not abort the census
            rec.update({k: None for k in
                        ("total_s", "speech_start_s_est", "speech_end_s_est",
                         "effective_speech_s_est", "lead_s_est", "trail_s_est",
                         "speech_found")})
            rec["status"] = f"ERROR {type(e).__name__}: {e}"
        if lwe is not None and rec.get("total_s") is not None:
            rec["word_trail_s"] = round(rec["total_s"] - lwe, 3)
        else:
            rec["word_trail_s"] = None
        out_rows.append(rec)

    payload = {
        "label": args.label,
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "manifest_n_rows": len(rows_all),
        "sample_n_requested": args.n,
        "seed": args.seed,
        "stit_file": str(getattr(stit, "__file__", None)),
        "words_manifest": args.words_manifest,
        "words_manifest_joined": sum(1 for r in out_rows if r["words_source"] == "external"),
        "summary": summarize(out_rows),
        "rows": out_rows,
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    print(json.dumps({"label": args.label, "summary": payload["summary"]}))


if __name__ == "__main__":
    main()

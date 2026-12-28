#!/usr/bin/env python3
"""Expressive/temporal fidelity proxies for UPB diagnostics pack rows (Mac CPU).

Per manifest row it measures the RAW audio (never loudness-normalised playback
copies) for roles reference / generated / prompt, plus the prompt's effective
[0, 5 s) window -- the only part the model hears (voice truncation verified at
hybrid/tts/phonemes/batch.py voice_latents(), export copy lines 211-232, and
the identical per-frame projection at upbn/train.py:211).

Every quantity below is a PROXY with an uncalibrated estimator (librosa pyin
for F0, fixed-threshold energy frames for spans/pauses). None is a calibrated
STIT verdict, none is a syllable rate (no local alignment exists), and no
emotion/tension/anger label is ever derived from these statistics. Missing
audio or insufficient voicing yields explicit nulls + a status string, never 0.

Usage (explicit paths):
  python3 reviews/20261228_cont/expressive/analyze_expressive.py \
      --manifest ~/Downloads/UPB_diagnostics_internal_20261227/manifest.json \
      --out reviews/20261228_cont/expressive/expressive_rows.json --all-langs-scope
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics

import numpy as np

SR = 16000
HOP = 256            # pyin hop at 16 kHz (16 ms)
WIN = 400            # energy frame window, 25 ms at 16 kHz
EHOP = 160           # energy hop, 10 ms at 16 kHz
PAUSE_MIN_S = 0.12   # matches the manifest diagnostics_internal convention
F0_MIN_VOICED = 10

DEFINITIONS = {
    "status": "ok | missing_file | unreadable | too_short | no_speech_found | insufficient_voiced_frames; missing is explicit null, never 0",
    "f0_proxy": "librosa.pyin fmin=50 fmax=400 Hz hop=256@16k, voiced frames only; median/p10/p25/p75/p90 Hz, IQR and p10-p90 range in semitones; UNCALIBRATED proxy, no emotion inference",
    "rms_dynamics_db_proxy": "p90-p10 of 25 ms frame RMS in dBFS (20*log10) over frames inside the energy speech span; invariant to constant gain, absolute level not interpreted",
    "speech_span_proxy": "first/last frame at or above max(p95(frame RMS dBFS)-20 dB, -60 dBFS); lead/trail are the in-file silences outside it; UNCALIBRATED energy proxy",
    "pauses_proxy": "inactive runs >=0.12 s strictly inside the speech span at the same threshold; placement = longest-pause centre as fraction of span; low-energy consonants can false-trigger",
    "articulation_rate_proxy_words_per_s": "word-token count of the known text / speech_span_s; NOT a syllable rate and not aligned; prompt [0,5s) window rate is null because word timings inside the window are unknown",
    "prompt_5s": "first 5.0 s of the RAW prompt file (mono 16 kHz) -- the exact window reaching Mimi/serving; prompt_full is measured only for contrast and is never heard by the model beyond 5 s",
    "audio_source": "manifest raw audio paths only; normalised playback copies excluded (constant gain would not change dynamics/range but raw is the honest source)",
    "stored_diagnostics": "manifest measures.diagnostics_internal copied verbatim (internal fallback estimators, NOT_STIT per QC_REPORT instrument field); used only for cross-check/scope recheck",
}


def semitone_ratio(hi: float, lo: float) -> float | None:
    if hi is None or lo is None or hi <= 0 or lo <= 0:
        return None
    return 12.0 * math.log2(hi / lo)


def pearson(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return {"r": None, "n_pairs": len(pairs), "reason": "insufficient_n_lt_3"}
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]
    mx, my = statistics.fmean(x), statistics.fmean(y)
    num = sum((a - mx) * (b - my) for a, b in pairs)
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    if den == 0:
        return {"r": None, "n_pairs": len(pairs), "reason": "zero_variance"}
    return {"r": round(num / den, 4), "n_pairs": len(pairs)}


def load_mono_16k(path: pathlib.Path):
    import librosa
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    return np.asarray(y, dtype=np.float64), SR


def frame_rms_db(y: np.ndarray):
    if len(y) < WIN:
        return np.empty(0), []
    starts = list(range(0, len(y) - WIN + 1, EHOP))
    rms = np.array([math.sqrt(float(np.mean(y[s:s + WIN] ** 2))) for s in starts])
    db = 20.0 * np.log10(rms + 1e-12)
    times = [s / SR for s in starts]
    return db, times


def span_and_pauses(db: np.ndarray, times):
    """Return (span, pauses) proxy dicts from frame RMS dB. Pure function (tested)."""
    out_span = {"speech_found": False, "lead_proxy_s": None, "trail_proxy_s": None,
                "speech_span_proxy_s": None, "span_start_proxy_s": None, "span_end_proxy_s": None,
                "threshold_dbfs_proxy": None}
    out_pauses = {"n_pauses_ge120ms_proxy": None, "pause_total_proxy_s": None,
                  "pause_max_proxy_s": None, "pause_median_proxy_s": None,
                  "longest_pause_centre_fraction_proxy": None, "longest_pause_start_s_proxy": None}
    if len(db) == 0 or float(np.max(db)) < -50.0:
        return out_span, out_pauses
    thr = max(float(np.percentile(db, 95)) - 20.0, -60.0)
    active = db >= thr
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return out_span, out_pauses
    first, last = int(idx[0]), int(idx[-1])
    win_s = WIN / SR
    hop_s = EHOP / SR
    span_start = times[first]
    span_end = times[last] + win_s
    out_span.update({
        "speech_found": True,
        "lead_proxy_s": round(span_start, 4),
        "trail_proxy_s": None,  # caller fills: file_duration_s - span_end_proxy_s
        "speech_span_proxy_s": round(span_end - span_start, 4),
        "span_start_proxy_s": round(span_start, 4),
        "span_end_proxy_s": round(span_end, 4),
        "threshold_dbfs_proxy": round(thr, 3),
        "_first": first, "_last": last,
    })
    # internal inactive runs >= PAUSE_MIN_S
    runs = []
    run_start = None
    for i in range(first, last + 1):
        if not active[i] and run_start is None:
            run_start = i
        elif active[i] and run_start is not None:
            runs.append((run_start, i - 1))
            run_start = None
    if run_start is not None:
        runs.append((run_start, last))
    pauses = []
    for a, b in runs:
        dur = (b - a + 1) * hop_s
        if dur >= PAUSE_MIN_S - 1e-9:
            pauses.append((a, b, dur))
    if pauses:
        a, b, dur = max(pauses, key=lambda t: t[2])
        centre = times[a] + dur / 2.0
        out_pauses.update({
            "n_pauses_ge120ms_proxy": len(pauses),
            "pause_total_proxy_s": round(sum(p[2] for p in pauses), 4),
            "pause_max_proxy_s": round(dur, 4),
            "pause_median_proxy_s": round(float(np.median([p[2] for p in pauses])), 4),
            "longest_pause_centre_fraction_proxy": round((centre - span_start) / max(span_end - span_start, 1e-9), 4),
            "longest_pause_start_s_proxy": round(times[a], 4),
        })
    else:
        out_pauses.update({"n_pauses_ge120ms_proxy": 0, "pause_total_proxy_s": 0.0,
                           "pause_max_proxy_s": 0.0, "pause_median_proxy_s": None,
                           "longest_pause_centre_fraction_proxy": None,
                           "longest_pause_start_s_proxy": None})
    return out_span, out_pauses


def f0_stats(y: np.ndarray):
    empty = {"n_voiced_frames": 0, "f0_median_hz_proxy": None, "f0_p10_hz_proxy": None,
             "f0_p25_hz_proxy": None, "f0_p75_hz_proxy": None, "f0_p90_hz_proxy": None,
             "f0_iqr_st_proxy": None, "f0_range_p10p90_st_proxy": None}
    if len(y) < SR // 2:
        return empty, "too_short"
    import librosa
    f0, voiced, _ = librosa.pyin(y, fmin=50.0, fmax=400.0, sr=SR, hop_length=HOP)
    if f0 is None:
        return empty, "insufficient_voiced_frames"
    f0a = np.asarray(f0, dtype=float)
    v = f0a[np.asarray(voiced, dtype=bool) & np.isfinite(f0a)]
    v = v[v > 0]
    if len(v) < F0_MIN_VOICED:
        empty["n_voiced_frames"] = int(len(v))
        return empty, "insufficient_voiced_frames"
    p10, p25, p75, p90 = (float(np.percentile(v, q)) for q in (10, 25, 75, 90))
    iqr_st = semitone_ratio(p75, p25)
    rng_st = semitone_ratio(p90, p10)
    return {
        "n_voiced_frames": int(len(v)),
        "f0_median_hz_proxy": round(float(np.median(v)), 2),
        "f0_p10_hz_proxy": round(p10, 2), "f0_p25_hz_proxy": round(p25, 2),
        "f0_p75_hz_proxy": round(p75, 2), "f0_p90_hz_proxy": round(p90, 2),
        "f0_iqr_st_proxy": round(iqr_st, 3) if iqr_st is not None else None,
        "f0_range_p10p90_st_proxy": round(rng_st, 3) if rng_st is not None else None,
    }, "ok"


def analyze_audio(path: pathlib.Path, *, n_words, window_s=None, window_words_known=True):
    """Measure one audio role. n_words=None -> articulation proxy stays explicit null."""
    rec = {"path": str(path), "exists": path.exists(), "status": "missing_file",
           "duration_s": None, "measured_duration_s": None,
           "articulation_rate_proxy_words_per_s": None,
           "articulation_rate_status": "missing_word_count" if n_words is None else "ok",
           "rms_dynamics_db_proxy": None, "rms_median_dbfs_in_span_proxy": None,
           "n_voiced_frames": None, "f0_median_hz_proxy": None, "f0_p10_hz_proxy": None,
           "f0_p25_hz_proxy": None, "f0_p75_hz_proxy": None, "f0_p90_hz_proxy": None,
           "f0_iqr_st_proxy": None, "f0_range_p10p90_st_proxy": None,
           "speech_found": None, "lead_proxy_s": None, "trail_proxy_s": None,
           "trailing_silence_proxy_s": None, "speech_span_proxy_s": None,
           "span_start_proxy_s": None, "span_end_proxy_s": None, "threshold_dbfs_proxy": None,
           "n_pauses_ge120ms_proxy": None, "pause_total_proxy_s": None, "pause_max_proxy_s": None,
           "pause_median_proxy_s": None, "longest_pause_centre_fraction_proxy": None,
           "longest_pause_start_s_proxy": None}
    if not path.exists():
        return rec
    try:
        y, _ = load_mono_16k(path)
    except Exception as exc:  # unreadable: explicit, never guessed
        rec["status"] = f"unreadable:{exc.__class__.__name__}"
        return rec
    rec["duration_s"] = round(len(y) / SR, 4)
    if window_s is not None:
        y = y[: int(window_s * SR)]
    rec["measured_duration_s"] = round(len(y) / SR, 4)
    if len(y) < WIN:
        rec["status"] = "too_short"
        return rec
    db, times = frame_rms_db(y)
    span, pauses = span_and_pauses(db, times)
    first, last = span.pop("_first", None), span.pop("_last", None)
    if span["speech_found"] and span["span_end_proxy_s"] is not None:
        span["trail_proxy_s"] = round(max(0.0, len(y) / SR - span["span_end_proxy_s"]), 4)
    rec.update(span)
    rec.update(pauses)
    rec["trailing_silence_proxy_s"] = rec["trail_proxy_s"]
    if first is not None and last is not None and last >= first:
        seg = db[first:last + 1]
        rec["rms_dynamics_db_proxy"] = round(float(np.percentile(seg, 90) - np.percentile(seg, 10)), 3)
        rec["rms_median_dbfs_in_span_proxy"] = round(float(np.median(seg)), 3)
    if rec["speech_span_proxy_s"] and n_words is not None and window_words_known:
        rec["articulation_rate_proxy_words_per_s"] = round(n_words / rec["speech_span_proxy_s"], 4)
    f0, f0_status = f0_stats(y)
    rec.update(f0)
    rec["status"] = "ok" if rec["speech_found"] else "no_speech_found"
    if f0_status != "ok":
        rec["status"] = f"{rec['status']}+{f0_status}"
    return rec


def raw_path(row: dict, role: str):
    audio = (row.get(role) or {}).get("audio") or {}
    raw = audio.get("raw") or {}
    return raw.get("path") if isinstance(raw, dict) else None


def word_count(text):
    return len(text.split()) if text else None


def diff_block(gen: dict, ref: dict):
    def d(key):
        a, b = gen.get(key), ref.get(key)
        return round(a - b, 4) if a is not None and b is not None else None

    def ratio(key):
        a, b = gen.get(key), ref.get(key)
        return round(a / b, 4) if a is not None and b not in (None, 0) else None

    f0_st = semitone_ratio(gen.get("f0_median_hz_proxy"), ref.get("f0_median_hz_proxy"))
    return {
        "duration_s_gen_minus_ref": d("duration_s"),
        "speech_span_s_gen_minus_ref": d("speech_span_proxy_s"),
        "speech_span_ratio_gen_over_ref": ratio("speech_span_proxy_s"),
        "f0_median_st_gen_minus_ref": round(f0_st, 3) if f0_st is not None else None,
        "f0_range_st_gen_minus_ref": d("f0_range_p10p90_st_proxy"),
        "f0_iqr_st_gen_minus_ref": d("f0_iqr_st_proxy"),
        "articulation_rate_proxy_gen_minus_ref": d("articulation_rate_proxy_words_per_s"),
        "articulation_rate_proxy_ratio_gen_over_ref": ratio("articulation_rate_proxy_words_per_s"),
        "rms_dynamics_db_gen_minus_ref": d("rms_dynamics_db_proxy"),
        "pause_count_gen_minus_ref": d("n_pauses_ge120ms_proxy"),
        "pause_max_s_gen_minus_ref": d("pause_max_proxy_s"),
        "pause_total_s_gen_minus_ref": d("pause_total_proxy_s"),
        "trailing_silence_s_gen_minus_ref": d("trailing_silence_proxy_s"),
    }


def stored_scope_recheck(rows):
    """Recompute prompt->gen / ref->gen Pearson r from stored diagnostics_internal."""
    fields = [("f0_median_hz", "f0_median_hz"), ("rate_words_per_s", "rate_words_per_s"),
              ("f0_range_st_p10p90", "f0_range_st_p10p90"), ("pause_total_s", "pause_total_s"),
              ("pause_max_s", "pause_max_s"), ("duration_s", "duration_s")]
    out = {"n_rows": len(rows),
           "n_unique_target_texts": len({r.get("target_text") for r in rows}),
           "n_unique_speakers_field": len({str(r.get("speaker")) for r in rows}),
           "note": "rows are prompt variants (altA/altB/pvHi/pvLo share one reference+text); effective independence is by unique text/speaker, not by row",
           "correlations": {}}
    for label, pk in fields:
        def get(r, role):
            try:
                return r["measures"]["diagnostics_internal"][role][pk]
            except Exception:
                return None
        out["correlations"][label] = {
            "prompt5s_to_gen": pearson([get(r, "prompt_5s") for r in rows], [get(r, "generated") for r in rows]),
            "ref_to_gen": pearson([get(r, "reference") for r in rows], [get(r, "generated") for r in rows]),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=str(pathlib.Path.home() / "Downloads/UPB_diagnostics_internal_20261227/manifest.json"))
    ap.add_argument("--out", default=str(pathlib.Path(__file__).with_name("expressive_rows.json")))
    ap.add_argument("--lang", default="it")
    ap.add_argument("--all-langs-scope", action="store_true",
                    help="also recompute pyin rows for every manifest row (scope recheck)")
    args = ap.parse_args()
    manifest_path = pathlib.Path(args.manifest).expanduser()
    pack_dir = manifest_path.parent
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = man["rows"]
    primary = [r for r in rows if str(r.get("language")) == args.lang]
    scope_rows = rows if args.all_langs_scope else primary

    def measure_row(row):
        base = pack_dir
        target_words = word_count(row.get("target_text") or row.get("text"))
        prompt_words = word_count(row.get("prompt_text"))
        ref_rel, gen_rel, prompt_rel = raw_path(row, "reference"), raw_path(row, "generated"), raw_path(row, "prompt")
        roles = {}
        roles["reference"] = analyze_audio(base / ref_rel, n_words=target_words) if ref_rel else {"status": "no_raw_path_in_manifest"}
        roles["generated"] = analyze_audio(base / gen_rel, n_words=target_words) if gen_rel else {"status": "no_raw_path_in_manifest"}
        roles["prompt_full"] = analyze_audio(base / prompt_rel, n_words=prompt_words) if prompt_rel else {"status": "no_raw_path_in_manifest"}
        roles["prompt_5s"] = (analyze_audio(base / prompt_rel, n_words=prompt_words, window_s=5.0, window_words_known=False)
                              if prompt_rel else {"status": "no_raw_path_in_manifest"})
        if roles["prompt_5s"].get("status") not in (None, "missing_file", "no_raw_path_in_manifest"):
            roles["prompt_5s"]["articulation_rate_status"] = "null_word_timings_inside_5s_window_unknown"
        stored = ((row.get("measures") or {}).get("diagnostics_internal") or {})
        return {"roles": roles, "stored_diagnostics_internal_verbatim": stored,
                "gen_minus_ref": diff_block(roles["generated"], roles["reference"])}

    out_rows = []
    for row in primary:
        m = measure_row(row)
        out_rows.append({
            "id": row.get("id"), "language": row.get("language"),
            "variant_label": row.get("variant_label"), "voice_label": row.get("voice_label"),
            "speaker_field": row.get("speaker"), "prompt_speaker": row.get("prompt_speaker"),
            "seed": row.get("seed"), "target_text": row.get("target_text") or row.get("text"),
            "target_word_count": word_count(row.get("target_text") or row.get("text")),
            "prompt_text": row.get("prompt_text"),
            "prompt_word_count_full_file": word_count(row.get("prompt_text")),
            "used_ipa": row.get("used_ipa"),
            "reference": m["roles"]["reference"], "generated": m["roles"]["generated"],
            "prompt_full_never_heard_beyond_5s": m["roles"]["prompt_full"],
            "prompt_5s_effective_window": m["roles"]["prompt_5s"],
            "gen_minus_ref": m["gen_minus_ref"],
            "stored_diagnostics_internal_verbatim": m["stored_diagnostics_internal_verbatim"],
        })
    recomputed_scope = None
    if args.all_langs_scope:
        recs = []
        for row in rows:
            m = measure_row(row)
            recs.append({"id": row.get("id"), "language": row.get("language"),
                         "prompt_5s_f0_median": m["roles"]["prompt_5s"].get("f0_median_hz_proxy"),
                         "prompt_full_f0_median": m["roles"]["prompt_full"].get("f0_median_hz_proxy"),
                         "prompt_full_rate_proxy": m["roles"]["prompt_full"].get("articulation_rate_proxy_words_per_s"),
                         "reference_f0_median": m["roles"]["reference"].get("f0_median_hz_proxy"),
                         "reference_rate_proxy": m["roles"]["reference"].get("articulation_rate_proxy_words_per_s"),
                         "generated_f0_median": m["roles"]["generated"].get("f0_median_hz_proxy"),
                         "generated_rate_proxy": m["roles"]["generated"].get("articulation_rate_proxy_words_per_s"),
                         "generated_f0_range_st": m["roles"]["generated"].get("f0_range_p10p90_st_proxy"),
                         "reference_f0_range_st": m["roles"]["reference"].get("f0_range_p10p90_st_proxy")})
        recomputed_scope = {
            "n_rows": len(recs), "rows": recs,
            "correlations_pyin_recomputed": {
                "prompt5s_f0_to_gen_f0": pearson([r["prompt_5s_f0_median"] for r in recs], [r["generated_f0_median"] for r in recs]),
                "promptfull_rate_to_gen_rate": pearson([r["prompt_full_rate_proxy"] for r in recs], [r["generated_rate_proxy"] for r in recs]),
                "ref_f0_to_gen_f0": pearson([r["reference_f0_median"] for r in recs], [r["generated_f0_median"] for r in recs]),
                "ref_rate_to_gen_rate": pearson([r["reference_rate_proxy"] for r in recs], [r["generated_rate_proxy"] for r in recs]),
                "note": "prompt_full rate uses full-file words/span; stored prompt_5s rate estimator is undocumented in the manifest, so stored vs recomputed rate r are not the same quantity",
            },
        }
    result = {
        "schema": "upb-expressive-rows/1",
        "manifest": str(manifest_path), "pack_identity": man.get("identity"),
        "lang_primary": args.lang, "n_primary_rows": len(out_rows),
        "n_manifest_rows_total": len(rows),
        "definitions": DEFINITIONS,
        "rows": out_rows,
        "scope_recheck_stored_diagnostics_all_manifest_rows": stored_scope_recheck(rows),
        "scope_recheck_pyin_recomputed_all_rows": recomputed_scope,
        "counts": {"primary_rows": len(out_rows),
                   "roles_measured_ok": sum(1 for r in out_rows for k in ("reference", "generated", "prompt_full_never_heard_beyond_5s", "prompt_5s_effective_window") if str(r[k].get("status", "")).startswith("ok"))},
    }
    out_path = pathlib.Path(args.out)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "n_primary_rows": len(out_rows),
                      "scope_stored_r_f0_prompt5s_to_gen": result["scope_recheck_stored_diagnostics_all_manifest_rows"]["correlations"]["f0_median_hz"]["prompt5s_to_gen"],
                      "scope_stored_r_rate_prompt5s_to_gen": result["scope_recheck_stored_diagnostics_all_manifest_rows"]["correlations"]["rate_words_per_s"]["prompt5s_to_gen"]}, indent=1))


if __name__ == "__main__":
    main()

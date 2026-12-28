#!/usr/bin/env python3
"""Arabic REF-vs-GEN acoustic diagnosis for the 2026-12-27 diagnostics pack.

Mac-only CPU. Loads the pack manifest, filters rows with language == "ar",
and per row measures the raw reference and raw generated audio (the
loudness-normalised playback copies are deliberately NOT used: their
per-file gains would hide level differences).

Measures per side: duration, energy-based speech bounds (lead/span/trail),
RMS level within the span (mean + p95-p10 dynamic range), internal pauses
(energy proxy, >=120 ms below threshold inside the span), a crude
articulation-rate proxy (energy-envelope peaks per span second, labelled
crude), and F0 statistics from librosa.pyin over voiced frames only
(median / IQR / p10-p90; failures are recorded as missing, never 0).

Also records, per row, the frontend fields exactly as stored in the
manifest (expected_ipa vs used_ipa character diff only when expected_ipa
is present; otherwise an explicit missing status), Arabic diacritic counts
in text/prompt_text, and IPA token counts for emphatic/pharyngeal/uvular
segments, long vowels and geminates in used_ipa.

Usage:
  python3 analyze_arabic.py [--manifest PATH] [--out PATH] [--limit N]
Defaults: manifest ~/Downloads/UPB_diagnostics_internal_20261227/manifest.json,
out arabic_rows.json next to this script. Audio paths in the manifest are
resolved relative to the manifest's parent directory.
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np

SR = 16000
WIN_MS, HOP_MS = 25, 10
LONG_MARK = "ː"
EMPHATIC = ["tˤ", "dˤ", "sˤ", "zˤ", "ðˤ", "rˤ", "lˤ", "ṭ", "ṣ", "ḍ", "ẓ"]
PHARYNGEAL = ["ħ", "ʕ"]
UVULAR = ["q", "χ", "ʁ", "ɣ"]
VOWELS = set("aeiouɪʊɛɔəɨʉɯɒæøœyɑɐɜ")


def frame_db(y):
    """Frame RMS in dBFS: 25 ms window, 10 ms hop (hop = 160 samples @16k)."""
    win, hop = int(SR * WIN_MS / 1000), int(SR * HOP_MS / 1000)
    if len(y) < win:
        return np.array([]), np.array([])
    idx = np.arange(0, len(y) - win + 1, hop)
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(len(idx), win), strides=(y.strides[0] * hop, y.strides[0]))
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-9), idx / SR


def energy_bounds(db):
    """First/last frame above max(peak-35 dB, -60 dBFS). Returns (first,last,thr) or None."""
    if len(db) == 0:
        return None
    thr = max(float(np.max(db)) - 35.0, -60.0)
    above = db > thr
    if not above.any():
        return None
    first = int(np.argmax(above))
    last = int(len(above) - 1 - np.argmax(above[::-1]))
    return first, last, thr


def pause_runs(db, first, last, thr):
    """Internal below-threshold runs >=120 ms (energy proxy, not VAD)."""
    runs, run = [], 0
    for i in range(first, last + 1):
        if db[i] <= thr:
            run += 1
        else:
            if run >= 12:
                runs.append(run * HOP_MS / 1000.0)
            run = 0
    if run >= 12:
        runs.append(run * HOP_MS / 1000.0)
    return runs


def nuclei_count(db_span):
    """Crude syllable-nuclei proxy: local energy peaks, >=80 ms apart, >=3 dB over neighbours."""
    if len(db_span) < 5:
        return 0
    # light smoothing (3-frame moving average)
    sm = np.convolve(db_span, np.ones(3) / 3.0, mode="same")
    peaks, min_dist = [], 8  # 8 frames = 80 ms
    for i in range(1, len(sm) - 1):
        if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]:
            # prominence vs the higher of the two side valleys within 100 ms
            lo = sm[max(0, i - 10):i + 1].min()
            hi = sm[i:min(len(sm), i + 11)].min()
            if sm[i] - max(lo, hi) >= 3.0:
                if peaks and i - peaks[-1] < min_dist:
                    if sm[i] > sm[peaks[-1]]:
                        peaks[-1] = i
                else:
                    peaks.append(i)
    return len(peaks)


def f0_stats(y):
    """librosa.pyin F0 over voiced frames only. Failures -> None fields + status."""
    import librosa
    out = {"f0_status": "ok", "f0_voiced_frames": 0, "f0_median_hz": None,
           "f0_iqr_hz": None, "f0_p10_hz": None, "f0_p90_hz": None,
           "f0_range_st_p10p90": None}
    try:
        f0, voiced, _ = librosa.pyin(y, fmin=50.0, fmax=400.0, sr=SR)
    except Exception as e:  # failure is missing data, never 0
        out["f0_status"] = f"pyin_failed:{type(e).__name__}:{e}"
        return out
    if f0 is None:
        out["f0_status"] = "pyin_returned_none"
        return out
    v = np.asarray(f0)[np.asarray(voiced, dtype=bool)]
    v = v[np.isfinite(v) & (v > 0)]
    out["f0_voiced_frames"] = int(len(v))
    if len(v) < 8:
        out["f0_status"] = f"too_few_voiced_frames:{len(v)}"
        return out
    p10, p25, p75, p90 = np.percentile(v, [10, 25, 75, 90])
    out.update({
        "f0_median_hz": round(float(np.median(v)), 1),
        "f0_iqr_hz": round(float(p75 - p25), 1),
        "f0_p10_hz": round(float(p10), 1),
        "f0_p90_hz": round(float(p90), 1),
        "f0_range_st_p10p90": round(float(12 * np.log2(p90 / p10)), 2) if p10 > 0 else None,
    })
    return out


def measure_audio(path):
    """All acoustic measures for one wav. Missing/unreadable -> explicit missing."""
    import librosa
    m = {"path": str(path), "status": "ok"}
    if path is None or not Path(path).exists():
        m["status"] = "missing_file"
        return m
    try:
        y, _ = librosa.load(str(path), sr=SR, mono=True)
    except Exception as e:
        m["status"] = f"unreadable:{type(e).__name__}:{e}"
        return m
    if len(y) == 0:
        m["status"] = "empty_audio"
        return m
    dur = len(y) / SR
    db, starts = frame_db(y)
    bounds = energy_bounds(db)
    m["duration_s"] = round(float(dur), 3)
    m["sample_rate_used"] = SR
    if bounds is None:
        m.update({"speech_found": False, "lead_s": None, "trail_s": None, "span_s": None,
                  "rms_mean_dbfs_span": None, "rms_dyn_range_db_p95_p10": None,
                  "pause_count_ge120ms_energy_proxy": None,
                  "pause_longest_s_energy_proxy": None,
                  "articulation_rate_proxy_nuclei_per_s_crude": None, "nuclei_proxy_count": None})
        m.update(f0_stats(y))
        return m
    first, last, thr = bounds
    span_db = db[first:last + 1]
    span_s = float((starts[last] + WIN_MS / 1000.0) - starts[first])
    pauses = pause_runs(db, first, last, thr)
    nuclei = nuclei_count(span_db)
    m.update({
        "speech_found": True,
        "energy_threshold_dbfs": round(float(thr), 2),
        "lead_s": round(float(starts[first]), 3),
        "trail_s": round(float(dur - (starts[last] + WIN_MS / 1000.0)), 3),
        "span_s": round(span_s, 3),
        "rms_mean_dbfs_span": round(float(20 * np.log10(np.sqrt(np.mean((10 ** (span_db / 20.0)) ** 2)) + 1e-12)), 2),
        "rms_dyn_range_db_p95_p10": round(float(np.percentile(span_db, 95) - np.percentile(span_db, 10)), 2),
        "pause_count_ge120ms_energy_proxy": len(pauses),
        "pause_longest_s_energy_proxy": round(max(pauses), 3) if pauses else 0.0,
        "pause_total_s_energy_proxy": round(float(sum(pauses)), 3),
        "nuclei_proxy_count": int(nuclei),
        "articulation_rate_proxy_nuclei_per_s_crude": round(nuclei / span_s, 3) if span_s > 0 else None,
    })
    m.update(f0_stats(y))
    return m


def arabic_diacritic_count(s):
    if not s:
        return 0
    return sum(1 for c in s if "\u064b" <= c <= "\u0652" or c == "\u0670")


def geminate_tokens(ipa):
    """Consonant + long mark (dː, nː, sˤː) plus doubled consonant letters."""
    if not ipa:
        return []
    out = re.findall(r"[bcdfghjklmnpqrstvwxzðʃʒɣβθ]ˤ?ː", ipa)
    out += [ipa[i] for i in range(len(ipa) - 1)
             if ipa[i] == ipa[i + 1] and ipa[i].isalpha() and ipa[i] not in VOWELS]
    return out


def frontend_block(row):
    used, exp = row.get("used_ipa"), row.get("expected_ipa")
    blk = {
        "text": row.get("text"), "target_text": row.get("target_text"),
        "text_diacritics": arabic_diacritic_count(row.get("text") or ""),
        "prompt_text": row.get("prompt_text"),
        "prompt_text_diacritics": arabic_diacritic_count(row.get("prompt_text") or ""),
        "expected_ipa": exp, "used_ipa": used, "prompt_ipa": row.get("prompt_ipa"),
        "frontend_id": row.get("frontend_id"), "ipa_route": row.get("ipa_route"),
        "ipa_route_status": row.get("ipa_route_status"),
        "checkpoint_label_row": row.get("checkpoint_label"),
        "seed": row.get("seed"),
        "has_stress_mark_in_used_ipa": ("ˈ" in used) if used else None,
    }
    if exp is None:
        blk["expected_vs_used"] = {"status": "expected_ipa_missing_in_manifest", "diff": None}
    elif used is None:
        blk["expected_vs_used"] = {"status": "used_ipa_missing_in_manifest", "diff": None}
    else:
        ops = [{"op": tag, "i1": i1, "i2": i2, "exp": exp[i1:i2], "used": used[j1:j2]}
               for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=exp, b=used).get_opcodes() if tag != "equal"]
        blk["expected_vs_used"] = {"status": "equal" if exp == used else "different", "char_diff_ops": ops}
    if used:
        blk["used_ipa_counts"] = {
            "len_mark_total": used.count(LONG_MARK),
            "long_vowel_mark_count": len(re.findall(r"[aeiouɪʊɛɔəɑæɐ]ː", used)),
            "geminate_tokens": geminate_tokens(used),
            "geminate_count": len(geminate_tokens(used)),
            "emphatic_tokens": [t for t in EMPHATIC if t in used],
            "emphatic_count": sum(used.count(t) for t in EMPHATIC),
            "pharyngeal_tokens": [t for t in PHARYNGEAL if t in used],
            "pharyngeal_count": sum(used.count(t) for t in PHARYNGEAL),
            "uvular_tokens": [t for t in UVULAR if t in used],
            "uvular_count": sum(used.count(t) for t in UVULAR),
        }
    else:
        blk["used_ipa_counts"] = None
    return blk


def audio_relpath(side):
    """Raw path preferred; fall back to player path. Manifest-relative."""
    if not isinstance(side, dict):
        return None
    audio = side.get("audio") or {}
    raw = audio.get("raw") or {}
    return raw.get("path") or audio.get("player") or side.get("player")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=str(Path.home() / "Downloads/UPB_diagnostics_internal_20261227/manifest.json"))
    ap.add_argument("--out", default=None, help="default: arabic_rows.json next to this script")
    ap.add_argument("--limit", type=int, default=None, help="only for debugging; measures first N ar rows")
    args = ap.parse_args(argv)
    import librosa  # noqa: F401  (fail early if unavailable)
    manifest_path = Path(args.manifest).expanduser()
    pack_root = manifest_path.parent
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = data["rows"] if isinstance(data, dict) else data
    identity = data.get("identity") if isinstance(data, dict) else None
    ar_rows = [r for r in rows if r.get("language") == "ar"]
    if args.limit is not None:
        ar_rows = ar_rows[:args.limit]
    # prompt_ipa reused across different prompt_text values within a used_ipa group => stale copy flag
    prompt_texts_by_ipa = {}
    for r in ar_rows:
        if r.get("prompt_ipa"):
            prompt_texts_by_ipa.setdefault(r["prompt_ipa"], set()).add(r.get("prompt_text"))
    out_rows = []
    for r in ar_rows:
        ref_rel, gen_rel = audio_relpath(r.get("reference")), audio_relpath(r.get("generated"))
        fb = frontend_block(r)
        fb["prompt_ipa_shared_across_prompt_texts"] = sorted(
            t for t in prompt_texts_by_ipa.get(r.get("prompt_ipa") or "", set()) if t is not None)
        rec = {
            "id": r.get("id"), "language": r.get("language"), "variant_label": r.get("variant_label"),
            "capability": r.get("capability"), "seed": r.get("seed"),
            "recognised_ipa_manifest": r.get("recognised_ipa"), "recognised_per_manifest": r.get("recognised_per"),
            "recognised_source_manifest": r.get("recognised_source"),
            "frontend": fb,
            "reference": measure_audio(pack_root / ref_rel if ref_rel else None),
            "generated": measure_audio(pack_root / gen_rel if gen_rel else None),
        }
        # derived spans ratio, missing-safe
        rs, gs = rec["reference"].get("span_s"), rec["generated"].get("span_s")
        rec["gen_over_ref_span_ratio"] = round(gs / rs, 3) if (rs and gs) else None
        out_rows.append(rec)
        print(f"{rec['id']}: ref_span={rec['reference'].get('span_s')} gen_span={rec['generated'].get('span_s')} "
              f"ratio={rec['gen_over_ref_span_ratio']} f0status_ref={rec['reference'].get('f0_status')} "
              f"f0status_gen={rec['generated'].get('f0_status')}")
    out_path = Path(args.out) if args.out else Path(__file__).resolve().parent / "arabic_rows.json"
    payload = {
        "manifest": str(manifest_path), "identity": identity,
        "n_rows_total": len(rows), "n_ar_rows": len(ar_rows), "limit_applied": args.limit,
        "method": {"sr": SR, "energy_threshold": "max(peak_frame_db-35, -60 dBFS), 25ms/10ms frames",
                   "audio_side_used": "raw (not loudness-normalised playback copy)",
                   "pauses": "energy proxy >=120ms inside span (not VAD)",
                   "articulation": "crude energy-envelope peak proxy, nuclei/sec",
                   "f0": "librosa.pyin 50-400 Hz, voiced frames only, <8 voiced => missing"},
        "rows": out_rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path} ar_rows={len(out_rows)} total_rows={len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


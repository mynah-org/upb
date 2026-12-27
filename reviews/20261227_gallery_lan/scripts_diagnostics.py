#!/usr/bin/env python3
"""Gallery27 internal diagnostics (worker CPU via $STAGE/cpu.sh).

Raw-audio measures per recording (prompt first-5.0s window, reference,
generated): duration, speech span (energy), internal pauses (energy
estimate, >=120 ms inside span), speech rate (IPA words / span), F0
(autocorrelation; median + p10-p90 semitone range), time-normalised
log-F0 and RMS contour correlations (prompt/reference/generated pairs),
EOS fields from generation records. No calibrated claims: pauses are an
energy estimate (not VAD), F0 is autocorrelation-based, spectral tilt is
NOT measured (no calibrated instrument in this pass). Arabic axes
(vowel length / geminate / emphasis) counted from STIT-phonetics
alignments of sent vs ZIPA-recognised IPA when scores are supplied.

usage: scripts_diagnostics.py POOL.jsonl OUTDIR [SCORES.jsonl]
Writes OUTDIR/diagnostics.jsonl (one record per pool row).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HOME = Path.home()
sys.path.insert(0, str(HOME / "upb-runtime/stit/8b9631f/src"))


def load16k(path, max_s=None):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype("float32")
    if max_s is not None:
        x = x[: int(max_s * 16000)]
    return x


def frame_rms(x, win=400, hop=160):
    idx = np.arange(0, max(1, len(x) - win + 1), hop)
    fr = np.lib.stride_tricks.as_strided(x, shape=(len(idx), win),
                                          strides=(x.strides[0] * hop, x.strides[0]))
    return np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12), np.arange(len(idx)) * 10.0  # ms starts (hop=10ms)


def speech_measures(x, ipa_words):
    rms, starts_ms = frame_rms(x)
    db = 20 * np.log10(rms + 1e-9)
    peak = float(np.max(db)) if len(db) else -120.0
    thr = max(peak - 35.0, -60.0)
    above = db > thr
    if not above.any():
        return {"duration_s": round(len(x) / 16000, 3), "speech_found": False}
    first, last = int(np.argmax(above)), int(len(above) - 1 - np.argmax(above[::-1]))
    span_s = (starts_ms[last] + 25 - starts_ms[first]) / 1000.0
    # internal pauses >=120 ms (12 frames of 10 ms) strictly inside span
    pauses = []
    run = 0
    for i in range(first, last + 1):
        if not above[i]:
            run += 1
        else:
            if run >= 12:
                pauses.append(run * 10.0)
            run = 0
    if run >= 12:
        pauses.append(run * 10.0)
    return {
        "duration_s": round(len(x) / 16000, 3),
        "speech_found": True,
        "lead_s": round(starts_ms[first] / 1000.0, 3),
        "trail_s": round((len(x) / 16000) - (starts_ms[last] + 25) / 1000.0, 3),
        "span_s": round(span_s, 3),
        "n_pauses_ge120ms": len(pauses),
        "pause_total_s": round(sum(pauses) / 1000.0, 3),
        "pause_max_s": round((max(pauses) / 1000.0) if pauses else 0.0, 3),
        "rate_words_per_s": round(ipa_words / span_s, 3) if span_s > 0 else None,
        "rms_dbfs_span": round(float(np.median(db[first:last + 1])), 2),
    }


def f0_contour(x):
    win, hop = 640, 320  # 40 ms / 20 ms at 16 kHz
    f0s, times = [], []
    for st in range(0, max(0, len(x) - win), hop):
        fr = x[st:st + win] * np.hanning(win)
        if float(np.sqrt(np.mean(fr ** 2))) < 0.005:
            continue
        ac = np.correlate(fr, fr, mode="full")[win - 1:]
        if ac[0] <= 0:
            continue
        lo, hi = 40, 320  # lags for 400..50 Hz
        seg = ac[lo:hi] / ac[0]
        k = int(np.argmax(seg)) + lo
        if seg[k - lo] < 0.45:
            continue
        f0s.append(16000.0 / k)
        times.append(st / 16000.0)
    return np.array(times), np.array(f0s)


def norm50(v):
    if len(v) < 4:
        return None
    t = np.linspace(0, 1, 50)
    return np.interp(t, np.linspace(0, 1, len(v)), v)


def corr(a, b):
    if a is None or b is None:
        return None
    if float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def audio_measures(path, ipa_words, max_s=None):
    x = load16k(path, max_s=max_s)
    m = speech_measures(x, ipa_words)
    t, f0 = f0_contour(x)
    if len(f0) >= 8:
        lf = np.log2(f0)
        m["f0_median_hz"] = round(float(np.median(f0)), 1)
        m["f0_range_st_p10p90"] = round(float((np.percentile(lf, 90) - np.percentile(lf, 10)) * 12), 2)
        m["f0_voiced_frames"] = int(len(f0))
    else:
        m["f0_median_hz"] = None
        m["f0_range_st_p10p90"] = None
        m["f0_voiced_frames"] = int(len(f0))
    rms, _ = frame_rms(x)
    return m, norm50(np.log2(f0)) if len(f0) >= 4 else None, norm50(20 * np.log10(rms + 1e-9))


def ar_axes(used_ipa, hyp_ipa):
    """Count length/geminate/emphasis token errors from STIT alignment."""
    try:
        from stit import phonetics as P
        pairs = P.align(P.segment(used_ipa), P.segment(hyp_ipa))
    except Exception as e:
        return {"status": f"align_failed:{e}"}
    emph = set("ṭṣḍẓ")
    vowels = set("aeiouɪʊɛɔəɨʉɯɒæøœyɑɐɜ")
    def cls(tok):
        s = str(tok)
        out = []
        base = s[0] if s else ""
        if "ː" in s:
            out.append("geminate" if base and base not in vowels else "long_vowel")
        if "ˤ" in s or any(c in emph for c in s):
            out.append("emphasis")
        core = [c for c in s if c.isalpha()]
        if any(core[i] == core[i + 1] for i in range(len(core) - 1)):
            out.append("geminate")
        return out
    res = {}
    for name in ("long_vowel", "emphasis", "geminate"):
        tot = err = 0
        for ref_tok, hyp_tok in pairs:
            if ref_tok is None:
                continue
            if name in cls(ref_tok):
                tot += 1
                if hyp_tok is None or name not in cls(hyp_tok):
                    err += 1
        res[name] = {"ref_tokens": tot, "error_tokens": err}
    return res


def main():
    pool_path, outdir_s = Path(sys.argv[1]), Path(sys.argv[2])
    outdir_s.mkdir(parents=True, exist_ok=True)
    scores = {}
    if len(sys.argv) > 3 and Path(sys.argv[3]).exists():
        for ln in Path(sys.argv[3]).open():
            if ln.strip():
                r = json.loads(ln)
                scores[r["id"]] = r
    rows = [json.loads(l) for l in pool_path.open() if l.strip()]
    with (outdir_s / "diagnostics.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            iw = len(str(r.get("used_ipa") or "").split())
            rec = {"id": r["id"], "language": r["language"]}
            try:
                pm, pf, pe = audio_measures(r["prompt_wav"], iw, max_s=5.0)
                rm, rf, re_ = audio_measures(r["reference_wav"], iw)
                gm, gf, ge = audio_measures(r["generated_wav"], iw)
                rec["prompt_5s"] = pm
                rec["reference"] = rm
                rec["generated"] = gm
                rec["contour_corr"] = {
                    "f0_prompt_gen": corr(pf, gf), "f0_ref_gen": corr(rf, gf),
                    "f0_prompt_ref": corr(pf, rf),
                    "energy_prompt_gen": corr(pe, ge), "energy_ref_gen": corr(re_, ge),
                    "energy_prompt_ref": corr(pe, re_),
                }
            except Exception as e:
                rec["error"] = str(e)
            sc = scores.get(r["id"]) or {}
            if sc.get("recognised_ipa") and r.get("used_ipa"):
                rec["ar_axes_from_zipa"] = ar_axes(r["used_ipa"], sc["recognised_ipa"])
            rec["per"] = sc.get("per")
            rec["per_validity"] = sc.get("per_validity")
            rec["cer_vs_target"] = sc.get("cer_vs_target")
            rec["wer_vs_target"] = sc.get("wer_vs_target")
            meas = r.get("measures") or {}
            rec["generation_record"] = {
                "frames": meas.get("frames"), "hit_max_frames": meas.get("hit_max_frames"),
                "duration_ratio": meas.get("duration_ratio"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("diagnostics written:", len(rows))


if __name__ == "__main__":
    main()

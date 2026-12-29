#!/usr/bin/env python3
"""Acoustic intervocalic-interval extractor for Italian stop gemination (p/t/k).

First quantity measurer (reviews/20261216_measurers_panels/REPORT.md sections
2.3-2.4, 3.2): the intervocalic interval of a voiceless stop -- closure plus
burst/aspiration, from the offset of the preceding vowel to the onset of the
following vowel -- located from the waveform only, so the singleton/geminate
label cannot induce the span (the MEASURED failure to beat: Italian CTC spans
collapsed to one frame, and a label-timed Luganda gemination cue fell from
.90 to .57 class-blind).

Class-blindness contract, by construction:
  * find_interval() never receives the segment, kind or label. Its inputs are
    frame features, the word timing window and the token's POSITION inside the
    word (phone index k of n). Swapping a token's label (t<->t:, kind
    single<->gem) changes none of those inputs, hence cannot change the span;
    tests/test_gem_interval.py asserts this mutation explicitly.
  * Positioning is only a prior: proportional phone zones inside the word
    timing window locate the two flanking vowel peaks. Everything after that
    is acoustic: the closure valley is the energy minimum BETWEEN those peaks
    (so a neighbouring consonant's deeper dip outside the peaks cannot be
    picked), the interval start is where smoothed energy falls DROP_DB below
    the preceding peak, and the interval end is the first sustained
    vowel-like frame (energy near the following peak, low zero-crossing rate,
    low high-frequency share) after the valley. Thresholds are local to the
    flanking peaks, never an absolute level.
  * The label is read only AFTER measurement, to tag the token marked/plain
    for calibration.

Stratum: within-word intervocalic stops p/t/k only (preceding and following
phones inside the same word are vowels). Word-boundary tokens are excluded by
plan_row() and counted, never silently measured -- word-boundary geminates
(e.g. syntactic doubling) are a different stratum, not pooled here.
Spirantised/lenited singleton stops (shallow energy dip, no clear closure)
are kept as measured with a `weak_closure` flag when a non-vowel interval
still exists, and abstain (`no_interval`) only when the energy dip between
the flanking peaks is under MIN_DROP_DB; abstentions are emitted and counted
per class.

Features per token: raw interval_s; closure_s (deep-dip run around the
valley); rate_norm = interval_s * word phones/sec (primary feature: duration
in local phone units, per F8 rate normalisation); utt_rate_norm (utterance
rate); vowel_ratio = interval_s / mean(flanking vowel durations), the
flanking durations being the surrounding vowel-like runs measured
acoustically; speaker_norm = rate_norm / the speaker's median rate_norm for
the same base stop (classes pooled, so the normaliser itself is label-blind).
The primary feature is fixed here, before calibration: rate_norm.

Calibration (separate runner, not this file): STIT pin contrast.validate on
rate_norm per consonant (marked = geminate), plus the speaker-disjoint
identity_calib --feature route with placeholder symbols (tL vs t) as
cross-check. This extractor writes both `value` (primary) and every secondary
feature so the calibration choice stays auditable.

Pure core: frame_features()/find_interval()/plan_row() take numpy arrays and
plain dicts/lists (no audio IO, no STIT import), so tests/test_gem_interval.py
runs on synthetic waveforms without a worker. The CLI adds file IO: it reads
the panel (word timings, tokens), re-segments each word with the STIT pin
(`stit.phonetics.segment`, the same segmentation that built the panel's token
index j), reads audio with soundfile, and emits one JSON row per planned
token, measured or abstained.

Honest limits: frame hop is 5 ms with a 20 ms window, so onsets are smeared
by roughly one window; proportional zones assume the v3a word timings are
roughly right (they are word timings, not phone timings) -- the flanking
peaks only need to land inside the right vowels, and when they do not the
token abstains (no_flanking_vowel_peak / no_vowel2_onset) instead of
reporting a neighbouring dip; lenited stops have no closure to time and
their "interval" is the non-vowel gap, which is short by construction --
that is the measurement, and the weak_closure flag says where it happened.
Development note: the boundary rule above was settled on this panel's
worst-case waveforms (wrong-dip and late-boundary failures of a global
level threshold); the calibration on the same panel is therefore
provisional pending a held-out panel and the independent review any new
measurement component needs.

usage: gem_interval.py PANEL.jsonl OUT_TOKENS.jsonl
       [--audio-root DIR] [--summary-out SUMMARY.json] [--max-items N]
       [--stit-src DIR]
Refuses to overwrite OUT_TOKENS or SUMMARY. Duplicate panel rows (same
filename) are deduplicated and counted in the summary.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import statistics
import sys
import unicodedata
from pathlib import Path

import numpy as np

HOME = Path.home()

# --- frame / boundary constants (fixed before calibration; see module docstring)
WIN_S = 0.020          # frame window
HOP_S = 0.005          # frame hop
DROP_DB = 13.0         # closure threshold: this far below the weaker flanking vowel peak
MIN_DROP_DB = 3.0      # below this dip between the peaks there is no interval to time (abstain)
VOWEL2_DB = 10.0       # following vowel onset: within this many dB of its peak
VOWEL_HF_MAX = 0.30    # high-frequency (>4 kHz) energy share above which a frame is not vowel-like
VOWEL_ZCR_MAX = 0.28   # zero-crossing rate above which a frame is not vowel-like
VOWEL_DB_REL = -18.0   # dB relative to the utterance 95th-percentile frame: peak-finding floor
SLACK_S = 0.08         # word-window slack for peak/run searches (v3a timings are approximate)
MAX_INTERVAL_S = 0.50
MIN_INTERVAL_S = 0.015

TARGET_BASES = ("p", "t", "k")
VOWELS = set("aeiouyɑɐɒæɛɜəɘɪɨɔøœɵʉʊʌɯɤɞɶʏ")
LONG_MARK = "\u02d0"

# placeholder symbols for the identity_calib cross-check (its sym() strips U+02D0,
# so t: and t would collapse there; tL vs t keeps the quantity classes apart)
PLACEHOLDER = {"p": ("pL", "p"), "t": ("tL", "t"), "k": ("kL", "k")}  # (geminate, singleton)


def strip_length(seg: str) -> str:
    return unicodedata.normalize("NFC", str(seg)).replace(LONG_MARK, "").replace("\u02d1", "")


def is_geminate(seg: str) -> bool:
    return LONG_MARK in unicodedata.normalize("NFC", str(seg))


def is_vowel(seg: str) -> bool:
    b = strip_length(seg)
    return bool(b) and unicodedata.normalize("NFD", b)[0] in VOWELS and "\u0303" not in unicodedata.normalize("NFD", b)


def half_of(speaker: str) -> int:
    """The panel/identity_calib speaker-half rule: sha256('identity-calib:'+speaker) % 2."""
    return int(hashlib.sha256(("identity-calib:" + speaker).encode()).hexdigest(), 16) % 2


def round_or_none(v, nd=4):
    return None if v is None else round(float(v), nd)


# --------------------------------------------------------------------------
# Pure frame features
# --------------------------------------------------------------------------

def frame_features(x, sr):
    """Mono waveform -> per-frame dict of numpy arrays (20 ms window, 5 ms hop).

    db: RMS level in dB relative to the 95th-percentile frame of this signal;
    zcr: zero-crossing rate; hf_ratio: share of energy above 4 kHz.
    Frame i covers [i*HOP_S, i*HOP_S+WIN_S) seconds of the input signal.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    win = max(8, int(round(WIN_S * sr)))
    hop = max(1, int(round(HOP_S * sr)))
    if len(x) < win:
        return {"db": np.zeros(0), "db_smooth": np.zeros(0),
                "zcr": np.zeros(0), "hf_ratio": np.zeros(0), "hop_s": hop / sr, "win_s": win / sr}
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db_abs = 20.0 * np.log10(rms + 1e-12)
    ref = float(np.percentile(db_abs, 95)) if len(db_abs) else 0.0
    db = db_abs - ref
    # centred 3-frame mean for boundary decisions (burst spikes must not fake a vowel)
    db_smooth = np.convolve(db, np.ones(3) / 3.0, mode="same")
    if len(db_smooth) >= 2:
        db_smooth[0] = 0.5 * (db[0] + db[1])
        db_smooth[-1] = 0.5 * (db[-1] + db[-2])
    zcr = np.mean((frames[:, :-1] * frames[:, 1:]) < 0, axis=1)
    power = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1)) ** 2
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    total = power.sum(axis=1) + 1e-12
    hf_ratio = power[:, freqs > 4000.0].sum(axis=1) / total if power.shape[1] else np.zeros(len(frames))
    return {"db": db, "db_smooth": db_smooth, "zcr": zcr, "hf_ratio": hf_ratio,
            "hop_s": hop / sr, "win_s": win / sr}


def vowel_like_mask(feat):
    """Boolean per frame: loud enough relative to the utterance, not hissy.
    Silence fails the level test; burst/aspiration/frication fail zcr/hf."""
    return (feat["db_smooth"] > VOWEL_DB_REL) & (feat["zcr"] < VOWEL_ZCR_MAX) & (feat["hf_ratio"] < VOWEL_HF_MAX)


def vowel_runs(mask, lo, hi, merge_gap=3, min_span=5):
    """Vowel-like runs in [lo, hi], merging gaps of <= merge_gap frames and
    dropping spans shorter than min_span frames. Returns [(start, end), ...]."""
    idx = [j for j in range(max(0, lo), min(len(mask) - 1, hi) + 1) if mask[j]]
    runs = []
    if not idx:
        return runs
    s = prev = idx[0]
    for j in idx[1:]:
        if j - prev - 1 <= merge_gap:
            prev = j
        else:
            if prev - s + 1 >= min_span:
                runs.append((s, prev))
            s = prev = j
    if prev - s + 1 >= min_span:
        runs.append((s, prev))
    return runs


def find_interval(feat, t0, word_start, word_end, k, n_phones):
    """Locate the intervocalic interval for the phone at position k of n_phones
    inside [word_start, word_end] (seconds, utterance time; frames start at t0).

    Returns a dict: status 'measured' with interval_start_s/end_s, closure and
    burst descriptors, flanking vowel durations and flags; or status
    'abstained' with a reason. Label-blind: no segment/kind input exists here.
    """
    hop = float(feat["hop_s"])
    db = feat["db_smooth"]
    n = len(db)
    abstain = lambda reason, **extra: {"status": "abstained", "reason": reason, **extra}
    if n == 0 or n_phones < 3 or not (1 <= k <= n_phones - 2):
        return abstain("bad_geometry")
    if not (word_end > word_start):
        return abstain("bad_word_timing")
    mask = vowel_like_mask(feat)
    pd = (word_end - word_start) / n_phones
    lo_slack = max(0, int(round((word_start - SLACK_S - t0) / hop)))
    hi_slack = min(n - 1, int(round((word_end + SLACK_S - t0) / hop)))

    def zone_peak(phone_idx, expand_l, expand_r):
        lo = max(lo_slack, int(round((word_start + (phone_idx - expand_l) * pd - t0) / hop)))
        hi = min(hi_slack, int(round((word_start + (phone_idx + 1 + expand_r) * pd - t0) / hop)))
        if lo > hi:
            return None
        score = np.where(mask, db, db - 30.0)
        return lo + int(np.argmax(score[lo:hi + 1]))

    p1 = zone_peak(k - 1, 0.5, 0.2)
    p2 = zone_peak(k + 1, 0.2, 0.5)
    if p1 is None or p2 is None or not mask[p1] or not mask[p2]:
        return abstain("no_flanking_vowel_peak",
                       peak1_db=None if p1 is None else round(float(db[p1]), 2),
                       peak2_db=None if p2 is None else round(float(db[p2]), 2))
    if p2 <= p1:
        return abstain("peak_order")
    valley = p1 + int(np.argmin(db[p1:p2 + 1]))
    drop_db = float(min(db[p1], db[p2]) - db[valley])
    if drop_db < MIN_DROP_DB:
        return abstain("no_interval", drop_db=round(drop_db, 2))
    flags = []
    if drop_db < DROP_DB:
        flags.append("weak_closure")
    # interval start: energy falls DROP_DB below the preceding peak (sustained 2 frames)
    thr1 = float(db[p1]) - DROP_DB
    start = None
    i = valley
    while i > p1:
        if db[i] >= thr1 and db[i - 1] >= thr1 - 2.0:
            start = i + 1
            break
        i -= 1
    if start is None:
        start = p1 + 1
        flags.append("start_at_peak")
    # interval end: first sustained vowel-like frame near the following peak's level
    thr2 = float(db[p2]) - VOWEL2_DB
    end = None
    i = valley
    while i < min(n - 2, p2 + int(0.30 / hop)):
        if mask[i] and db[i] >= thr2:
            seg = slice(i, i + 4)
            if int((mask[seg] & (db[seg] >= thr2 - 4.0)).sum()) >= 3:
                end = i
                break
        i += 1
    if end is None:
        return abstain("no_vowel2_onset", drop_db=round(drop_db, 2))
    interval_s = (end - start) * hop
    if interval_s < MIN_INTERVAL_S or interval_s > MAX_INTERVAL_S:
        return abstain("interval_out_of_range", interval_s=round(float(interval_s), 4),
                       drop_db=round(drop_db, 2))
    # flanking vowel durations: vowel-like runs containing the peaks, clipped to the interval
    runs1 = vowel_runs(mask, lo_slack, p1)
    runs2 = vowel_runs(mask, p2, hi_slack)
    run1 = runs1[-1] if runs1 else (p1, p1)
    run2 = runs2[0] if runs2 else (p2, p2)
    if run1[0] <= lo_slack:
        flags.append("vowel1_truncated_at_word_start")
    if run2[1] >= hi_slack:
        flags.append("vowel2_truncated_at_word_end")
    if run1[1] >= valley:
        flags.append("vowel1_merged_across_interval")
    # deep closure run around the valley
    thrc = float(min(db[p1], db[p2])) - DROP_DB
    cs = valley
    while cs - 1 >= 0 and db[cs - 1] < thrc:
        cs -= 1
    ce = valley
    while ce + 1 < n and db[ce + 1] < thrc:
        ce += 1
    # burst: hissiest frame between closure end and vowel onset, if any
    burst_idx = None
    seg_lo, seg_hi = ce, end - 1
    if seg_hi >= seg_lo:
        hiss = feat["hf_ratio"][seg_lo:seg_hi + 1] + feat["zcr"][seg_lo:seg_hi + 1]
        j = seg_lo + int(np.argmax(hiss))
        if feat["hf_ratio"][j] > 0.32 or feat["zcr"][j] > 0.30:
            burst_idx = j
    if burst_idx is None:
        flags.append("no_burst_detected")
    clo_s = (ce - cs + 1) * hop if drop_db >= DROP_DB else 0.0
    return {
        "status": "measured",
        "interval_start_s": round_or_none(t0 + start * hop),
        "interval_end_s": round_or_none(t0 + end * hop),
        "closure_start_s": round_or_none(t0 + cs * hop),
        "closure_end_s": round_or_none(t0 + (ce + 1) * hop),
        "burst_s": None if burst_idx is None else round_or_none(t0 + burst_idx * hop),
        "interval_s": round(float(interval_s), 4),
        "closure_s": round(float(clo_s), 4),
        "vowel1_s": round(float(max(1, start - run1[0]) * hop), 4),
        "vowel2_s": round(float(max(1, run2[1] - end + 1) * hop), 4),
        "drop_db": round(drop_db, 2),
        "flags": flags,
        "_valley_s": round(float(t0 + valley * hop), 4),
    }


def rate_norm(interval_s, word_start, word_end, n_phones):
    """Primary feature: interval in local phone units (interval x word phones/sec)."""
    dur = word_end - word_start
    if interval_s is None or dur <= 0 or n_phones <= 0:
        return None
    return round(float(interval_s) * n_phones / dur, 4)


def measurement_features(found, word_start, word_end, n_phones, utt_rate):
    """Derived features from a measured interval. All label-blind (word timing,
    phone count and utterance rate only)."""
    if found.get("status") != "measured":
        return {}
    iv = found["interval_s"]
    v1, v2 = found["vowel1_s"], found["vowel2_s"]
    vowel_mean = (v1 + v2) / 2.0 if (v1 and v2) else None
    return {
        "interval_s": iv,
        "closure_s": found["closure_s"],
        "rate_norm": rate_norm(iv, word_start, word_end, n_phones),
        "utt_rate_norm": None if (utt_rate is None or iv is None) else round(float(iv * utt_rate), 4),
        "vowel_ratio": None if not vowel_mean else round(float(iv / vowel_mean), 4),
        "vowel1_s": v1, "vowel2_s": v2,
    }


def add_speaker_norm(rows):
    """In-place: add speaker_norm = rate_norm / speaker median rate_norm for the
    same base stop (both classes pooled -> label-blind), with fallbacks.
    Sets speaker_norm_source per row. Returns the groups used."""
    by_spk_base = collections.defaultdict(list)
    by_spk = collections.defaultdict(list)
    by_base = collections.defaultdict(list)
    for r in rows:
        v = r.get("rate_norm")
        if v is None or r.get("status") != "measured":
            continue
        by_spk_base[(r["speaker"], r["key"])].append(v)
        by_spk[r["speaker"]].append(v)
        by_base[r["key"]].append(v)
    med = lambda xs: statistics.median(xs) if xs else None
    groups = {str(k): {"n": len(v), "median": med(v)} for k, v in sorted(by_spk_base.items(), key=lambda x: str(x[0]))}
    for r in rows:
        if r.get("rate_norm") is None:
            r["speaker_norm"] = None
            r["speaker_norm_source"] = None
            continue
        cand, src = None, None
        if len(by_spk_base.get((r["speaker"], r["key"]), [])) >= 3:
            cand, src = med(by_spk_base[(r["speaker"], r["key"])]), "speaker_base"
        elif len(by_spk.get(r["speaker"], [])) >= 3:
            cand, src = med(by_spk[r["speaker"]]), "speaker_all_stops"
        elif by_base.get(r["key"]):
            cand, src = med(by_base[r["key"]]), "global_base"
        r["speaker_norm"] = None if not cand else round(float(r["rate_norm"] / cand), 4)
        r["speaker_norm_source"] = src
    return groups


# --------------------------------------------------------------------------
# Token planning (panel row + injected phones_by_word; no STIT needed here)
# --------------------------------------------------------------------------

def flatten_phones(phones_by_word):
    phones, word_index, pos_in_word = [], [], []
    for wi, ph in enumerate(phones_by_word):
        for k, p in enumerate(ph):
            phones.append(unicodedata.normalize("NFC", str(p)))
            word_index.append(wi)
            pos_in_word.append(k)
    return phones, word_index, pos_in_word


def plan_row(row, phones_by_word):
    """(plans, excluded). Plans keep the panel token's seg/kind/key/word timing
    plus label-free geometry (word_index, k, n_phones, prev/next vowel base).
    Only within-word intervocalic p/t/k tokens become plans; every other panel
    token is counted in `excluded` with a reason. Word-boundary geminates
    (target not flanked by vowels inside its word) land in `excluded` as
    not_intervocalic_within_word -- stratified out, never measured here."""
    phones, word_index, pos_in_word = flatten_phones(phones_by_word)
    words = row.get("words") or []
    plans, excluded = [], []
    for t in row.get("tokens") or []:
        try:
            j, seg = int(t["j"]), unicodedata.normalize("NFC", str(t["seg"]))
        except (KeyError, TypeError, ValueError):
            excluded.append({"token": t, "reason": "bad_j_or_seg"})
            continue
        if t.get("key") not in TARGET_BASES:
            excluded.append({"j": j, "seg": seg, "reason": "not_target_stop"})
            continue
        if not 0 <= j < len(phones):
            excluded.append({"j": j, "seg": seg, "reason": "j_out_of_range"})
            continue
        if phones[j] != seg:
            excluded.append({"j": j, "seg": seg, "reason": "seg_mismatch", "segmented": phones[j]})
            continue
        wi, k = word_index[j], pos_in_word[j]
        word_phones = [str(p) for p in phones_by_word[wi]]
        prev_seg = word_phones[k - 1] if k > 0 else None
        next_seg = word_phones[k + 1] if k + 1 < len(word_phones) else None
        if prev_seg is None or next_seg is None or not is_vowel(prev_seg) or not is_vowel(next_seg):
            excluded.append({"j": j, "seg": seg, "reason": "not_intervocalic_within_word",
                             "prev": prev_seg, "next": next_seg, "word_index": wi})
            continue
        if wi >= len(words) or not isinstance(words[wi], dict) or "start" not in words[wi] or "end" not in words[wi]:
            excluded.append({"j": j, "seg": seg, "reason": "no_word_timing", "word_index": wi})
            continue
        base = strip_length(seg)
        gem = is_geminate(seg)
        kind = t.get("kind") or ("gem" if gem else "single")
        plans.append({
            "j": j, "seg": seg, "sym": PLACEHOLDER[base][0 if gem else 1],
            "kind": kind, "key": base, "cls": "marked" if gem else "plain",
            "word_index": wi, "word": str(words[wi].get("word") or ""),
            "word_start": float(words[wi]["start"]), "word_end": float(words[wi]["end"]),
            "k": k, "n_phones": len(word_phones),
            "prev_vowel": strip_length(prev_seg), "next_vowel": strip_length(next_seg),
            "context": strip_length(next_seg),
        })
    return plans, excluded


def token_row(row, plan, found, feats):
    rec = {
        "filename": str(row.get("filename", "")), "speaker": str(row.get("speaker", "")),
        "half": row.get("half"), "j": plan["j"], "seg": plan["seg"], "sym": plan["sym"],
        "kind": plan["kind"], "key": plan["key"], "cls": plan["cls"],
        "value": None,
        "word": plan["word"], "word_index": plan["word_index"],
        "word_start": plan["word_start"], "word_end": plan["word_end"],
        "k": plan["k"], "n_phones": plan["n_phones"],
        "prev_vowel": plan["prev_vowel"], "next_vowel": plan["next_vowel"],
        "context": plan["context"], "condition": "original",
        "audio": str(row.get("audio", "")),
        "status": found.get("status", "abstained"),
    }
    if found.get("status") == "measured":
        rec["value"] = feats.get("rate_norm")
        rec.update({kk: feats.get(kk) for kk in ("interval_s", "closure_s", "rate_norm",
                                                  "utt_rate_norm", "vowel_ratio", "vowel1_s", "vowel2_s")})
        rec.update({kk: found.get(kk) for kk in ("interval_start_s", "interval_end_s",
                                                  "closure_start_s", "closure_end_s", "burst_s", "drop_db", "flags")})
    else:
        rec["reason"] = found.get("reason")
        rec.update({kk: found.get(kk) for kk in ("drop_db", "interval_s") if found.get(kk) is not None})
    return rec


# --------------------------------------------------------------------------
# CLI (file IO only; STIT segmentation imported fail-closed)
# --------------------------------------------------------------------------

def _import_segment(stit_src):
    cands = [stit_src, os.environ.get("UPB_STIT_PIN_SRC"),
             str(HOME / "upb-runtime/stit/8b9631f/src"),
             str(HOME / "upb-runtime/stit/current/src")]
    for cand in cands:
        if cand and Path(cand, "stit", "phonetics.py").exists():
            sys.path.insert(0, cand)
            try:
                from stit.phonetics import segment
                import stit
                return segment, str(Path(stit.__file__).resolve())
            except Exception:
                continue
    raise SystemExit("stit.phonetics.segment not importable: set PYTHONPATH/--stit-src to the STIT pin src; refusing to re-segment with a fallback")


def _resolve_audio(row, audio_root):
    p = Path(str(row.get("audio", "")))
    if p.exists():
        return p
    if audio_root:
        q = Path(audio_root) / p.name
        if q.exists():
            return q
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panel")
    ap.add_argument("tokens_out", type=Path)
    ap.add_argument("--audio-root", type=Path)
    ap.add_argument("--summary-out", type=Path)
    ap.add_argument("--max-items", type=int)
    ap.add_argument("--stit-src")
    a = ap.parse_args(argv)
    if a.tokens_out.exists():
        print(f"{a.tokens_out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    if a.summary_out is not None and a.summary_out.exists():
        print(f"{a.summary_out} exists: refusing to overwrite", file=sys.stderr)
        return 6

    segment, stit_path = _import_segment(a.stit_src)
    import soundfile as sf

    rows_raw = [json.loads(x) for x in open(a.panel, encoding="utf-8") if x.strip()]
    # exact-duplicate panel rows (same filename) would double-count every token
    seen_files, rows, n_dup = set(), [], 0
    for r in rows_raw:
        fn = str(r.get("filename", ""))
        if fn in seen_files:
            n_dup += 1
            continue
        seen_files.add(fn)
        rows.append(r)
    if a.max_items:
        rows = rows[:a.max_items]

    stats = collections.Counter()
    stats["panel_rows"] = len(rows_raw)
    stats["panel_rows_duplicate_filename"] = n_dup
    stats["utterances"] = len(rows)
    excl_reasons = collections.Counter()
    by_key_kind = collections.Counter()
    out_rows = []

    for n_row, row in enumerate(rows):
        words_ipa = str(row.get("ipa", "")).split()
        phones_by_word = [segment(w) for w in words_ipa]
        plans, excluded = plan_row(row, phones_by_word)
        for e in excluded:
            excl_reasons[e["reason"]] += 1
        stats["tokens_planned"] += len(plans)
        if not plans:
            stats["utterances_no_plan"] += 1
            continue
        audio = _resolve_audio(row, a.audio_root)
        if not audio.exists():
            stats["files_audio_missing"] += 1
            for plan in plans:
                out_rows.append(token_row(row, plan, {"status": "abstained", "reason": "audio_missing"}, {}))
                by_key_kind[(plan["key"], plan["kind"], "abstained")] += 1
            continue
        try:
            x, sr = sf.read(str(audio), dtype="float32", always_2d=True)
        except Exception as e:
            stats["files_audio_error"] += 1
            for plan in plans:
                rec = token_row(row, plan, {"status": "abstained", "reason": f"audio_error:{type(e).__name__}"}, {})
                out_rows.append(rec)
                by_key_kind[(plan["key"], plan["kind"], "abstained")] += 1
            continue
        x = x.mean(axis=1)
        feat = frame_features(x, sr)
        total_phones = sum(len(w) for w in phones_by_word)
        word_durs = sum(float(w["end"]) - float(w["start"]) for w in (row.get("words") or [])
                        if isinstance(w, dict) and "start" in w and "end" in w)
        utt_rate = (total_phones / word_durs) if word_durs > 0 else None
        stats["files_ok"] += 1
        for plan in plans:
            found = find_interval(feat, 0.0, plan["word_start"], plan["word_end"],
                                  plan["k"], plan["n_phones"])
            feats = measurement_features(found, plan["word_start"], plan["word_end"],
                                         plan["n_phones"], utt_rate)
            rec = token_row(row, plan, found, feats)
            out_rows.append(rec)
            by_key_kind[(plan["key"], plan["kind"], rec["status"])] += 1
            if rec["status"] == "abstained":
                stats[f"abstain_{found.get('reason')}"] += 1
            else:
                for f in found.get("flags") or []:
                    stats[f"flag_{f}"] += 1
        if n_row % 25 == 0:
            print(n_row, len(rows), dict(stats), flush=True)

    groups = add_speaker_norm(out_rows)
    with open(a.tokens_out, "w", encoding="utf-8") as fo:
        for r in out_rows:
            r2 = {kk: v for kk, v in r.items() if not kk.startswith("_")}
            fo.write(json.dumps(r2, ensure_ascii=False) + "\n")

    summary = {
        "schema": "upb-gem-interval/1",
        "panel": str(a.panel), "tokens_out": str(a.tokens_out),
        "stit_module": stit_path,
        "primary_feature": "rate_norm (interval_s x word phones/sec)",
        "secondary_features": ["interval_s", "closure_s", "utt_rate_norm", "vowel_ratio", "speaker_norm"],
        "stats": dict(sorted(stats.items())),
        "excluded_tokens_by_reason": dict(sorted(excl_reasons.items())),
        "tokens_by_key_kind_status": {f"{k}|{kind}|{st}": v for (k, kind, st), v in sorted(by_key_kind.items())},
        "speaker_base_groups": groups,
        "constants": {"WIN_S": WIN_S, "HOP_S": HOP_S, "DROP_DB": DROP_DB, "MIN_DROP_DB": MIN_DROP_DB,
                      "VOWEL2_DB": VOWEL2_DB, "VOWEL_HF_MAX": VOWEL_HF_MAX, "VOWEL_ZCR_MAX": VOWEL_ZCR_MAX,
                      "VOWEL_DB_REL": VOWEL_DB_REL, "SLACK_S": SLACK_S,
                      "MAX_INTERVAL_S": MAX_INTERVAL_S, "MIN_INTERVAL_S": MIN_INTERVAL_S},
    }
    if a.summary_out is not None:
        a.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if any(r.get("status") == "measured" for r in out_rows) else 4


if __name__ == "__main__":
    raise SystemExit(main())

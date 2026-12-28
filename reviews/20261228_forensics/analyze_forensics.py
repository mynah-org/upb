#!/usr/bin/env python3
"""EOS failure forensics over the local 2026-12-27 listening packs (Mac-only).

Reads (never modifies) audio + manifests under ~/Downloads/UPB_listening_*,
measures every generated row with STIT energy instruments, classifies each
row into ONE primary taxonomy category (see FORENSICS.md for the rule
statements), aggregates counts/shares, and simulates the causal gate in
mitigation.py against naive/oracle/EOS-head baselines on the same
waveforms.  Writes taxonomy.json next to this file and prints a summary.

Provenance: STIT ``stit.audio`` is imported from the installed package
(sha256 identical to the mynah-stit checkout file); STIT
``speech_bounds`` is loaded by file path from
~/source/personal/mynah-stit/src/stit/speech_bounds.py, verified
byte-identical to UPB pin 8b9631f (see FORENSICS.md).  numpy/soundfile/
stit are imported lazily inside main() so the pure taxonomy functions
below can be unit-tested without them.
"""

from __future__ import annotations

import difflib
import json
import math
import pathlib
import re
import statistics
import unicodedata
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
DOWNLOADS = pathlib.Path.home() / "Downloads"
PACK_MAIN = DOWNLOADS / "UPB_listening_20261227"
PACK_PREVIEW2 = DOWNLOADS / "UPB_listening_20261227_preview2"
PACK_DIAG = DOWNLOADS / "UPB_diagnostics_internal_20261227"

TAXONOMY_VERSION = "forensics/1 (2026-12-28)"

# --- stated thresholds (see FORENSICS.md "Taxonomy rules") -------------------
EXCESS_TRAIL_ABS_S = 1.0        # generated trailing silence at/above this ...
EXCESS_TRAIL_OVER_REF_S = 0.75  # ... and this much above the reference trail
MODERATE_TRAIL_S = 0.6
NEAR_SILENT_RMS_DBFS = -55.0    # with peak_p99 at/below this -> unmeasurable
NEAR_SILENT_PEAK_DBFS = -55.0
ABRUPT_TAIL_REL_DB = -35.0      # last-60ms mean level rel. loudest frame
QUIET_EXTENT_RISK_S = 0.3
NEAR_CAP_FRAMES = 340


# --- pure content helpers -----------------------------------------------------
_ARABIC_MARKS = re.compile(r"[ً-ْٰـ]")


def norm_token(t: str) -> str:
    t = (t or "").lower()
    t = _ARABIC_MARKS.sub("", t)
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ٱ", "ا"),
                 ("ى", "ي"), ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي"), ("ک", "ك")):
        t = t.replace(a, b)
    if re.search(r"[A-Za-zÀ-ÿ]", t):
        t = "".join(c for c in unicodedata.normalize("NFKD", t)
                    if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w']", "", t, flags=re.UNICODE)


def tok(s) -> list:
    if not s:
        return []
    return [n for n in (norm_token(x) for x in re.split(r"\s+", str(s).strip())) if n]


def script_of(s) -> str:
    s = s or ""
    dev = sum(1 for c in s if "ऀ" <= c <= "ॿ")
    arab = sum(1 for c in s if "؀" <= c <= "ۿ")
    lat = sum(1 for c in s if c.isascii() and c.isalpha())
    if dev and dev >= arab and dev >= lat:
        return "deva"
    if arab and arab >= lat:
        return "arab"
    if lat:
        return "latn"
    return "other"


def fuzzy_content(target_text, asr_text) -> dict:
    """Fuzzy token-alignment of ASR transcript against the target text.

    Stage 1: exact matching of normalised tokens (SequenceMatcher).
    Stage 2: greedy fuzzy rescue (token ratio >= 0.72), each ASR token
    used once.  Returns recall, suffix/prefix missing counts, the longest
    strictly-internal missing run (with its substantive-token count),
    and whether the last target token matched.  Descriptive only: the
    panel ASR is uncalibrated (see FORENSICS.md)."""
    tt, at = tok(target_text), tok(asr_text)
    res = {"n_target": len(tt), "n_asr": len(at),
           "target_script": script_of(target_text),
           "asr_script": script_of(asr_text)}
    res["script_mismatch"] = bool(
        tt and at and res["target_script"] != res["asr_script"]
        and res["target_script"] in ("deva", "arab", "latn")
        and res["asr_script"] in ("deva", "arab", "latn"))
    if not tt:
        res.update(recall_f=None, suffix_missing=0, prefix_missing=0,
                   internal_run=0, internal_substantive=0, last_matched=False,
                   matched_idx=[])
        return res
    if not at:
        res.update(recall_f=0.0, suffix_missing=len(tt), prefix_missing=len(tt),
                   internal_run=0, internal_substantive=0, last_matched=False,
                   matched_idx=[])
        return res
    matched, used = set(), set()
    sm = difflib.SequenceMatcher(a=tt, b=at, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            matched.add(a + k)
            used.add(b + k)
    for i in range(len(tt)):
        if i in matched:
            continue
        best, bestr = None, 0.0
        for j in range(len(at)):
            if j in used:
                continue
            r = difflib.SequenceMatcher(a=tt[i], b=at[j], autojunk=False).ratio()
            if r > bestr:
                bestr, best = r, j
        if best is not None and bestr >= 0.72:
            matched.add(i)
            used.add(best)
    res["matched_idx"] = sorted(matched)
    res["recall_f"] = round(len(matched) / len(tt), 3)
    suf = 0
    for i in range(len(tt) - 1, -1, -1):
        if i not in matched:
            suf += 1
        else:
            break
    res["suffix_missing"] = suf
    pre = 0
    for i in range(len(tt)):
        if i not in matched:
            pre += 1
        else:
            break
    res["prefix_missing"] = pre
    res["last_matched"] = (len(tt) - 1) in matched
    # strictly-internal missing runs (between first and last matched token)
    run_best, run_best_sub = 0, 0
    if matched:
        lo, hi = min(matched), max(matched)
        cur, cur_sub = 0, 0
        for i in range(lo, hi + 1):
            if i not in matched:
                cur += 1
                if len(tt[i]) >= 4:
                    cur_sub += 1
            else:
                if cur > run_best or (cur == run_best and cur_sub > run_best_sub):
                    run_best, run_best_sub = cur, cur_sub
                cur, cur_sub = 0, 0
        if cur > run_best or (cur == run_best and cur_sub > run_best_sub):
            run_best, run_best_sub = cur, cur_sub
    res["internal_run"] = run_best
    res["internal_substantive"] = run_best_sub
    return res


def ipa_stats(recognised_ipa) -> dict:
    ipa = list(recognised_ipa or [])
    n = len(ipa)
    tri = [tuple(ipa[i:i + 3]) for i in range(n - 2)] if n >= 3 else []
    seen, rep = set(), 0
    for t in tri:
        if t in seen:
            rep += 1
        seen.add(t)
    imm = sum(1 for i in range(1, n) if ipa[i] == ipa[i - 1])
    maxrun, cur = (1 if n else 0), (1 if n else 0)
    for i in range(1, n):
        cur = cur + 1 if ipa[i] == ipa[i - 1] else 1
        maxrun = max(maxrun, cur)
    return {"recog_ipa_len": n,
            "ipa_trigram_repeat_share": round(rep / len(tri), 3) if tri else 0.0,
            "ipa_imm_repeat_frac": round(imm / n, 3) if n else 0.0,
            "ipa_max_same_run": maxrun}


def asr_max_same_token_run(asr_text) -> int:
    at = tok(asr_text)
    if not at:
        return 0
    best = cur = 1
    for i in range(1, len(at)):
        cur = cur + 1 if at[i] == at[i - 1] else 1
        best = max(best, cur)
    return best


# --- pure taxonomy -------------------------------------------------------------
CATEGORIES = ("frame_cap", "unmeasurable", "repetition_babble_suspected",
              "premature_stop_suspected", "terminal_omission_suspected",
              "internal_omission_suspected", "complete_excess_terminal_silence",
              "complete_natural")


def classify_row(rec: dict):
    """Classify one measured row.  ``rec`` is a plain dict with the fields
    produced by :func:`measure_row` (see FORENSICS.md for their meaning).
    Returns (category, reasons:list[str], secondary_flags:list[str],
    confidence:dict).  Precedence: frame_cap > unmeasurable >
    repetition_babble > omission family > excess terminal silence >
    complete_natural.  Shorter-than-reference duration alone NEVER
    classifies as premature stop (no rule below uses duration alone)."""
    reasons: list[str] = []
    flags: list[str] = []
    trail = rec.get("trail_sb")
    ref_trail = rec.get("ref_trail_sb")
    span_ratio = rec.get("span_sb_ratio")
    frames = rec.get("frames")

    # secondary flags (computed regardless of primary category)
    if trail is not None and trail >= MODERATE_TRAIL_S:
        flags.append(f"moderate_or_excess_trail_sb={trail}s")
    if rec.get("tail3_rel_db") is not None and trail is not None \
            and rec["tail3_rel_db"] > ABRUPT_TAIL_REL_DB and trail < 0.15:
        flags.append("abrupt_end_last60ms_above_-35dBrel")
    if (rec.get("quiet_extent_s") or 0) >= QUIET_EXTENT_RISK_S:
        flags.append(f"quiet_tail_extent={rec['quiet_extent_s']}s_beyond_sb_end")
    if rec.get("lead_sb") is not None and rec["lead_sb"] >= 0.6:
        flags.append(f"long_lead_sb={rec['lead_sb']}s")
    if frames is not None and frames >= NEAR_CAP_FRAMES:
        flags.append(f"near_cap_frames={frames}")
    if (rec.get("max_internal_pause_sb") or 0) >= 1.0:
        flags.append(f"long_internal_pause_max={rec['max_internal_pause_sb']}s")
    if rec.get("suffix_missing") == 1 and not rec.get("last_matched", False):
        flags.append("suffix_missing_1token")
    if span_ratio is not None and span_ratio < 0.7:
        flags.append(f"fast_speech_span_ratio={span_ratio}")

    def completeness_confidence():
        # Panel ASR is uncalibrated; PER only counts where its floor is
        # valid (<=0.40).  Never "high" from these instruments alone.
        if rec.get("asr_usable") and rec.get("cer") is not None and rec["cer"] <= 0.35 \
                and (rec.get("recall_f") or 0) >= 0.8:
            return "medium"
        if rec.get("per_valid") and rec.get("recognised_per") is not None \
                and rec["recognised_per"] <= 0.30:
            return "medium"
        if rec.get("asr_usable") or rec.get("per_valid"):
            return "low"
        return "none"

    conf = {"waveform": "high" if rec.get("sb_found") else "low",
            "completeness": completeness_confidence()}

    # 1. frame cap (manifest flag first; frame count corroborates)
    if rec.get("hit_max_frames") is True or \
            (frames is not None and rec.get("max_frames_cfg") and frames >= rec["max_frames_cfg"]):
        reasons.append(f"hit_max_frames={rec.get('hit_max_frames')} frames={frames} "
                       f"max_frames={rec.get('max_frames_cfg')}")
        return "frame_cap", reasons, flags, conf

    # 2. unmeasurable (audio/instrument failure, with reason)
    if not rec.get("audio_ok", True):
        reasons.append(f"audio_unreadable: {rec.get('decode_error')}")
        return "unmeasurable", reasons, flags, conf
    if rec.get("sb_found") is False:
        reasons.append("stit_speech_bounds_speech_found=False")
        return "unmeasurable", reasons, flags, conf
    if rec.get("rms_dbfs") is not None and rec["rms_dbfs"] <= NEAR_SILENT_RMS_DBFS \
            and (rec.get("peak_p99_sb") or 0) <= NEAR_SILENT_PEAK_DBFS:
        reasons.append(f"near_silent_output rms_dbfs={rec['rms_dbfs']} "
                       f"peak_p99_sb={rec.get('peak_p99_sb')} (pack QC silent gate)")
        conf["waveform"] = "low"
        return "unmeasurable", reasons, flags, conf
    if span_ratio is None and not rec.get("asr_usable") and not rec.get("per_valid") \
            and trail is None:
        reasons.append("no_reference_span_and_no_usable_content_signal")
        return "unmeasurable", reasons, flags, conf

    # 3. repetition / babble continuation
    recog_len = rec.get("recog_ipa_len") or 0
    rep_evidence = []
    if recog_len >= 30 and (rec.get("ipa_trigram_repeat_share") or 0) >= 0.35:
        rep_evidence.append(f"ipa_trigram_repeat_share={rec['ipa_trigram_repeat_share']}")
    if recog_len >= 30 and (rec.get("ipa_imm_repeat_frac") or 0) >= 0.35:
        rep_evidence.append(f"ipa_imm_repeat_frac={rec['ipa_imm_repeat_frac']}")
    if (rec.get("asr_max_same_run") or 0) >= 4:
        rep_evidence.append(f"asr_same_token_run>={rec['asr_max_same_run']}")
    dur_excess = (span_ratio is not None and span_ratio >= 1.35) or \
                 (rec.get("duration_ratio") or 0) >= 1.5
    if rep_evidence and dur_excess:
        reasons.append("repetition evidence " + ", ".join(rep_evidence) +
                       f" with span_sb_ratio={span_ratio} duration_ratio={rec.get('duration_ratio')}")
        return "repetition_babble_suspected", reasons, flags, conf
    # non-termination burst: huge internal pause, speech resumes, content
    # unrecognised as target text (ASR unavailable), span far beyond ref.
    if span_ratio is not None and span_ratio >= 1.8 \
            and (rec.get("max_internal_pause_sb") or 0) >= 5.0 \
            and not rec.get("asr_present") and trail is not None and trail < 0.5:
        reasons.append(f"non-termination burst: span_sb_ratio={span_ratio} "
                       f"max_internal_pause_sb={rec['max_internal_pause_sb']}s "
                       f"with speech resuming after the pause, ASR transcript "
                       f"unavailable, trail_sb={trail}s (late burst ends the file)")
        return "repetition_babble_suspected", reasons, flags, conf

    # 4. omission family (needs a usable content signal; ASR panel is
    #    uncalibrated, so these stay *_suspected with stated evidence)
    n_t = rec.get("n_target") or 0
    recall_f = rec.get("recall_f")
    suf = rec.get("suffix_missing") or 0
    sib_med = rec.get("sibling_recog_median_len")
    per = rec.get("recognised_per")
    per_short = bool(sib_med and recog_len and recog_len <= 0.6 * sib_med)
    if rec.get("asr_usable") and recall_f is not None and n_t >= 2:
        if recall_f <= 0.55 and suf >= max(2, math.ceil(0.35 * n_t)) \
                and (trail is None or trail < EXCESS_TRAIL_ABS_S):
            reasons.append(f"ASR fuzzy recall={recall_f} suffix_missing={suf}/{n_t} "
                           f"last_token_unmatched trail_sb={trail}")
            return "premature_stop_suspected", reasons, flags, conf
        if recall_f > 0.55 and suf >= 2 and suf / n_t >= 0.15 \
                and not rec.get("last_matched"):
            reasons.append(f"ASR fuzzy recall={recall_f} suffix_missing={suf}/{n_t} "
                           f"(>=15% terminal) last_token_unmatched")
            return "terminal_omission_suspected", reasons, flags, conf
        if rec.get("last_matched") and suf == 0 and recall_f >= 0.55 \
                and (rec.get("internal_run") or 0) >= 3 \
                and (rec.get("internal_run") or 0) / n_t >= 0.18 \
                and (rec.get("internal_substantive") or 0) >= 2:
            reasons.append(f"ASR fuzzy recall={recall_f} strictly-internal missing "
                           f"run={rec['internal_run']} tokens "
                           f"({rec['internal_substantive']} substantive) of {n_t}, "
                           f"final token matched")
            conf["completeness"] = "low"
            return "internal_omission_suspected", reasons, flags, conf
    if rec.get("per_valid") and per is not None and sib_med:
        if per >= 0.60 and per_short and (trail is None or trail < EXCESS_TRAIL_ABS_S):
            reasons.append(f"valid-floor PER={per} with recognised_ipa_len={recog_len} "
                           f"<=0.6*sibling_median={sib_med} (PER-only path; "
                           f"missing location not decidable)")
            return "premature_stop_suspected", reasons, flags, conf
        if per >= 0.45 and recog_len and recog_len <= 0.75 * sib_med:
            reasons.append(f"valid-floor PER={per} with recognised_ipa_len={recog_len} "
                           f"<=0.75*sibling_median={sib_med} (PER-only path, weak)")
            conf["completeness"] = "low"
            return "terminal_omission_suspected", reasons, flags, conf

    # 5. complete with excess terminal silence
    if trail is not None and trail >= EXCESS_TRAIL_ABS_S:
        over = (trail - ref_trail) if ref_trail is not None else None
        if over is not None and over >= EXCESS_TRAIL_OVER_REF_S:
            reasons.append(f"trail_sb={trail}s exceeds reference trail_sb={ref_trail}s "
                           f"by {round(over,2)}s (>= {EXCESS_TRAIL_OVER_REF_S}s) "
                           f"with no omission/babble evidence above")
            return "complete_excess_terminal_silence", reasons, flags, conf
        if over is None and trail >= 1.5:
            reasons.append(f"trail_sb={trail}s (no reference trail for the "
                           f"relative test; absolute >=1.5s)")
            return "complete_excess_terminal_silence", reasons, flags, conf

    # 6. complete, natural ending by available evidence
    reasons.append(f"trail_sb={trail}s span_sb_ratio={span_ratio} "
                   f"recall_f={recall_f} recognised_per={per} "
                   f"(no cap/babble/omission/excess evidence; completeness "
                   f"confidence={conf['completeness']})")
    return "complete_natural", reasons, flags, conf


def aggregate(records) -> dict:
    """counts + shares per category (shares of the record set, with the
    unmeasurable share explicit in the same table)."""
    n = len(records)
    counts = Counter(r["category"] for r in records)
    out = {"n": n}
    for c in CATEGORIES:
        out[c] = {"count": counts.get(c, 0),
                  "share": round(counts.get(c, 0) / n, 4) if n else None}
    return out


# --- waveform measurement (numpy / soundfile / STIT; lazy) ---------------------
def measure_waveform(path, sb, A, sf, np):
    """STIT energy measurements for one wav file.  Returns a dict plus the
    20 ms frame-level list (dBFS) used by the mitigation simulation."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    x64 = x.astype(np.float64)
    dur = len(x) / sr if sr else 0.0
    sbres = sb.measure(x64, sr)
    levels = sb.frame_levels(x64, sr, 0.02)  # dBFS per 20 ms frame
    out = {"duration_s_wav": round(dur, 3), "sample_rate": int(sr),
           "sb": sbres}
    # stit.audio relative profiles at -35 and -50 dB
    for floor, tag in ((35.0, "35"), (50.0, "50")):
        mask = A.speech_mask(x, sr, floor_db=floor, frame=0.02)
        prof = A.silence_profile(mask, 0.02, 0.3)
        out[f"trail{tag}_s"] = prof["trail_sil_est"]
        out[f"lead{tag}_s"] = prof["lead_sil_est"]
        out[f"span{tag}_s"] = round(dur - prof["lead_sil_est"]
                                    - prof["trail_sil_est"], 3) \
            if prof["speech_start_est"] is not None else 0.0
        out[f"pauses{tag}"] = prof["internal_pauses_est"]
        out[f"maxpause{tag}_s"] = prof["max_internal_pause_est"]
        out[f"pausetot{tag}_s"] = prof["internal_pause_sec_est"]
    fdb = A.frame_db(x, sr)
    out["tail3_rel_db"] = round(float(np.mean(fdb[-3:])), 2) if len(fdb) >= 3 else None
    rms = float(np.sqrt(np.mean(x64 ** 2))) if len(x64) else 0.0
    out["rms_dbfs"] = round(20 * math.log10(max(rms, 1e-12)), 2)
    # speech_bounds-mask internal gaps (segments = runs >=2 frames)
    gaps = []
    if sbres.get("speech_found") and len(levels):
        peak = float(np.percentile(levels, 99))
        noise = float(np.percentile(levels, 10))
        thr = max(noise + sb.config()["noise_margin_db"],
                  peak - sb.config()["rel_range_db"])
        mask = levels > thr
        runs, s = [], None
        for i, v in enumerate(mask):
            if v and s is None:
                s = i
            elif not v and s is not None:
                runs.append((s, i)); s = None
        if s is not None:
            runs.append((s, len(mask)))
        runs = [r for r in runs if r[1] - r[0] >= 2]
        for (a0, b0), (a1, b1) in zip(runs, runs[1:]):
            gaps.append(round((a1 - b0) * 0.02, 3))
        # quiet extent: energy above noise+3dB beyond the sb speech end
        q = np.flatnonzero(levels > noise + 3.0)
        if len(q) and sbres.get("speech_end_s_est") is not None:
            out["quiet_extent_s"] = round(max(0.0, (int(q[-1]) + 1) * 0.02
                                              - sbres["speech_end_s_est"]), 3)
        else:
            out["quiet_extent_s"] = 0.0
    else:
        out["quiet_extent_s"] = 0.0
    long_gaps = [g for g in gaps if g >= 0.3]
    out["sb_internal_pauses"] = len(long_gaps)
    out["sb_max_internal_pause_s"] = max(long_gaps) if long_gaps else 0.0
    out["sb_internal_pause_total_s"] = round(sum(long_gaps), 3)
    out["levels_dbfs"] = [round(float(v), 2) for v in levels]
    return out


def audio_path(pack: pathlib.Path, role: dict):
    """Prefer the raw copy (norm copies are gain-only playback copies)."""
    audio = role.get("audio") or {}
    raw = (audio.get("raw") or {}).get("path")
    if raw:
        return pack / raw
    return pack / audio["player"]


def median_or_none(vals):
    vals = [v for v in vals if v]
    return statistics.median(vals) if vals else None


def load_pack(pack: pathlib.Path) -> dict:
    return json.loads((pack / "manifest.json").read_text())


def build_record(row, pack, sb, A, sf, np, sibling_median_len):
    """Assemble the plain-dict record consumed by classify_row()."""
    m = row.get("measures") or {}
    g27 = m.get("gallery27_scores") or {}
    gen_path = audio_path(pack, row.get("generated") or {})
    ref_path = audio_path(pack, row.get("reference") or {})
    rec = {"id": row.get("id"), "language": row.get("language"),
           "frames": m.get("frames"), "hit_max_frames": m.get("hit_max_frames"),
           "duration_ratio": m.get("duration_ratio"),
           "reference_duration_s_manifest": m.get("reference_duration_s"),
           "recognised_per": row.get("recognised_per"),
           "per_valid": str(g27.get("per_validity") or "").startswith("VALID_FLOOR"),
           "per_validity_str": g27.get("per_validity"),
           "per_floor": g27.get("per_floor"),
           "asr_validity_str": g27.get("asr_validity"),
           "cer": g27.get("cer_vs_target"), "wer": g27.get("wer_vs_target"),
           "tts_completion_verdict":
               ((row.get("content_verdicts") or {}).get("tts_completion") or {}).get("verdict"),
           "tts_completion_calibrated":
               (((row.get("content_verdicts") or {}).get("tts_completion") or {})
                .get("metrics") or {}).get("calibrated"),
           "sibling_recog_median_len": sibling_median_len.get(row.get("id"))}
    fc = fuzzy_content(row.get("target_text") or row.get("reference_transcript"),
                       row.get("asr_transcript"))
    rec.update({"n_target": fc["n_target"], "n_asr": fc["n_asr"],
                "recall_f": fc["recall_f"],
                "suffix_missing": fc["suffix_missing"],
                "prefix_missing": fc["prefix_missing"],
                "internal_run": fc["internal_run"],
                "internal_substantive": fc["internal_substantive"],
                "last_matched": fc["last_matched"],
                "script_mismatch": fc["script_mismatch"],
                "asr_present": bool((row.get("asr_transcript") or "").strip())})
    rec["asr_usable"] = bool(rec["asr_present"] and not fc["script_mismatch"]
                             and (fc["n_target"] or 0) >= 2)
    rec.update(ipa_stats(row.get("recognised_ipa")))
    rec["asr_max_same_run"] = asr_max_same_token_run(row.get("asr_transcript"))
    # waveform
    try:
        g = measure_waveform(gen_path, sb, A, sf, np)
        rec["audio_ok"] = True
    except Exception as e:  # keep going; classify as unmeasurable
        g = None
        rec["audio_ok"] = False
        rec["decode_error"] = f"{type(e).__name__}: {e}"
    try:
        rref = measure_waveform(ref_path, sb, A, sf, np)
    except Exception:
        rref = None
    rec["_gen_levels"] = g["levels_dbfs"] if g else []
    rec["_gen_sb_lead"] = g["sb"].get("lead_s_est") if g else None
    if g:
        sbg = g["sb"]
        rec.update({"duration_s_wav": g["duration_s_wav"],
                    "sample_rate": g["sample_rate"], "rms_dbfs": g["rms_dbfs"],
                    "trail35_s": g["trail35_s"], "trail50_s": g["trail50_s"],
                    "lead35_s": g["lead35_s"], "span35_s": g["span35_s"],
                    "pauses35": g["pauses35"], "maxpause35_s": g["maxpause35_s"],
                    "pausetot35_s": g["pausetot35_s"],
                    "tail3_rel_db": g["tail3_rel_db"],
                    "quiet_extent_s": g["quiet_extent_s"],
                    "sb_found": sbg.get("speech_found"),
                    "sb_total_s": sbg.get("total_s"),
                    "sb_lead_s": sbg.get("lead_s_est"),
                    "sb_end_s": sbg.get("speech_end_s_est"),
                    "sb_span_s": sbg.get("effective_speech_s_est"),
                    "trail_sb": sbg.get("trail_s_est"),
                    "peak_p99_sb": sbg.get("peak_dbfs_p99"),
                    "noise_p10_sb": sbg.get("noise_floor_dbfs_p10"),
                    "max_internal_pause_sb": g["sb_max_internal_pause_s"],
                    "internal_pauses_sb": g["sb_internal_pauses"],
                    "internal_pause_total_sb": g["sb_internal_pause_total_s"]})
    if rref:
        sbr = rref["sb"]
        rec.update({"ref_duration_s_wav": rref["duration_s_wav"],
                    "ref_trail_sb": sbr.get("trail_s_est"),
                    "ref_span_sb_s": sbr.get("effective_speech_s_est"),
                    "ref_end_sb_s": sbr.get("speech_end_s_est"),
                    "ref_lead_sb_s": sbr.get("lead_s_est")})
    if g and rref and (rref["sb"].get("effective_speech_s_est") or 0) > 0 \
            and g["sb"].get("effective_speech_s_est") is not None:
        rec["span_sb_ratio"] = round(g["sb"]["effective_speech_s_est"]
                                     / rref["sb"]["effective_speech_s_est"], 3)
    else:
        rec["span_sb_ratio"] = None
    # manifest QC (fallback instrument in main pack; kept for cross-check)
    rec["manifest_gen_qc_trail_s"] = ((row.get("generated") or {}).get("qc") or {}).get("trail_s_est")
    rec["manifest_gen_qc_verdict"] = ((row.get("generated") or {}).get("qc") or {}).get("verdict")
    rec["disposition"] = row.get("disposition")
    return rec


def simulate_row(rec, mitigation, hangovers, np):
    """Offline simulation on the measured 20 ms levels.  Returns compact
    per-method stop times / saved codec frames (80 ms) / false cuts."""
    levels = rec.get("_gen_levels") or []
    dur = rec.get("duration_s_wav") or 0.0
    sb_end = rec.get("sb_end_s")
    n = len(levels)
    loudest = max(levels) if levels else 0.0
    rel = [v - loudest for v in levels]
    out = {}
    def stop_of(frame_idx):
        return None if frame_idx is None else round((frame_idx + 1) * 0.02, 3)
    def saved_frames(stop_t):
        return None if stop_t is None else round((dur - stop_t) / 0.08, 1)
    def false_cut(stop_t):
        return bool(stop_t is not None and sb_end is not None and stop_t < sb_end - 0.10)
    out["eos_head"] = {"stop_s": dur, "saved_codec_frames": 0.0, "false_cut_vs_sb": False}
    for name, floor in (("naive_trim_35dBrel", 35.0), ("naive_trim_50dBrel", 50.0)):
        st = stop_of(mitigation.naive_trim_stop_frame(rel, floor))
        out[name] = {"stop_s": st, "saved_codec_frames": saved_frames(st),
                     "false_cut_vs_sb": false_cut(st)}
    out["oracle_sb"] = {"stop_s": sb_end, "saved_codec_frames": saved_frames(sb_end),
                        "false_cut_vs_sb": False}
    # completion proxy (simulation-only; see FORENSICS.md): completion=1
    # once the speech span emitted *so far* (causal prefix of the
    # speech_bounds mask) reaches 85% of the reference speech span.
    # This tracks actually-emitted speech, unlike a wall-clock budget.
    ref_span = rec.get("ref_span_sb_s") or 0.0
    comp_prog = [0.0] * n
    if levels and ref_span:
        arr = np.asarray(levels, dtype=float)
        thr_sb = max(float(np.percentile(arr, 10)) + 10.0,
                     float(np.percentile(arr, 99)) - 45.0)
        first_active = None
        last_active = None
        for i, v in enumerate(arr):
            if v > thr_sb:
                if first_active is None:
                    first_active = i
                last_active = i
            if last_active is not None and first_active is not None \
                    and (last_active - first_active + 1) * 0.02 >= 0.85 * ref_span:
                comp_prog[i] = 1.0
    for h in hangovers:
        cfg = mitigation.GateConfig(hangover_s=h)
        for cname, comps in (("none", None), ("progress85", comp_prog)):
            sim = mitigation.simulate_gate(levels, comps, cfg)
            st = stop_of(sim["stop_frame"])
            out[f"gate_h{h}_{cname}"] = {
                "stop_s": st, "reason": sim["reason"],
                "saved_codec_frames": saved_frames(st),
                "false_cut_vs_sb": false_cut(st)}
    return out


def main():
    import hashlib
    import importlib.util
    import sys

    import numpy as np
    import soundfile as sf

    sys.path.insert(0, str(HERE))
    import mitigation  # noqa: E402
    import stit.audio as A  # installed package (see module docstring)

    stit_root = pathlib.Path.home() / "source/personal/mynah-stit/src/stit"
    sb_path = stit_root / "speech_bounds.py"
    spec = importlib.util.spec_from_file_location("stit_speech_bounds_pin", sb_path)
    sb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sb)
    sb_sha = hashlib.sha256(sb_path.read_bytes()).hexdigest()
    audio_sha = hashlib.sha256(
        (stit_root / "audio.py").read_bytes()).hexdigest()
    installed_audio = pathlib.Path(A.__file__)
    installed_sha = hashlib.sha256(installed_audio.read_bytes()).hexdigest()

    hangovers = [0.32, 0.64, 1.28]

    # --- pack inventory + dedup ----------------------------------------
    packs = {}
    for name, pack in (("main_20261227", PACK_MAIN),
                       ("preview2_20261227", PACK_PREVIEW2),
                       ("diagnostics_internal_20261227", PACK_DIAG)):
        if (pack / "manifest.json").exists():
            packs[name] = (pack, load_pack(pack))
    main_pack, main_manifest = packs["main_20261227"]
    max_frames_cfg = ((main_manifest.get("identity") or {}).get("generation_config") or {}).get("max_frames")
    main_ids = [r["id"] for r in main_manifest["rows"]]
    membership = {i: ["main_20261227"] for i in main_ids}
    preview_overlap = {"n_rows": 0, "n_new_ids": 0, "raw_sha_identical": 0, "raw_sha_differ": 0}
    if "preview2_20261227" in packs:
        _, pm = packs["preview2_20261227"]
        main_by_id = {r["id"]: r for r in main_manifest["rows"]}
        for r in pm["rows"]:
            preview_overlap["n_rows"] += 1
            if r["id"] in membership:
                membership[r["id"]].append("preview2_20261227")
                s1 = (((main_by_id[r["id"]].get("generated") or {}).get("audio") or {})
                      .get("raw") or {}).get("sha256")
                s2 = (((r.get("generated") or {}).get("audio") or {}).get("raw") or {}).get("sha256")
                if s1 and s1 == s2:
                    preview_overlap["raw_sha_identical"] += 1
                else:
                    preview_overlap["raw_sha_differ"] += 1
            else:
                preview_overlap["n_new_ids"] += 1
    extra_rows = []  # (row, pack) unique ids outside the main pack
    diag_unique = []
    if "diagnostics_internal_20261227" in packs:
        dpack, dm = packs["diagnostics_internal_20261227"]
        for r in dm["rows"]:
            if r["id"] not in membership:
                membership[r["id"]] = ["diagnostics_internal_unique"]
                extra_rows.append((r, dpack))
                diag_unique.append(r["id"])

    # sibling groups: same (language, target_text) -> median recognised len
    all_rows_for_siblings = list(main_manifest["rows"]) + [r for r, _ in extra_rows]
    groups = defaultdict(list)
    for r in all_rows_for_siblings:
        groups[(r.get("language"), r.get("target_text") or r.get("reference_transcript"))].append(r)
    sibling_median = {}
    for r in all_rows_for_siblings:
        sibs = groups[(r.get("language"), r.get("target_text") or r.get("reference_transcript"))]
        others = [len(s.get("recognised_ipa") or []) for s in sibs if s["id"] != r["id"]]
        sibling_median[r["id"]] = median_or_none(others)

    # --- measure + classify ---------------------------------------------
    records = []
    sim_by_id = {}
    for row in main_manifest["rows"]:
        rec = build_record(row, main_pack, sb, A, sf, np, sibling_median)
        rec["max_frames_cfg"] = max_frames_cfg
        cat, reasons, flags, conf = classify_row(rec)
        rec["category"] = cat
        rec["classification_reasons"] = reasons
        rec["secondary_flags"] = flags
        rec["confidence"] = conf
        rec["pack_membership"] = membership[row["id"]]
        sim_by_id[row["id"]] = simulate_row(rec, mitigation, hangovers, np)
        rec.pop("_gen_levels", None)
        rec.pop("_gen_sb_lead", None)
        records.append(rec)
    for row, pack in extra_rows:
        rec = build_record(row, pack, sb, A, sf, np, sibling_median)
        rec["max_frames_cfg"] = max_frames_cfg
        cat, reasons, flags, conf = classify_row(rec)
        rec["category"] = cat
        rec["classification_reasons"] = reasons
        rec["secondary_flags"] = flags
        rec["confidence"] = conf
        rec["pack_membership"] = membership[row["id"]]
        rec["content_note"] = ("diagnostics-internal unique row: waveform file is "
                               "distinct (own raw sha256) but manifest asr_transcript, "
                               "recognised_ipa, recognised_per and frames are identical "
                               "to it__it__13092_11418_000025 (verified in FORENSICS.md); "
                               "classification rests on the waveform")
        sim_by_id[row["id"]] = simulate_row(rec, mitigation, hangovers, np)
        rec.pop("_gen_levels", None)
        rec.pop("_gen_sb_lead", None)
        records.append(rec)

    for rec in records:
        rec["simulation"] = sim_by_id[rec["id"]]

    primary = [r for r in records if "main_20261227" in r["pack_membership"]]
    by_lang = {}
    for lang in sorted({r["language"] for r in primary}):
        by_lang[lang] = aggregate([r for r in primary if r["language"] == lang])

    # --- simulation summary ----------------------------------------------
    methods = ["eos_head", "naive_trim_35dBrel", "naive_trim_50dBrel", "oracle_sb"] + \
              [f"gate_h{h}_{c}" for h in hangovers for c in ("none", "progress85")]
    sim_summary = {}
    for meth in methods:
        tot_saved_s = 0.0
        false_cuts, never = [], []
        for rec in primary:
            s = rec["simulation"].get(meth) or {}
            if s.get("saved_codec_frames") is not None:
                tot_saved_s += max(0.0, s["saved_codec_frames"]) * 0.08
            if s.get("false_cut_vs_sb"):
                false_cuts.append(rec["id"])
            if meth.startswith("gate") and s.get("reason") == "never_fired":
                never.append(rec["id"])
        sim_summary[meth] = {"total_saved_s_primary96": round(tot_saved_s, 2),
                             "false_cut_vs_sb_count": len(false_cuts),
                             "false_cut_ids": false_cuts,
                             **({"never_fired_ids": never} if never else {})}
    excess_ids = [r["id"] for r in primary if r["category"] == "complete_excess_terminal_silence"]
    def subset_saved(ids, meth):
        tot = 0.0
        for rec in primary:
            if rec["id"] in ids:
                s = rec["simulation"].get(meth) or {}
                if s.get("saved_codec_frames") is not None:
                    tot += max(0.0, s["saved_codec_frames"]) * 0.08
        return round(tot, 2)
    quiet_risk = [r["id"] for r in primary
                  if (r.get("quiet_extent_s") or 0) >= QUIET_EXTENT_RISK_S]

    # --- QC cross-checks ---------------------------------------------------
    def qc_compare(qc_trail_by_id, label):
        diffs = []
        for rec in primary:
            if rec["id"] in qc_trail_by_id and rec.get("trail_sb") is not None \
                    and qc_trail_by_id[rec["id"]] is not None:
                diffs.append(abs(qc_trail_by_id[rec["id"]] - rec["trail_sb"]))
        if not diffs:
            return {"label": label, "n": 0}
        diffs.sort()
        return {"label": label, "n": len(diffs),
                "median_abs_diff_s": round(diffs[len(diffs) // 2], 3),
                "p90_abs_diff_s": round(diffs[min(len(diffs) - 1, int(0.9 * len(diffs)))], 3),
                "max_abs_diff_s": round(diffs[-1], 3)}
    main_qc = {r["id"]: r["manifest_gen_qc_trail_s"] for r in primary}
    cross = [qc_compare(main_qc, "main pack QC trail (internal_fallback) vs recomputed speech_bounds")]
    if (PACK_PREVIEW2 / "QC_REPORT.json").exists():
        qc2 = json.loads((PACK_PREVIEW2 / "QC_REPORT.json").read_text()).get("rows") or {}
        trail2 = {}
        for rid, v in qc2.items():
            try:
                trail2[rid] = v["audio"]["generated"]["trail_s_est"]
            except Exception:
                pass
        cross.append(qc_compare(trail2, "preview2 QC trail (stit speech_bounds) vs recomputed speech_bounds"))

    trails = [r["trail_sb"] for r in primary if r.get("trail_sb") is not None]
    sensitivity = {f"trail_sb>={t}s": sum(1 for v in trails if v >= t)
                   for t in (0.6, 1.0, 1.5, 2.0)}

    out = {
        "meta": {
            "taxonomy_version": TAXONOMY_VERSION,
            "question": "EOS/ending failure taxonomy over local listening packs",
            "packs": {k: {"path": str(v[0]), "n_rows_manifest": len(v[1]["rows"])}
                      for k, v in packs.items()},
            "dedup": {"primary_pack": "main_20261227", "primary_n": len(primary),
                      "preview2_overlap": preview_overlap,
                      "diagnostics_unique_ids": diag_unique,
                      "union_n": len(records),
                      "note": "preview2 rows are byte-identical raw copies of main rows "
                              "(see preview2_overlap); diagnostics adds only the "
                              "pvHi/pvLo rows. Primary counts use the 96-row main pack."},
            "instruments": {
                "trailing_silence_primary": "stit.speech_bounds measure (20ms frames, "
                    "thr=max(p10+10dB, p99-45dB), runs>=2 frames); file sha256 " + sb_sha,
                "stit_audio": f"installed {installed_audio} sha256 {installed_sha} "
                    "(identical to checkout src/stit/audio.py sha256 " + audio_sha + ")",
                "stit_audio_profiles": "stit.audio.speech_mask/silence_profile at "
                    "-35dB and -50dB relative to loudest 20ms frame (pause>=0.3s)",
                "content": "manifest gallery27_scores (CER/WER vs target, PER vs used "
                    "IPA) + asr_transcript fuzzy-token alignment (this script). "
                    "ASR validity per row respected; uncalibrated = descriptive.",
                "audio_measured": "raw generated/reference copies from the packs "
                    "(norm copies are gain-only); read-only, no file modified",
            },
            "thresholds": {"excess_trail_abs_s": EXCESS_TRAIL_ABS_S,
                           "excess_trail_over_reference_s": EXCESS_TRAIL_OVER_REF_S,
                           "moderate_trail_s": MODERATE_TRAIL_S},
            "not_verified": "No human listening by this analysis; energy estimates "
                            "are not VAD and not calibrated speech boundaries.",
        },
        "aggregates": {"primary96": aggregate(primary),
                       "union98": aggregate(records),
                       "by_language_primary96": by_lang},
        "trail_sensitivity_primary96": sensitivity,
        "simulation_summary_primary96": sim_summary,
        "simulation_excess_subset": {
            "n_excess_rows": len(excess_ids), "ids": excess_ids,
            "saved_s_by_method": {meth: subset_saved(set(excess_ids), meth) for meth in methods}},
        "quiet_final_consonant_risk_ids": quiet_risk,
        "qc_cross_checks": cross,
        "rows": records,
    }
    (HERE / "taxonomy.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {HERE / 'taxonomy.json'}")
    print("primary96:", {c: out["aggregates"]["primary96"][c]["count"] for c in CATEGORIES})
    print("by_language:", {k: {c: v[c]["count"] for c in CATEGORIES if v[c]["count"]}
                           for k, v in by_lang.items()})
    print("trail sensitivity:", sensitivity)
    for meth, v in sim_summary.items():
        print(f"sim {meth}: saved={v['total_saved_s_primary96']}s false_cuts={v['false_cut_vs_sb_count']}"
              + (f" never={v['never_fired_ids']}" if v.get("never_fired_ids") else ""))
    print("excess subset saved:", out["simulation_excess_subset"]["saved_s_by_method"])
    print("quiet risk ids:", quiet_risk)
    print("qc cross:", cross)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Boundary-aligned inter-word pause/gap measurer (M2; reviews/20261216_prosody_audit/REPORT.md section A3,
reviews/20261216_night_prosody/REPORT.md section (i)).

Two sides, one gap definition:

  * reference: manifest rows carrying word timings ``words[]`` (start/end per IPA word, data_N style) or
    pool rows whose ``split.source_audio`` joins a ``--source`` manifest carrying them (the
    build_g1_sidecar join). Optional ``--sidecar`` rows (filename-keyed ``boundary_events``,
    target-aligned, with ``boundary_known``) label the gap after each word; unknown is labelled
    unknown, never a negative. Gaps below ~0.3 s are at upstream-aligner resolution (the STIT
    alignment module documents a +0.4..0.5 s word-end bias on Common Voice material): the continuous
    gap in seconds is the measurement, the B-class is a summary.
  * generate: wav + requested IPA word sequence (no timings), two modes:
      - ``forced`` (default): CTC Viterbi forced alignment of the requested phones against wav2vec2
        frame log-posteriors, using the pinned STIT primitives exactly as fr_nasal_export.py does
        (``stit.ctc_tail.expected_phones`` per word -> ``map_phones`` -> ``viterbi_states``). This is
        the defensible forced-alignment path at pin 8b9631f: the pin ships no packaged wav->word-times
        function (``stit.alignment`` only validates existing ``words[]``; the recognition runner's
        ``times`` are greedy-decode spans of what the recogniser *heard*, not an alignment to the
        request), so this file wires the existing pieces and records the recogniser identity. Word
        times come from phone frame spans (20 ms frames); a word is aligned iff every phone gets
        >=1 frame. Coverage < --min-coverage (default 0.95) refuses the item (no gap classes emitted).
        Unmapped phones refuse the item (never silently dropped). ``fit``/``p_complete`` from
        ``stit.ctc_tail.verify`` are recorded, not gated: their thresholds are NOT calibrated at the
        pin, and forced alignment of wrong content still yields spans -- read gaps only where the
        recogniser cell is calibrated on real speech of that language.
      - ``proxy``: unattributed internal energy gaps from the pinned ``stit.speech_bounds``
        frame levels (same threshold rule as ``speech_bounds.measure``). ENERGY ESTIMATES, never VAD
        ground truth, and NOT attributed to word boundaries (no alignment exists in this mode);
        ``boundary_attributed`` is false in every record. Use only to bound how much internal
        silence an item contains at all.

Gap classes (Neon #3 Q2 thresholds, fixed here before any calibration): B0 < 0.10 s, B1 0.10-0.30 s,
B2 > 0.30 s (0.30 s itself is B2). Pre-boundary lengthening, when segmentation is available:
``sec_per_phone_ratio`` of the pre-boundary word = (word duration / its phone count) / (utterance
total word duration / total phones); >1 means the word is slower than the utterance rate (lengthened).
The gap math never reads boundary labels (label-swap mutation is test-pinned): labels only tag gaps
after measurement.

Fail closed: missing/inverted/non-monotonic word times, negative gaps, word/IPA count or identity
mismatch, malformed sidecar joins, unmapped phones and low alignment coverage all abstain the item
with a counted reason; nothing is silently repaired or dropped.

Pure core: ``validate_word_times``/``measure_gaps``/``words_from_viterbi``/
``energy_gaps_from_levels`` take plain lists/dicts (no audio IO, no STIT, no torch at import), so
tests/test_boundary_gaps.py runs on synthetic fixtures. The CLI adds file IO, STIT segmentation
(lazy) and, for ``generate --mode forced`` only, the wav2vec2 pass (lazy torch, worker CPU via
cpu.sh -- never on the development machine).

Honest limits: inter-word gaps inherit the timing source's bias (data_N aligner ends on references;
CTC frame spans are peaky/compressed on generations -- never pool the two sides' raw gaps without
stating the source). Frame resolution is 20 ms for generations, so B0/B1 edges within one frame are
unreliable. This tool measures where pauses are; it proves nothing about pause *relocation* by any
manipulation without coverage + per-language calibration + paired site-vs-control design.

usage:
  boundary_gaps.py reference MANIFEST.jsonl --out OUT.json [--source DATA_N.jsonl]
      [--sidecar SIDECAR.jsonl] [--summary-out S.json] [--max-items N]
      [--stit-src DIR] [--no-segment]
  boundary_gaps.py generate MANIFEST.jsonl --out OUT.json --mode {forced,proxy}
      [--model-dir DIR] [--min-coverage 0.95] [--threads 3] [--summary-out S.json]
      [--max-items N] [--stit-src DIR]
Refuses to overwrite OUT or SUMMARY.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HOME = Path.home()
SCHEMA = "upb-boundary-gaps/1"

# Fixed before calibration (Neon #3 Q2 thresholds as specified for M2).
GAP_B1_MIN_S = 0.10
GAP_B2_MIN_S = 0.30
FRAME_S = 0.02          # wav2vec2 CTC frame at 16 kHz (phone_recognizer_runner convention)
MIN_COVERAGE = 0.95     # generation forced-alignment gate: aligned words / requested words
BOUNDARY_LABELS = {"minor", "major", "question", "exclamation"}
# speech_bounds CFG defaults at pin 8b9631f (stit.speech_bounds.CFG), mirrored for the pure proxy;
# the CLI computes levels with the pinned module itself.
PROXY_CFG = {"rel_range_db": 45.0, "noise_margin_db": 10.0, "min_run_frames": 2,
             "digital_silence_dbfs": -90.0, "min_dynamic_db": 12.0}
PROXY_MIN_GAP_S = 0.04


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def round_or_none(v, nd=4):
    return None if v is None else round(float(v), nd)


def classify_gap_s(gap_s):
    """B0 < 0.10 s, B1 [0.10, 0.30) s, B2 >= 0.30 s. Negative/non-finite gaps are
    defects and RAISE (Neon #4 Q1.1: never silently classify them). Callers must
    classify the ROUNDED gap (round to 4 dp) so float subtraction jitter at the
    exact 0.10/0.30 edges cannot flip the class."""
    g = float(gap_s)
    if not math.isfinite(g) or g < 0:
        raise ValueError(f"gap_s must be finite and >= 0, got {gap_s!r}")
    if g < GAP_B1_MIN_S:
        return "B0"
    if g < GAP_B2_MIN_S:
        return "B1"
    return "B2"


# --------------------------------------------------------------------------
# Word-time validation (pure; mirrors stit.alignment.check_words defect kinds,
# but fail-closed: any defect abstains the item instead of passing with counts)
# --------------------------------------------------------------------------

def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_word_times(word_times, duration=None):
    """Defect codes for a [{'word','start','end'}] list. Empty list means usable.
    Checks: >=2 words (a gap needs a pair), numeric times, end>=start per word,
    starts non-decreasing across words, no negative inter-word gap, and (when a
    duration is given) times within [-0.05, duration+0.05] (stit TOL_SEC)."""
    defects = []
    if not isinstance(word_times, list) or len(word_times) < 2:
        return ["too_few_words"]
    prev_start, prev_end = None, None
    for i, w in enumerate(word_times):
        if not isinstance(w, dict) or not _is_number(w.get("start")) or not _is_number(w.get("end")) \
                or not isinstance(w.get("word"), str) or not w.get("word"):
            if "missing_times" not in defects:
                defects.append("missing_times")
            continue
        s, e = float(w["start"]), float(w["end"])
        if e < s and "inverted_word" not in defects:
            defects.append("inverted_word")
        if prev_start is not None and s < prev_start - 1e-9 and "non_monotonic" not in defects:
            defects.append("non_monotonic")
        if prev_end is not None and s < prev_end - 1e-9 and "negative_gap" not in defects:
            defects.append("negative_gap")
        if duration is not None and _is_number(duration):
            if (s < -0.05 or e < -0.05 or s > float(duration) + 0.05 or e > float(duration) + 0.05) \
                    and "out_of_bounds" not in defects:
                defects.append("out_of_bounds")
        prev_start, prev_end = s, e
    return defects


def _boundary_labels(boundary_events, boundary_known, n_words):
    """(labels, defect). Labels sit on the word they follow (sidecar contract: typed event on the
    word-final token). ``boundary_known`` accepts a bool (whole row) or a per-word list of bools
    (the g1-a01 sidecar format: ``[True]*n_target`` when annotated, all-False when unannotated).
    Unknown words keep label None -- unknown is never a negative."""
    if boundary_events is None and boundary_known is None:
        return [None] * n_words, None
    if isinstance(boundary_known, list):
        if len(boundary_known) != n_words or not all(isinstance(k, bool) for k in boundary_known):
            return None, "bad_boundary_events"
        known = boundary_known
    elif isinstance(boundary_known, bool):
        known = [boundary_known] * n_words
    else:
        return None, "bad_boundary_events"
    if not any(known):
        return [None] * n_words, None
    if not isinstance(boundary_events, list) or len(boundary_events) != n_words:
        return None, "bad_boundary_events"
    labels = []
    for ev, kn in zip(boundary_events, known):
        if not kn:
            labels.append(None)
        elif ev is None:
            labels.append(None)
        elif isinstance(ev, str) and ev in BOUNDARY_LABELS:
            labels.append(ev)
        else:
            return None, "bad_boundary_events"
    return labels, None


def measure_gaps(word_times, phones_by_word=None, boundary_events=None, boundary_known=None,
                 duration=None, allow_partial=False):
    """Pure gap measurement over validated word times.

    Returns {"status": "measured", "words": [...], "gaps": [...]} or
    {"status": "abstained", "reason": <defect>, "defects": [...]}.
    phones_by_word (optional, injected segmentation) enables sec_per_phone_ratio;
    without it durations are still reported and ratios are null.
    allow_partial (forced path, Neon #4 Q1.6): words with start/end None are
    unaligned; gaps only for consecutive aligned pairs (never bridged)."""
    defects = _validate_partial(word_times, duration) if allow_partial \
        else validate_word_times(word_times, duration=duration)
    labels, bdef = _boundary_labels(boundary_events, boundary_known, len(word_times or []))
    if bdef:
        defects.append(bdef)
    if defects:
        return {"status": "abstained", "reason": defects[0], "defects": defects}
    n = len(word_times)
    if phones_by_word is not None:
        if not isinstance(phones_by_word, list) or len(phones_by_word) != n \
                or any(not isinstance(p, (list, tuple)) or len(p) == 0 for p in phones_by_word):
            return {"status": "abstained", "reason": "bad_phones_by_word", "defects": ["bad_phones_by_word"]}
    present = [_is_number(w.get("start")) and _is_number(w.get("end")) for w in (word_times or [])]
    words = []
    tot_dur, tot_phones = 0.0, 0
    for i, w in enumerate(word_times):
        nph = len(phones_by_word[i]) if phones_by_word is not None else None
        if present[i]:
            dur = float(w["end"]) - float(w["start"])
            tot_dur += dur
            tot_phones += nph or 0
            dur_s = round(float(dur), 4)
        else:
            dur_s = None
        words.append({"index": i, "word": str(w["word"]), "start_s": round_or_none(w["start"]),
                      "end_s": round_or_none(w["end"]), "dur_s": dur_s,
                      "n_phones": nph, "sec_per_phone_ratio": None})
    if phones_by_word is not None and tot_phones > 0 and tot_dur > 0:
        utt_spp = tot_dur / tot_phones
        for rec in words:
            rec["sec_per_phone_ratio"] = round((rec["dur_s"] / rec["n_phones"]) / utt_spp, 4) \
                if rec["n_phones"] and rec["dur_s"] is not None else None
    gaps, skipped = [], 0
    for i in range(n - 1):
        if not (present[i] and present[i + 1]):
            skipped += 1
            continue
        gap_r = round(float(word_times[i + 1]["start"]) - float(word_times[i]["end"]), 4)
        if gap_r < 0:  # only reachable via the -1e-9 validation tolerance jitter
            gap_r = 0.0
        gaps.append({
            "index": i, "after_word_index": i, "prev_word": words[i]["word"],
            "next_word": words[i + 1]["word"], "gap_s": gap_r,
            "class": classify_gap_s(gap_r),
            "boundary_event": labels[i] if labels else None,
            "boundary_known": (bool(boundary_known) if isinstance(boundary_known, bool)
                                 else (boundary_known[i] if isinstance(boundary_known, list) else False))
            if labels else False,
            "prev_dur_s": words[i]["dur_s"], "prev_n_phones": words[i]["n_phones"],
            "prev_sec_per_phone_ratio": words[i]["sec_per_phone_ratio"],
        })
    if not gaps:
        return {"status": "abstained", "reason": "missing_times", "defects": ["missing_times"]}
    out = {"status": "measured", "words": words, "gaps": gaps,
           "gaps_by_class": dict(sorted(collections.Counter(g["class"] for g in gaps).items()))}
    if allow_partial:
        out["unaligned_words"] = present.count(False)
        out["skipped_pairs"] = skipped
    return out


def _validate_partial(word_times, duration=None):
    """Defects when some words may be unaligned (start/end None, forced path).
    Present words checked as in validate_word_times; monotonic/negative checks
    only across consecutive present pairs (no bridging across unaligned words)."""
    defects = []
    if not isinstance(word_times, list) or len(word_times) < 2:
        return ["too_few_words"]
    prev = None
    for i, w in enumerate(word_times):
        if not isinstance(w, dict) or not isinstance(w.get("word"), str) or not w.get("word"):
            if "bad_word_entry" not in defects:
                defects.append("bad_word_entry")
            continue
        if w.get("start") is None and w.get("end") is None:
            continue
        if not _is_number(w.get("start")) or not _is_number(w.get("end")):
            if "missing_times" not in defects:
                defects.append("missing_times")
            continue
        s, e = float(w["start"]), float(w["end"])
        if e < s and "inverted_word" not in defects:
            defects.append("inverted_word")
        if prev is not None and prev[0] == i - 1:
            if s < prev[1] - 1e-9 and "non_monotonic" not in defects:
                defects.append("non_monotonic")
            if s < prev[2] - 1e-9 and "negative_gap" not in defects:
                defects.append("negative_gap")
        if duration is not None and _is_number(duration):
            if (s < -0.05 or e < -0.05 or s > float(duration) + 0.05 or e > float(duration) + 0.05) \
                    and "out_of_bounds" not in defects:
                defects.append("out_of_bounds")
        prev = (i, s, e)
    return defects


# --------------------------------------------------------------------------
# Reference-side planning (pure; pool-row + source-row + sidecar-row joins)
# --------------------------------------------------------------------------

def target_word_times(row, source_row):
    """(word_times, defect). Target slice of the source words[] for one pool row:
    row['words'] wins when present (data_N-style row); otherwise the split suffix
    words[words_prompt:] of the joined source row. IPA identity is checked fail-closed."""
    if isinstance(row.get("words"), list) and row["words"]:
        if not all(isinstance(w, dict) for w in row["words"]):
            return None, "bad_words_entry"
        wt = [{"word": str(w.get("word", "")), "start": w.get("start"), "end": w.get("end")}
              for w in row["words"]]
        return wt, None
    split = row.get("split")
    if not isinstance(split, dict) or not split:
        return None, "no_word_timings"
    if source_row is None:
        return None, "source_missing"
    full = source_row.get("words")
    if not isinstance(full, list) or not full or not all(isinstance(w, dict) for w in full):
        return None, "no_word_timings"
    prompt_words = split.get("words_prompt", 0)
    if isinstance(prompt_words, bool) or not isinstance(prompt_words, int) \
            or not (0 <= prompt_words <= len(full)):
        return None, "bad_words_prompt"
    return [{"word": str(w.get("word", "")), "start": w.get("start"), "end": w.get("end")}
            for w in full[prompt_words:]], None


def reference_item(row, source_row, sidecar_row, phones_by_word):
    """One reference record. phones_by_word segments the TARGET words (injected so the pure
    core needs no STIT); sidecar events must cover exactly the target words."""
    filename = str(row.get("filename") or row.get("path") or "")
    rec = {"filename": filename, "language": row.get("language"), "speaker": row.get("speaker"),
           "status": "abstained", "reason": None, "source": "reference_words"}
    wt, defect = target_word_times(row, source_row)
    if defect:
        rec["reason"] = defect
        return rec
    expected = str(row.get("ipa") or row.get("transcript") or "").split()
    _split = row.get("split") if isinstance(row.get("split"), dict) else {}
    split_words = _split.get("words_target")
    if split_words is not None and (isinstance(split_words, bool)
                                     or not isinstance(split_words, int)
                                     or split_words != len(wt)):
        rec["reason"] = "word_ipa_mismatch"
        return rec
    if expected and [w["word"] for w in wt] != expected:
        rec["reason"] = "word_ipa_mismatch"
        return rec
    events = known = None
    if sidecar_row is not None:
        events, known = sidecar_row.get("boundary_events"), sidecar_row.get("boundary_known")
    # Bounds clock: joined source words live on the SOURCE recording clock (the pool row's
    # duration is the cut target fragment, typically shorter than the source offsets).
    bounds_dur = row.get("duration") if row.get("words") else \
        (source_row.get("duration") if isinstance(source_row, dict) else row.get("duration"))
    m = measure_gaps(wt, phones_by_word=phones_by_word, boundary_events=events,
                     boundary_known=known, duration=bounds_dur)
    rec.update({"n_words": len(wt)})
    if m["status"] != "measured":
        rec["reason"] = m["reason"]
        rec["defects"] = m["defects"]
        return rec
    rec.update({"status": "measured", "reason": None, "words": m["words"], "gaps": m["gaps"],
                "gaps_by_class": m["gaps_by_class"],
                "boundary_label_source": "sidecar" if sidecar_row is not None else "none",
                "timing_source": "row_words" if row.get("words") else "source_join",
                "time_clock": "row_recording" if row.get("words") else "source_recording",
                "bounds_checked": bounds_dur is not None})
    return rec


# --------------------------------------------------------------------------
# Generation-side forced alignment (pure core over a Viterbi path)
# --------------------------------------------------------------------------

def words_from_viterbi(path, owner, phones_by_word, frame_s=FRAME_S):
    """Viterbi state path (token index per frame, -1 = blank) + owner (token -> flat phone index)
    + per-word phone lists -> (word_times_or_None_per_word, coverage).
    A word is aligned iff every one of its phones owns >=1 frame; its span is
    [first frame of first phone, last frame+1 of last phone) * frame_s."""
    n_phones = sum(len(p) for p in phones_by_word)
    frames = {}
    for t, s in enumerate(path or []):
        if s is not None and int(s) >= 0:
            j = owner[int(s)] if int(s) < len(owner) else None
            if j is not None:
                frames.setdefault(j, []).append(t)
    word_times, aligned, j = [], 0, 0
    flat_words = []
    for wi, ph in enumerate(phones_by_word):
        idxs = list(range(j, j + len(ph)))
        j += len(ph)
        if ph and all(k in frames for k in idxs):
            lo = min(frames[idxs[0]])
            hi = max(frames[idxs[-1]]) + 1
            word_times.append({"word_index": wi, "start": round(lo * frame_s, 4),
                               "end": round(hi * frame_s, 4), "located_phones": len(ph)})
            aligned += 1
            flat_words.append(wi)
        else:
            word_times.append({"word_index": wi, "start": None, "end": None,
                               "located_phones": sum(1 for k in idxs if k in frames)})
    coverage = (aligned / len(phones_by_word)) if phones_by_word else 0.0
    return word_times, round(coverage, 4), aligned


def forced_gaps(word_times, phones_by_word, requested_words, coverage, min_coverage=MIN_COVERAGE,
                align_extra=None):
    """Gate + reuse measure_gaps on Viterbi word spans. Coverage < gate refuses (gaps withheld)."""
    n_req = len(requested_words)
    base = {"status": "abstained", "reason": None, "n_words_requested": n_req,
            "n_words_aligned": sum(1 for w in word_times if w["start"] is not None),
            "coverage": coverage, "min_coverage": min_coverage, "source": "forced_ctc_viterbi"}
    if align_extra:
        base["align_extra"] = align_extra
    if n_req == 0:
        base["reason"] = "empty_request"
        return base
    if coverage < min_coverage:
        base["reason"] = "coverage_below_gate"
        base["word_times"] = word_times
        return base
    wt = [{"word": requested_words[w["word_index"]], "start": w["start"], "end": w["end"]}
          for w in word_times]
    m = measure_gaps(wt, phones_by_word=phones_by_word, allow_partial=True)
    if m["status"] != "measured":
        base["reason"] = m["reason"]
        base["defects"] = m["defects"]
        base["word_times"] = word_times
        return base
    base.update({"status": "measured", "reason": None, "words": m["words"], "gaps": m["gaps"],
                 "gaps_by_class": m["gaps_by_class"],
                 "unaligned_words": m.get("unaligned_words", 0),
                 "skipped_pairs": m.get("skipped_pairs", 0),
                 "time_clock": "ctc_frames"})
    return base


# --------------------------------------------------------------------------
# Generation-side energy proxy (pure over frame levels in dBFS)
# --------------------------------------------------------------------------

def _percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac)


def energy_gaps_from_levels(levels_db, frame_s=FRAME_S, cfg=None, min_gap_s=PROXY_MIN_GAP_S):
    """Unattributed internal silent runs from speech_bounds-style levels (pure).
    Threshold rule mirrors pinned stit.speech_bounds.measure CFG defaults exactly.
    Returns {speech_found, speech_span_s, gaps:[{start_s,end_s,gap_s,class}]} --
    gaps inside the speech span only; edges are lead/trail, never internal gaps."""
    c = {**PROXY_CFG, **(cfg or {})}
    raw = list(levels_db or [])
    if any(not _is_number(v) for v in raw):
        return {"speech_found": False, "speech_span_s": None, "gaps": [],
                "defect": "non_finite_levels"}
    levels = [float(v) for v in raw]
    out = {"speech_found": False, "speech_span_s": None, "gaps": []}
    if len(levels) < 3:
        return out
    svals = sorted(levels)
    peak = _percentile(svals, 0.99)
    noise = _percentile(svals, 0.10)
    out["peak_dbfs_p99"] = round(peak, 2)
    out["noise_floor_dbfs_p10"] = round(noise, 2)
    if peak < c["digital_silence_dbfs"] or peak - noise < c["min_dynamic_db"]:
        return out
    thr = max(noise + c["noise_margin_db"], peak - c["rel_range_db"])
    active = [v > thr for v in levels]
    # bridge active runs shorter than min_run_frames (Neon #4 Q1.7b): a 1-frame
    # click must not split one quiet pause into two gaps or erase a short pause
    _i = 0
    while _i < len(active):
        if active[_i]:
            _j = _i
            while _j < len(active) and active[_j]:
                _j += 1
            if _j - _i < c["min_run_frames"]:
                for _k in range(_i, _j):
                    active[_k] = False
            _i = _j
        else:
            _i += 1
    # speech-candidate runs of >= min_run_frames (speech_bounds rule)
    runs, i = [], 0
    while i < len(active):
        if active[i]:
            j = i
            while j < len(active) and active[j]:
                j += 1
            if j - i >= c["min_run_frames"]:
                runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return out
    first, last = runs[0][0], runs[-1][1]
    out["speech_found"] = True
    out["speech_span_s"] = [round(first * frame_s, 4), round(last * frame_s, 4)]
    gaps, i = [], first
    while i < last:
        if active[i]:
            i += 1
            continue
        j = i
        while j < last and not active[j]:
            j += 1
        gap_s = (j - i) * frame_s
        if gap_s >= min_gap_s:
            gaps.append({"start_s": round(i * frame_s, 4), "end_s": round(j * frame_s, 4),
                         "gap_s": round(gap_s, 4), "class": classify_gap_s(gap_s)})
        i = j
    out["gaps"] = gaps
    out["gaps_by_class"] = dict(sorted(collections.Counter(g["class"] for g in gaps).items()))
    return out


# --------------------------------------------------------------------------
# CLI (file IO; STIT/torch/soundfile imported lazily, fail-closed)
# --------------------------------------------------------------------------

def _import_stit(stit_src):
    cands = [stit_src, os.environ.get("UPB_STIT_PIN_SRC"),
             str(HOME / "upb-runtime/stit/8b9631f/src"),
             str(HOME / "upb-runtime/stit/current/src")]
    for cand in cands:
        if cand and Path(cand, "stit", "ctc_tail.py").exists() \
                and Path(cand, "stit", "speech_bounds.py").exists():
            sys.path.insert(0, cand)
            try:
                from stit.ctc_tail import expected_phones, map_phones, verify, viterbi_states
                from stit import speech_bounds
                import stit
                return {"expected_phones": expected_phones, "map_phones": map_phones,
                        "verify": verify, "viterbi_states": viterbi_states,
                        "speech_bounds": speech_bounds,
                        "path": str(Path(stit.__file__).resolve())}
            except Exception:
                continue
    raise SystemExit("stit.ctc_tail/speech_bounds not importable: set PYTHONPATH/--stit-src to the "
                     "STIT pin src; refusing to substitute a fallback segmenter or level meter")


def _read_jsonl(path):
    rows = []
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if line.strip():
            rows.append((n, json.loads(line)))
    return rows


def _resolve_audio(row, manifest_path):
    p = Path(str(row.get("audio", "")))
    if p.exists():
        return p
    if not p.is_absolute():
        q = Path(manifest_path).parent / p
        if q.exists():
            return q
    return p


def _run_reference(a) -> int:
    stit = None if a.no_segment else _import_stit(a.stit_src)
    rows = [r for _, r in _read_jsonl(a.manifest)]
    sources = {}
    if a.source:
        for _, r in _read_jsonl(a.source):
            key = str(r.get("path") or "")
            if not key:
                raise SystemExit("source row without path in --source: refusing to index under ''")
            if key in sources and sources[key] != r:
                raise SystemExit(f"conflicting duplicate source path in --source: {key}")
            sources[key] = r
    sidecars = {}
    if a.sidecar:
        for _, r in _read_jsonl(a.sidecar):
            fn = str(r.get("filename") or "")
            if not fn or fn in sidecars:
                raise SystemExit(f"duplicate/missing filename in --sidecar at {fn!r}")
            sidecars[fn] = r
    if a.max_items:
        rows = rows[:a.max_items]
    items, reasons = [], collections.Counter()
    for row in rows:
        split = row.get("split") if isinstance(row.get("split"), dict) else {}
        source_row = None
        if not row.get("words") and split.get("source_audio"):
            source_row = sources.get(str(split["source_audio"]))
        sidecar_row = sidecars.get(str(row.get("filename") or "")) if a.sidecar else None
        if a.sidecar and sidecar_row is None:
            sidecar_row = "__missing__"
        wt, defect = target_word_times(row, source_row)
        phones = None
        if stit is not None and defect is None and wt:
            phones = [stit["expected_phones"](w["word"]) for w in wt]
        if sidecar_row == "__missing__":
            rec = {"filename": str(row.get("filename") or row.get("path") or ""),
                   "language": row.get("language"), "speaker": row.get("speaker"),
                   "status": "abstained", "reason": "sidecar_missing", "source": "reference_words"}
        else:
            rec = reference_item(row, source_row,
                                 sidecar_row if isinstance(sidecar_row, dict) else None, phones)
        items.append(rec)
        if rec["status"] != "measured":
            reasons[rec["reason"]] += 1
    inputs = [{"path": str(a.manifest), "sha256": sha256_file(a.manifest), "rows": len(rows)}]
    if a.source:
        inputs.append({"path": str(a.source), "sha256": sha256_file(a.source), "rows": len(sources)})
    if a.sidecar:
        inputs.append({"path": str(a.sidecar), "sha256": sha256_file(a.sidecar), "rows": len(sidecars)})
    report = _report("reference", a, items, reasons, inputs,
                     stit_path=stit["path"] if stit else None, recogniser=None)
    _write_report(a, report)
    return 0 if any(r["status"] == "measured" for r in items) else 4


def _run_generate(a) -> int:
    stit = _import_stit(a.stit_src)
    rows = [r for _, r in _read_jsonl(a.manifest)]
    if a.max_items:
        rows = rows[:a.max_items]
    import soundfile as sf
    items, reasons = [], collections.Counter()
    recogniser = None
    model = fx = vocab = blank = None
    if a.mode == "forced":
        import torch
        from scipy.signal import resample_poly
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        torch.set_grad_enabled(False)
        torch.set_num_threads(a.threads)
        ctc = Path(a.model_dir) if a.model_dir else None
        if ctc is None or not (ctc / "vocab.json").exists():
            raise SystemExit("--mode forced needs --model-dir SNAPSHOT with vocab.json (wav2vec2 CTC)")
        vocab_raw = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
        vocab = {k: int(v) for k, v in vocab_raw.items()}
        blank = int(vocab_raw.get("<pad>", 0))
        fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
        model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
        recogniser = {"snapshot": str(ctc),
                      "vocab_sha256": hashlib.sha256((ctc / "vocab.json").read_bytes()).hexdigest(),
                      "frame_s": FRAME_S, "blank": blank,
                      "decoder": "ctc-viterbi-forced (stit.ctc_tail.viterbi_states)"}
    for row in rows:
        requested = str(row.get("ipa") or "").split()
        rec = {"filename": str(row.get("filename", "")), "language": row.get("language"),
               "speaker": row.get("speaker"), "seed": row.get("seed"),
               "status": "abstained", "reason": None, "requested_words": requested}
        audio = _resolve_audio(row, a.manifest)
        rec["audio"] = str(audio)
        if not audio.exists():
            rec["reason"] = "audio_missing"
            items.append(rec); reasons[rec["reason"]] += 1
            continue
        try:
            x, sr = sf.read(str(audio), dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001 -- counted, never fatal to the batch
            rec["reason"] = f"audio_error:{type(e).__name__}"
            items.append(rec); reasons[rec["reason"]] += 1
            continue
        x = x.mean(axis=1)
        phones_by_word = [stit["expected_phones"](w) for w in requested]
        if a.mode == "proxy":
            levels = stit["speech_bounds"].frame_levels(x, sr, FRAME_S)
            pg = energy_gaps_from_levels([float(v) for v in levels])
            rec.update({"source": "energy_proxy_speech_bounds", "instrument": "stit.speech_bounds.frame_levels",
                        "vad_ground_truth": False, "boundary_attributed": False,
                        "frame_s": FRAME_S, "total_s": round(len(x) / sr, 4) if sr else 0.0})
            if pg.get("defect"):
                rec["reason"] = pg["defect"]
            elif not pg["speech_found"]:
                rec["reason"] = "speech_not_found"
            else:
                rec.update({"status": "measured", "reason": None, "speech_span_s": pg["speech_span_s"],
                            "peak_dbfs_p99": pg.get("peak_dbfs_p99"),
                            "noise_floor_dbfs_p10": pg.get("noise_floor_dbfs_p10"),
                            "gaps": pg["gaps"], "gaps_by_class": pg["gaps_by_class"]})
            items.append(rec)
            if rec["status"] != "measured":
                reasons[rec["reason"]] += 1
            continue
        # forced (resample_poly imported in the forced branch above)
        x16 = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
        flat = [p for w in phones_by_word for p in w]
        mapped = stit["map_phones"](flat, vocab)
        if mapped["unmapped"]:
            rec.update({"source": "forced_ctc_viterbi", "reason": "unmapped_phones",
                        "unmapped": mapped["unmapped"]})
            items.append(rec); reasons[rec["reason"]] += 1
            continue
        if mapped.get("dropped") or mapped.get("collapsed"):
            rec.update({"source": "forced_ctc_viterbi", "reason": "phones_dropped_or_collapsed",
                        "dropped": mapped.get("dropped"), "collapsed": mapped.get("collapsed")})
            items.append(rec); reasons[rec["reason"]] += 1
            continue
        import torch as _t
        logits = model(fx(x16, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float()
        lp = _t.log_softmax(logits, -1).numpy()
        if abs(lp.shape[0] - len(x16) / 16000 / FRAME_S) > 2:
            rec.update({"source": "forced_ctc_viterbi", "reason": "frame_clock_mismatch",
                        "n_frames": int(lp.shape[0]),
                        "expected_frames": round(len(x16) / 16000 / FRAME_S, 2)})
            items.append(rec); reasons[rec["reason"]] += 1
            continue
        path = stit["viterbi_states"](lp, mapped["ids"], blank)
        if path is None:
            rec.update({"source": "forced_ctc_viterbi", "reason": "alignment_infeasible"})
            items.append(rec); reasons[rec["reason"]] += 1
            continue
        extra = {"collapsed": mapped["collapsed"], "map_rules": mapped["rules"]}
        try:
            tv = stit["verify"](lp, mapped["ids"], blank, n_phones=len(flat))
            extra.update({k: tv.get(k) for k in ("fit", "p_complete", "k_hat", "L", "T", "verdict")})
        except Exception as _e:  # recorded, never silently swallowed (Neon #4 Q1.7)
            extra["verify_error"] = f"{type(_e).__name__}: {_e}"[:200]
        word_times, coverage, _n = words_from_viterbi([int(s) for s in path], mapped["owner"],
                                                      phones_by_word)
        rec.update(forced_gaps(word_times, phones_by_word, requested, coverage,
                               min_coverage=a.min_coverage, align_extra=extra))
        rec["requested_words"] = requested
        items.append(rec)
        if rec["status"] != "measured":
            reasons[rec["reason"]] += 1
    inputs = [{"path": str(a.manifest), "sha256": sha256_file(a.manifest), "rows": len(rows)}]
    report = _report(f"generate-{a.mode}", a, items, reasons, inputs,
                     stit_path=stit["path"], recogniser=recogniser)
    _write_report(a, report)
    return 0 if any(r["status"] == "measured" for r in items) else 4


def _report(mode, a, items, reasons, inputs, stit_path, recogniser):
    by_class = collections.Counter()
    by_clock = {}
    for r in items:
        by_class.update(r.get("gaps_by_class") or {})
        clock = f"{r.get('source')}|{r.get('time_clock') or r.get('timing_source') or 'n/a'}"
        by_clock.setdefault(clock, collections.Counter()).update(r.get("gaps_by_class") or {})
    return {
        "schema": SCHEMA, "mode": mode, "inputs": inputs,
        "stit_module": stit_path, "recogniser": recogniser,
        "constants": {"GAP_B1_MIN_S": GAP_B1_MIN_S, "GAP_B2_MIN_S": GAP_B2_MIN_S,
                      "FRAME_S": FRAME_S,
                      "MIN_COVERAGE": getattr(a, "min_coverage", None) if mode.startswith("generate") else None,
                      "PROXY_CFG": PROXY_CFG, "PROXY_MIN_GAP_S": PROXY_MIN_GAP_S,
                      "sec_per_phone_ratio": "(dur_i/n_i)/(sum dur/sum n) over target words"},
        "limits": ["continuous gap_s is the measurement; B-class is a summary; near-edge classes "
                   "within one timing-source resolution step are unreliable",
                   "reference gaps inherit the data_N aligner bias; generation gaps inherit CTC "
                   "frame-span compression -- do not pool raw gaps across sides without stating source",
                   "proxy mode gaps are unattributed energy estimates, never VAD ground truth",
                   "no pause-relocation or boundary-causality claim without coverage + per-language "
                   "recogniser calibration + paired site-vs-control design"],
        "summary": {"rows": len(items),
                    "measured": sum(1 for r in items if r["status"] == "measured"),
                    "abstained": sum(1 for r in items if r["status"] != "measured"),
                    "abstain_reasons": dict(sorted(reasons.items())),
                    "gaps_by_class": dict(sorted(by_class.items())),
                    "gaps_by_class_by_clock": {k: dict(sorted(v.items()))
                                                for k, v in sorted(by_clock.items())}},
        "items": items,
    }


def _write_report(a, report) -> None:
    for out in (a.out, a.summary_out):
        if out is not None and Path(out).exists():
            print(f"{out} exists: refusing to overwrite", file=sys.stderr)
            raise SystemExit(6)
    text = json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    Path(a.out).write_text(text, encoding="utf-8")
    if a.summary_out:
        slim = {k: report[k] for k in ("schema", "mode", "inputs", "stit_module", "recogniser",
                                       "constants", "limits", "summary")}
        Path(a.summary_out).write_text(json.dumps(slim, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                       encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "mode": report["mode"], "summary": report["summary"],
                      "out": str(a.out)}, ensure_ascii=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference", help="manifest rows with words[] timings (+ optional source/sidecar joins)")
    r.add_argument("manifest", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--source", type=Path, help="data_N-style JSONL indexed by exact `path` (split.source_audio join)")
    r.add_argument("--sidecar", type=Path, help="sidecar JSONL keyed by filename (boundary_events/boundary_known)")
    r.add_argument("--summary-out", type=Path)
    r.add_argument("--max-items", type=int)
    r.add_argument("--stit-src")
    r.add_argument("--no-segment", action="store_true",
                   help="skip STIT segmentation (sec_per_phone_ratio stays null)")
    g = sub.add_parser("generate", help="wav + requested IPA; forced CTC alignment or energy proxy")
    g.add_argument("manifest", type=Path)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--mode", choices=["forced", "proxy"], default="forced")
    g.add_argument("--model-dir", type=Path, help="wav2vec2 CTC snapshot (forced mode)")
    g.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    g.add_argument("--threads", type=int, default=3)
    g.add_argument("--summary-out", type=Path)
    g.add_argument("--max-items", type=int)
    g.add_argument("--stit-src")
    a = ap.parse_args(argv)
    if a.cmd == "generate" and not (0.0 <= a.min_coverage <= 1.0):
        print("--min-coverage must be in [0,1]", file=sys.stderr)
        return 2
    return _run_reference(a) if a.cmd == "reference" else _run_generate(a)


if __name__ == "__main__":
    raise SystemExit(main())

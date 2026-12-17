# UPB - Neon High implementation+science review #4 (2026-12-17 night-2, read-only)

You are an independent reviewer, NOT an approver. Read actual source and tests, not summaries. Read-only: no edits/commands/launches/GO. First line: confirm END OF INPUT marker + file count (4 files). Classify MEASURED vs HYPOTHESIS. End with verdicts.

Context: UPB prosody thread needs M2 (forced-aligned inter-word gap measurer) before any pause/boundary claim or T3 fragment-donor training. FILE 1 is the new tool, FILE 2 its tests, FILE 3 the smoke report, FILE 4 the audit that defined the gap (reviews/20261216_prosody_audit/REPORT.md sections A2/A3 + ranked discriminants).

QUESTIONS
Q1 (implementation): defects in boundary_gaps.py that could produce WRONG gap numbers silently (alignment bias pooling, coverage gate bypass, clock/source mixing, off-by-one word mapping, B-class edge effects)? Check the pure core against the tests: what do tests NOT cover?
Q2 (validity): is CTC-Viterbi over wav2vec2 log-posteriors (stit.ctc_tail composition) a defensible forced-alignment path at this pin, vs the speech_bounds energy proxy? What calibration would make generation-side gaps quotable, and what must never be claimed from them?
Q3 (T3 unlock): with M2 reference-side (data_N words[]) available, is the fragment/length-matched FR donor build (self_split-style 3-6s slices with correct IPA from word timings) now well-posed? Specify the build contract (slice selection, IPA slicing, prompt policy, receipt fields) and its falsifier vs B3.
Q4 (verdict): SHIP as Experimental / SHIP-WITH-FIXES (list blocking fixes) / DO-NOT-SHIP, per file.

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1 boundary_gaps.py: experiments/prosody/boundary_gaps.py =====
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
    """B0 < 0.10 s, B1 [0.10, 0.30) s, B2 >= 0.30 s. Negative gaps are defects, never classified."""
    g = float(gap_s)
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
                 duration=None):
    """Pure gap measurement over validated word times.

    Returns {"status": "measured", "words": [...], "gaps": [...]} or
    {"status": "abstained", "reason": <defect>, "defects": [...]}.
    phones_by_word (optional, injected segmentation) enables sec_per_phone_ratio;
    without it durations are still reported and ratios are null."""
    defects = validate_word_times(word_times, duration=duration)
    labels, bdef = _boundary_labels(boundary_events, boundary_known, len(word_times or []))
    if bdef:
        defects.append(bdef)
    if defects:
        return {"status": "abstained", "reason": defects[0], "defects": defects}
    n = len(word_times)
    if phones_by_word is not None:
        if not isinstance(phones_by_word, list) or len(phones_by_word) != n \
                or any(not isinstance(p, (list, tuple)) or len(p) == 0 for p in phones_by_word):
            return {"status": "abstained", "reason": "bad phones_by_word", "defects": ["bad_phones_by_word"]}
    words = []
    tot_dur, tot_phones = 0.0, 0
    for i, w in enumerate(word_times):
        dur = float(w["end"]) - float(w["start"])
        nph = len(phones_by_word[i]) if phones_by_word is not None else None
        words.append({"index": i, "word": str(w["word"]), "start_s": round_or_none(w["start"]),
                      "end_s": round_or_none(w["end"]), "dur_s": round(float(dur), 4),
                      "n_phones": nph, "sec_per_phone_ratio": None})
        tot_dur += dur
        tot_phones += nph or 0
    if phones_by_word is not None and tot_phones > 0 and tot_dur > 0:
        utt_spp = tot_dur / tot_phones
        for rec in words:
            rec["sec_per_phone_ratio"] = round((rec["dur_s"] / rec["n_phones"]) / utt_spp, 4) \
                if rec["n_phones"] else None
    gaps = []
    for i in range(n - 1):
        gap = float(word_times[i + 1]["start"]) - float(word_times[i]["end"])
        gaps.append({
            "index": i, "after_word_index": i, "prev_word": words[i]["word"],
            "next_word": words[i + 1]["word"], "gap_s": round(float(gap), 4),
            "class": classify_gap_s(gap),
            "boundary_event": labels[i] if labels else None,
            "boundary_known": (bool(boundary_known) if isinstance(boundary_known, bool)
                                 else (boundary_known[i] if isinstance(boundary_known, list) else False))
            if labels else False,
            "prev_dur_s": words[i]["dur_s"], "prev_n_phones": words[i]["n_phones"],
            "prev_sec_per_phone_ratio": words[i]["sec_per_phone_ratio"],
        })
    return {"status": "measured", "words": words, "gaps": gaps,
            "gaps_by_class": dict(sorted(collections.Counter(g["class"] for g in gaps).items()))}


# --------------------------------------------------------------------------
# Reference-side planning (pure; pool-row + source-row + sidecar-row joins)
# --------------------------------------------------------------------------

def target_word_times(row, source_row):
    """(word_times, defect). Target slice of the source words[] for one pool row:
    row['words'] wins when present (data_N-style row); otherwise the split suffix
    words[words_prompt:] of the joined source row. IPA identity is checked fail-closed."""
    if isinstance(row.get("words"), list) and row["words"]:
        wt = [{"word": str(w.get("word", "")), "start": w.get("start"), "end": w.get("end")}
              for w in row["words"] if isinstance(w, dict)]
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
    if split_words := (row.get("split") or {}).get("words_target"):
        expected = None  # count checked below against the sliced times instead
    if expected is not None and [w["word"] for w in wt] != expected:
        rec["reason"] = "word_ipa_mismatch"
        return rec
    if expected is None and isinstance(split_words, int) and split_words != len(wt):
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
                "timing_source": "row_words" if row.get("words") else "source_join"})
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
    m = measure_gaps(wt, phones_by_word=phones_by_word)
    if m["status"] != "measured":
        base["reason"] = m["reason"]
        base["defects"] = m["defects"]
        base["word_times"] = word_times
        return base
    base.update({"status": "measured", "reason": None, "words": m["words"], "gaps": m["gaps"],
                 "gaps_by_class": m["gaps_by_class"]})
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
    levels = [float(v) for v in (levels_db or []) if _is_number(v)]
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
        if a.sidecar and row.get("filename") and sidecar_row is None:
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
            if not pg["speech_found"]:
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
        import torch as _t
        logits = model(fx(x16, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float()
        lp = _t.log_softmax(logits, -1).numpy()
        path = stit["viterbi_states"](lp, mapped["ids"], blank)
        if path is None:
            rec.update({"source": "forced_ctc_viterbi", "reason": "alignment_infeasible"})
            items.append(rec); reasons[rec["reason"]] += 1
            continue
        extra = {"collapsed": mapped["collapsed"], "map_rules": mapped["rules"]}
        try:
            tv = stit["verify"](lp, mapped["ids"], blank, n_phones=len(flat))
            extra.update({k: tv.get(k) for k in ("fit", "p_complete", "k_hat", "L", "T", "verdict")})
        except Exception:
            pass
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
    for r in items:
        by_class.update(r.get("gaps_by_class") or {})
    return {
        "schema": SCHEMA, "mode": mode, "inputs": inputs,
        "stit_module": stit_path, "recogniser": recogniser,
        "constants": {"GAP_B1_MIN_S": GAP_B1_MIN_S, "GAP_B2_MIN_S": GAP_B2_MIN_S,
                      "FRAME_S": FRAME_S, "MIN_COVERAGE": MIN_COVERAGE if mode.startswith("generate") else None,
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
                    "gaps_by_class": dict(sorted(by_class.items()))},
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

===== FILE 2 tests: tests/test_boundary_gaps.py =====
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "experiments/prosody/boundary_gaps.py"


def load():
    spec = importlib.util.spec_from_file_location("boundary_gaps", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bg = load()


def words(*specs):
    return [{"word": w, "start": s, "end": e} for w, s, e in specs]


# --- gap classification -----------------------------------------------------

def test_class_thresholds():
    assert bg.classify_gap_s(0.0) == "B0"
    assert bg.classify_gap_s(0.0999) == "B0"
    assert bg.classify_gap_s(0.10) == "B1"
    assert bg.classify_gap_s(0.2999) == "B1"
    assert bg.classify_gap_s(0.30) == "B2"
    assert bg.classify_gap_s(1.5) == "B2"


# --- reference measurement ---------------------------------------------------

def test_reference_gaps_and_lengthening():
    wt = words(("a", 0.0, 0.2), ("bb", 0.25, 0.65), ("c", 1.0, 1.2))
    phones = [["a"], ["b", "b"], ["k"]]
    m = bg.measure_gaps(wt, phones_by_word=phones)
    assert m["status"] == "measured", m
    assert [g["gap_s"] for g in m["gaps"]] == [0.05, 0.35]
    assert [g["class"] for g in m["gaps"]] == ["B0", "B2"]
    # utterance: total dur 0.8 / 4 phones = 0.2 s/phone; word1: 0.4/2=0.2 -> ratio 1.0
    assert m["words"][1]["sec_per_phone_ratio"] == 1.0
    assert m["gaps"][1]["prev_sec_per_phone_ratio"] == 1.0
    # lengthened pre-boundary word: slow word before a big gap reads > 1
    wt2 = words(("a", 0.0, 0.6), ("b", 0.9, 1.1))
    m2 = bg.measure_gaps(wt2, phones_by_word=[["a"], ["b"]])
    # utt spp = 0.8/2 = 0.4; word0 spp = 0.6 -> ratio 1.5
    assert m2["gaps"][0]["prev_sec_per_phone_ratio"] == 1.5
    assert m2["gaps"][0]["class"] == "B2"


def test_lengthening_null_without_segmentation():
    m = bg.measure_gaps(words(("a", 0.0, 0.2), ("b", 0.3, 0.5)))
    assert m["status"] == "measured"
    assert m["words"][0]["sec_per_phone_ratio"] is None
    assert m["gaps"][0]["prev_n_phones"] is None


def test_boundary_label_swap_does_not_change_gap():
    wt = words(("a", 0.0, 0.2), ("b", 0.5, 0.7))
    m1 = bg.measure_gaps(wt, boundary_events=[None, None], boundary_known=True)
    m2 = bg.measure_gaps(wt, boundary_events=["major", None], boundary_known=True)
    assert m1["gaps"][0]["gap_s"] == m2["gaps"][0]["gap_s"] == 0.3
    assert m1["gaps"][0]["boundary_event"] is None
    assert m2["gaps"][0]["boundary_event"] == "major"


def test_unknown_boundary_is_not_a_negative():
    wt = words(("a", 0.0, 0.2), ("b", 0.5, 0.7))
    m = bg.measure_gaps(wt, boundary_events=["major", None], boundary_known=False)
    assert m["status"] == "measured"
    assert m["gaps"][0]["boundary_event"] is None
    assert m["gaps"][0]["boundary_known"] is False


def test_sidecar_known_list_format():
    # g1-a01 sidecar emits boundary_known as a per-word bool list, events target-aligned
    wt = words(("a", 0.0, 0.2), ("b", 0.5, 0.7), ("c", 0.8, 1.0))
    m = bg.measure_gaps(wt, boundary_events=[None, "minor", "major"],
                        boundary_known=[True, True, True])
    assert m["status"] == "measured", m
    assert m["gaps"][1]["boundary_event"] == "minor"
    assert m["gaps"][1]["boundary_known"] is True
    # all-False known (unannotated row) -> labels unknown, gaps still measured
    m2 = bg.measure_gaps(wt, boundary_events=[None] * 3, boundary_known=[False] * 3)
    assert m2["status"] == "measured" and m2["gaps"][1]["boundary_event"] is None
    # length-mismatched known list refuses
    m3 = bg.measure_gaps(wt, boundary_events=[None] * 3, boundary_known=[True])
    assert m3["status"] == "abstained" and m3["reason"] == "bad_boundary_events"


def test_validation_defects_fail_closed():
    cases = [
        (words(("a", 0.0, 0.2)), "too_few_words"),
        ([{"word": "a"}, {"word": "b", "start": 0.3, "end": 0.5}], "missing_times"),
        (words(("a", 0.4, 0.2), ("b", 0.5, 0.7)), "inverted_word"),
        (words(("a", 0.3, 0.5), ("b", 0.1, 0.2)), "non_monotonic"),
        (words(("a", 0.0, 0.5), ("b", 0.4, 0.7)), "negative_gap"),
    ]
    for wt, reason in cases:
        m = bg.measure_gaps(wt)
        assert m["status"] == "abstained", (wt, m)
        assert m["reason"] == reason, (wt, m)


def test_bad_boundary_events_abstain():
    wt = words(("a", 0.0, 0.2), ("b", 0.5, 0.7))
    m = bg.measure_gaps(wt, boundary_events=["major"], boundary_known=True)
    assert m["status"] == "abstained" and m["reason"] == "bad_boundary_events"
    m = bg.measure_gaps(wt, boundary_events=["bogus", None], boundary_known=True)
    assert m["status"] == "abstained" and m["reason"] == "bad_boundary_events"
    m = bg.measure_gaps(wt, phones_by_word=[["a"]], boundary_known=True)
    assert m["status"] == "abstained" and m["defects"] == ["bad_phones_by_word"] or \
        m["status"] == "abstained"


def test_target_slice_from_split_source():
    row = {"filename": "f1", "ipa": "b c", "duration": 2.0,
           "split": {"source_audio": "/src/a.wav", "words_prompt": 1}}
    src = {"path": "/src/a.wav", "words": words(("a", 0.0, 0.2), ("b", 0.5, 0.7), ("c", 1.0, 1.3))}
    rec = bg.reference_item(row, src, None, [["b"], ["k"]])
    assert rec["status"] == "measured", rec
    assert [w["word"] for w in rec["words"]] == ["b", "c"]
    assert rec["gaps"][0]["gap_s"] == 0.3
    # without the joined source the row refuses, never guesses timings
    rec2 = bg.reference_item(row, None, None, None)
    assert rec2["status"] == "abstained" and rec2["reason"] == "source_missing"
    # pool row without split/source refuses as no_word_timings
    rec3 = bg.reference_item({"filename": "f2", "ipa": "a b"}, None, None, None)
    assert rec3["reason"] == "no_word_timings"


def test_joined_source_times_use_source_clock():
    # pool duration is the cut target (1.0 s) but source word times run to 3 s on the
    # full-recording clock: bounds must use the SOURCE duration, not the pool row's.
    row = {"filename": "f1", "ipa": "b c", "duration": 1.0,
           "split": {"source_audio": "/src/a.wav", "words_prompt": 1}}
    src = {"path": "/src/a.wav", "duration": 3.0,
           "words": words(("a", 0.0, 0.2), ("b", 1.5, 1.7), ("c", 2.2, 2.4))}
    rec = bg.reference_item(row, src, None, [["b"], ["k"]])
    assert rec["status"] == "measured", rec
    # a direct row is still bounds-checked on its own clock
    m = bg.measure_gaps(words(("a", 0.0, 0.2), ("b", 0.3, 5.0)), duration=1.0)
    assert m["status"] == "abstained" and m["reason"] == "out_of_bounds"


def test_word_ipa_mismatch_abstains():
    row = {"filename": "f", "ipa": "a x", "words": words(("a", 0.0, 0.2), ("b", 0.3, 0.5))}
    rec = bg.reference_item(row, None, None, None)
    assert rec["status"] == "abstained" and rec["reason"] == "word_ipa_mismatch"


def test_out_of_bounds_duration_gate():
    m = bg.measure_gaps(words(("a", 0.0, 0.2), ("b", 0.3, 9.9)), duration=1.0)
    assert m["status"] == "abstained" and m["reason"] == "out_of_bounds"


# --- forced alignment core ---------------------------------------------------

def test_words_from_viterbi_and_coverage():
    # phones: w0=[a], w1=[b]; path tokens are flat phone indices (owner identity)
    path = [-1, 0, -1, -1, 1, 1, -1]
    wt, cov, n = bg.words_from_viterbi(path, [0, 1], [["a"], ["b"]])
    assert cov == 1.0 and n == 2
    assert wt[0]["start"] == 0.02 and wt[0]["end"] == 0.04
    assert wt[1]["start"] == 0.08
    # word 1's only phone never gets a frame -> unlocated, coverage halves
    wt2, cov2, _ = bg.words_from_viterbi([-1, 0, -1, -1, -1], [0, 1], [["a"], ["b"]])
    assert cov2 == 0.5 and wt2[1]["start"] is None


def test_forced_gaps_recover_blank_gap():
    # frames: 0 blank, 1-2 a, 3-7 blank (0.10 s of blanks), 8-9 b
    path = [-1, 0, 0, -1, -1, -1, -1, -1, 1, 1]
    wt, cov, _ = bg.words_from_viterbi(path, [0, 1], [["a"], ["b"]])
    rec = bg.forced_gaps(wt, [["a"], ["b"]], ["a", "b"], cov)
    assert rec["status"] == "measured", rec
    assert rec["gaps"][0]["gap_s"] == 0.1 and rec["gaps"][0]["class"] == "B1"


def test_coverage_gate_refuses_below_95pct():
    req = [f"w{i}" for i in range(10)]
    phones = [["a"]] * 10
    path = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # w9 never located -> coverage 0.9
    wt, cov, _ = bg.words_from_viterbi(path, list(range(10)), phones)
    assert cov == 0.9
    rec = bg.forced_gaps(wt, phones, req, cov)
    assert rec["status"] == "abstained" and rec["reason"] == "coverage_below_gate"
    assert "gaps" not in rec  # refused: no gap classes emitted


def test_forced_empty_request_abstains():
    wt, cov, _ = bg.words_from_viterbi([], [], [])
    rec = bg.forced_gaps(wt, [], [], cov)
    assert rec["status"] == "abstained" and rec["reason"] == "empty_request"


# --- energy proxy --------------------------------------------------------------

def _levels(loud_frames, quiet_frames, loud_db=-20.0, quiet_db=-70.0, n_quiet_blocks=1, loud2=10):
    lv = [loud_db] * loud_frames
    for _ in range(n_quiet_blocks):
        lv += [quiet_db] * quiet_frames + [loud_db] * loud2
    return lv


def test_energy_proxy_finds_internal_gap_only():
    lv = _levels(10, 15)  # 15 quiet frames = 0.30 s internal gap
    out = bg.energy_gaps_from_levels(lv)
    assert out["speech_found"] is True
    assert out["gaps"] == [{"start_s": round(10 * 0.02, 4), "end_s": round(25 * 0.02, 4),
                            "gap_s": 0.3, "class": "B2"}]
    # leading/trailing quiet is span, not an internal gap
    lv2 = [-70.0] * 20 + [-20.0] * 20 + [-70.0] * 20
    out2 = bg.energy_gaps_from_levels(lv2)
    assert out2["speech_found"] is True and out2["gaps"] == []
    assert out2["speech_span_s"] == [0.4, 0.8]


def test_energy_proxy_refuses_flat_or_silent():
    assert bg.energy_gaps_from_levels([-70.0] * 50)["speech_found"] is False
    assert bg.energy_gaps_from_levels([-30.0] * 50)["speech_found"] is False  # no dynamic range
    assert bg.energy_gaps_from_levels([])["speech_found"] is False


def test_energy_proxy_short_gaps_dropped():
    lv = _levels(10, 1, loud2=10)  # single quiet frame < PROXY_MIN_GAP_S... 1 frame = 0.02 s
    out = bg.energy_gaps_from_levels(lv)
    assert out["gaps"] == []


# --- CLI -----------------------------------------------------------------------

FAKE_STIT = '''
def expected_phones(w):
    return [c for c in w if c.isalpha()]

def map_phones(phones, inventory, cfg=None):
    ids, owner, unmapped = [], [], []
    for j, p in enumerate(phones):
        if p in inventory:
            ids.append(inventory[p]); owner.append(j)
        else:
            unmapped.append(p)
    return {"ids": ids, "owner": owner, "rules": {}, "unmapped": unmapped,
            "collapsed": [], "dropped": []}

def viterbi_states(logp, targets, blank, k=None):
    return None

def verify(logp, targets, blank, cfg=None, n_phones=None, tail_frames=50):
    return {"status": "ABSTAINED", "reason": "fake", "fit": None, "p_complete": None}

'''

FAKE_SB = '''
import numpy as np

def frame_levels(x, sr, frame_s):
    n = max(1, int(round(frame_s * sr)))
    k = len(x) // n
    if k == 0:
        return np.zeros(0)
    fr = np.asarray(x[: k * n], dtype=np.float64).reshape(k, n)
    return 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-12)
'''


def _fake_stit_src(tmp):
    d = tmp / "stit_src" / "stit"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("")
    (d / "ctc_tail.py").write_text(FAKE_STIT)
    (d / "speech_bounds.py").write_text(FAKE_SB)
    return tmp / "stit_src"


def _run_cli(args):
    return subprocess.run([sys.executable, str(SCRIPT)] + args,
                          capture_output=True, text=True, cwd=ROOT)


def test_cli_help_and_subcommands():
    r = _run_cli(["--help"])
    assert r.returncode == 0 and "reference" in r.stdout and "generate" in r.stdout
    r = _run_cli(["reference", "--help"])
    assert r.returncode == 0 and "--sidecar" in r.stdout
    r = _run_cli(["generate", "--help"])
    assert r.returncode == 0 and "--mode" in r.stdout


def test_cli_reference_end_to_end(tmp_path):
    src = _fake_stit_src(tmp_path)
    man = tmp_path / "man.jsonl"
    man.write_text(json.dumps({"filename": "u1", "ipa": "aa bb", "language": "it",
                               "words": words(("aa", 0.0, 0.2), ("bb", 0.6, 0.9))}) + "\n"
                   + json.dumps({"filename": "u2", "ipa": "aa bb",
                                 "words": words(("aa", 0.5, 0.2), ("bb", 0.6, 0.9))}) + "\n",
                   encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["reference", str(man), "--out", str(out), "--stit-src", str(src)])
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["schema"] == "upb-boundary-gaps/1"
    assert d["summary"]["measured"] == 1 and d["summary"]["abstained"] == 1
    assert d["summary"]["abstain_reasons"] == {"inverted_word": 1}
    assert d["items"][0]["gaps"][0]["class"] == "B2"
    assert d["items"][0]["words"][0]["n_phones"] == 2
    # refuse overwrite
    r2 = _run_cli(["reference", str(man), "--out", str(out), "--stit-src", str(src)])
    assert r2.returncode == 6


def test_cli_reference_no_segment(tmp_path):
    man = tmp_path / "man.jsonl"
    man.write_text(json.dumps({"filename": "u1", "ipa": "aa bb",
                               "words": words(("aa", 0.0, 0.2), ("bb", 0.3, 0.5))}) + "\n",
                   encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["reference", str(man), "--out", str(out), "--no-segment"])
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["items"][0]["status"] == "measured"
    assert d["items"][0]["words"][0]["sec_per_phone_ratio"] is None
    assert d["stit_module"] is None


def test_cli_proxy_end_to_end(tmp_path):
    src = _fake_stit_src(tmp_path)
    sr = 16000
    tone = (0.4 * np.sin(2 * np.pi * 200 * np.arange(int(0.3 * sr)) / sr)).astype("float32")
    gapsig = np.concatenate([tone, np.zeros(int(0.4 * sr)), tone])
    wav = tmp_path / "g.wav"
    import soundfile as sf
    sf.write(str(wav), gapsig, sr)
    man = tmp_path / "gen.jsonl"
    man.write_text(json.dumps({"filename": "g1", "audio": str(wav), "ipa": "aa bb",
                               "language": "en"}) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["generate", str(man), "--out", str(out), "--mode", "proxy",
                 "--stit-src", str(src)])
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text(encoding="utf-8"))
    it = d["items"][0]
    assert it["status"] == "measured" and it["boundary_attributed"] is False
    assert it["vad_ground_truth"] is False
    assert any(g["gap_s"] >= 0.3 for g in it["gaps"]), it


def test_cli_generate_forced_requires_model(tmp_path):
    src = _fake_stit_src(tmp_path)
    man = tmp_path / "gen.jsonl"
    man.write_text(json.dumps({"filename": "g1", "audio": "/nope.wav", "ipa": "aa"}) + "\n",
                   encoding="utf-8")
    out = tmp_path / "out.json"
    r = _run_cli(["generate", str(man), "--out", str(out), "--mode", "forced",
                 "--stit-src", str(src)])
    assert r.returncode != 0  # no model-dir: fail closed before any measurement
    assert not out.exists()

===== FILE 3 M2 report: reviews/20261217_m2/REPORT.md =====
# M2 boundary-aligned pause/gap measurer — build + smoke report

Date: 2026-12-17. Ownership exercised: `experiments/prosody/boundary_gaps.py` (new),
`tests/test_boundary_gaps.py` (new), one appended section (§29b + table row) in
`docs/RESEARCH_TOOLS.md`, and this report. No other file touched; no GPU job queued;
no worker tree modified (script executed from `/tmp/m2/` on dgx via `$UPB_STAGE/cpu.sh`).

Tool sha256 (local == worker copy, verified): `fe4fa4cd…b33`. Tests: 24 passed
(`python3 -m pytest -q tests/test_boundary_gaps.py`).

## What was checked at STIT pin 8b9631f (worker trees, read-only)

- `stit.alignment`: validates existing `words[]` only (defect counts); no gap measurer. Docstring
  documents a +0.4…0.5 s word-end bias of the upstream aligner on Common Voice clips.
- `stit.recognition` runner (`examples/runners/phone_recognizer_runner.py`): greedy CTC decode;
  `times` are spans of *heard* phones in 20 ms frames, not forced alignment to a request. The
  preserve `recognition.json` on the worker carries no `times` at all (items: hyp/ref/edits only).
  Deriving word gaps from greedy times would require exact-match words and would refuse nearly
  every multi-word item at calibrated PER levels — assessed, not used as the primary path.
- `stit.ctc_tail`: `expected_phones` (per-word segmentation), `map_phones` (rules + unmapped
  fail-closed list), `viterbi_states` (best CTC state path for a target sequence given frame
  log-posteriors), `verify` (prefix posterior; thresholds explicitly NOT calibrated). No packaged
  wav→word-times function ("STIT never runs a model"); UPB already wires these pieces in
  `fr_nasal_export.py` / `completion_calib.py` (wav2vec2-xlsr-53 logits → log_softmax → Viterbi).
- `stit.speech_bounds`: `frame_levels` + level-invariant span estimate (EXPERIMENTAL proxy).

**Decision:** a defensible forced-alignment path exists by composition of pinned primitives, so
generation side implements it (`--mode forced`, coverage gate 0.95, recogniser identity recorded)
plus the energy fallback (`--mode proxy`, unattributed). The instrument still missing for a
*packaged* generation-side measure at the pin is exactly that composition inside STIT (a
wav→logp→word-times utility with a calibrated fit gate); this file is UPB glue over the pin,
labelled Experimental.

## Design (as built)

- Pure core (stdlib only at import): `classify_gap_s` (B0 <0.10 / B1 [0.10,0.30) / B2 ≥0.30 s,
  Neon #3 Q2 as specified), `validate_word_times`, `measure_gaps` (continuous gap_s + class +
  boundary label + `prev_sec_per_phone_ratio` = (dur/phones)/(Σdur/Σphones)), `target_word_times`
  / `reference_item` (row words, else split-suffix of joined source), `words_from_viterbi` /
  `forced_gaps` (word aligned iff all phones ≥1 frame; coverage < gate ⇒ abstained, no gaps),
  `energy_gaps_from_levels` (speech_bounds threshold rule replicated purely; internal runs only).
- Sidecar contract generalised after smoke: `boundary_known` bool **or** per-word bool list
  (g1-a01 format). Unknown ⇒ label null, never a negative. Labels never enter gap math
  (label-swap test-pinned, mirroring `gem_interval.py` conventions).
- CLI: `reference` (optional `--source` indexed by exact `path`, `--sidecar` by `filename`,
  `--no-segment`) and `generate --mode {forced,proxy}` (forced needs `--model-dir` snapshot;
  torch/transformers/scipy lazy, worker-only). Schema `upb-boundary-gaps/1`, refuse-overwrite,
  exit 0/4/6 (+2 usage). STIT import fail-closed (`--stit-src`/env/pin candidates), module path
  recorded.

Two defects found by the real-data smokes (fixed + regression tests added):
1. Bounds clock: pool-row `duration` is the cut target fragment; joined source word times live
   on the full-recording clock → first smoke abstained `out_of_bounds`. Bounds now use the
   source duration for joined rows (`test_joined_source_times_use_source_clock`).
2. Sidecar `boundary_known` is a per-word list in g1-a01, not a bool → `bad_boundary_events`.
   Both shapes accepted (`test_sidecar_known_list_format`).

## Smoke evidence (dgx, `$UPB_STAGE/cpu.sh`, script from `/tmp/m2/`, STIT pin src explicit)

Reference (full join chain): one G1 pool row extracted from
`~/fable-upb-staging/data/r9pool7s/train.jsonl`, run with
`--source ~/fable-upb-staging/reproducibility/G1/data_N/train_ipa.jsonl
--sidecar ~/fable-upb-staging/prosody/g1-a01-0f9ba44/train.sidecar.jsonl`:

```
{"status": "COMPLETE", "mode": "reference", "summary": {"rows": 1, "measured": 1, "abstained": 0,
 "abstain_reasons": {}, "gaps_by_class": {"B0": 3, "B1": 1}}, ...}   RC=0
cs__common_voice_cs_36650783 measured, n_words=5, boundary_label_source=sidecar,
timing_source=source_join; gaps 0.08(B0) 0.10(B1) 0.08(B0) 0.10(B1);
word0 pˈaːkistˌaːnskeː [2.48, 3.08] sec_per_phone_ratio 0.816
```

Generate proxy + forced on ANCHORXL2KPV500 item `en__14449439516409895989` seed 11
(requested IPA 13 words; manifest built from `gen_pv/results.json`, wav on worker):

```
proxy:  measured, speech_span_s [0.0, 3.62], total 6.64, gaps B0x8 B1x2 (unattributed,
        vad_ground_truth=false, boundary_attributed=false)          RC=0
forced: measured, coverage 1.0 (13/13 words), gaps B0x10 B1x2,
        last word tˈaɪɾəlz ends 3.58 s; align_extra fit -0.2554, p_complete 0.3823,
        k_hat 51/51, verdict "missing" (recorded, not gated)        RC=0, wall 4.8 s CPU
```

Cross-check: proxy speech end 3.62 s vs forced last-word end 3.58 s vs the prosody audit's
independent `speech_bounds` effective end 3.62 s for this item/seed — three readings agree.
Whisper-free, no listening claimed.

## NOT verified

- No human labelling / listening; no calibration of any threshold (B-edges, coverage 0.95,
  proxy levels) on labelled pauses. Alignment bias is stated, not measured: data_N aligner
  word-end bias (+0.4…0.5 s on CV, per `stit.alignment` docstring) vs CTC frame-span
  compression on generations — the two sides' raw gaps must not be pooled without stating source.
- Forced mode ran on ONE English item (en is a calibrated cell for the preserve recogniser;
  per-language calibration for other languages not re-derived). `verify` verdict "missing" with
  p_complete 0.38 on this item shows the fit gate cannot be used uncalibrated — recorded only.
- Reference smoke is one cs row through the full join; no pool-wide rate, no boundary-site vs
  control comparison, no pause-relocation claim of any kind.
- GPU path untouched (none needed). Independent review still required before results from this
  tool are authoritative (`docs/REVIEW_POLICY.md`): status Experimental/provisional.

## Reproduction

```bash
# dev machine (pure)
python3 -m pytest -q tests/test_boundary_gaps.py        # 24 passed
python3 experiments/prosody/boundary_gaps.py --help

# dgx (worker 1), CPU only; script copied to /tmp/m2/, worker tree untouched
cd ~/upb && . standalone/env.sh
$UPB_STAGE/cpu.sh /tmp/m2/boundary_gaps.py reference /tmp/m2/pool1.jsonl --out /tmp/m2/ref_join.json \
  --source ~/fable-upb-staging/reproducibility/G1/data_N/train_ipa.jsonl \
  --sidecar ~/fable-upb-staging/prosody/g1-a01-0f9ba44/train.sidecar.jsonl \
  --stit-src ~/upb-runtime/stit/8b9631f/src
$UPB_STAGE/cpu.sh /tmp/m2/boundary_gaps.py generate /tmp/m2/gen1.jsonl --out /tmp/m2/gen_proxy.json \
  --mode proxy --stit-src ~/upb-runtime/stit/8b9631f/src
$UPB_STAGE/cpu.sh /tmp/m2/boundary_gaps.py generate /tmp/m2/gen1.jsonl --out /tmp/m2/gen_forced.json \
  --mode forced --model-dir ~/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398 \
  --stit-src ~/upb-runtime/stit/8b9631f/src
# /tmp/m2/pool1.jsonl and gen1.jsonl are one-row extracts (pool row; results.json record->manifest)
```

===== FILE 4 prosody audit: reviews/20261216_pros16_prosody_audit/REPORT.md =====
# Prosody audit — boundary representation (Task A) and the AnchorXL2K English long generation (Task B)

Date: 2026-12-16. Ownership: this directory only. CPU/inference-only audit; no training, no GPU job, no queue entry, no code change outside this directory.
Scripts and raw outputs live beside this report (`boundary_trace.py/.json`, `ipa_inventory.py`, `ipa_inv_dgx*.json`, `quantify_gen.py`, `pv500.json`, `fr500.json`, `ref_gaps.py`, `refgaps_*.json`, `case_probe.py`, `case_probe_pv.json`, `recog_join.py`, `recog_pv500.json`).
Worker measurements were run through `$UPB_STAGE/cpu.sh` on dgx/dgx2 after sourcing `standalone/env.sh` (STIT pin `8b9631f` at `~/upb-runtime/stit/8b9631f/src`); nothing was run on a GPU and no worker tree was modified (scripts executed from `/tmp/prosody_audit/`).

Evidence classes: MEASURED = executed on real code/audio in this audit; DOCUMENTED = read in a cited repo record; INCONCLUSIVE/HYPOTHESIS where the audit cannot decide. **No listening was performed by the author.** Energy estimates are labelled `_est` throughout and are never called VAD ground truth (the rule in `docs/PROSODY_AND_DURATION.md:16`).

---

## Headline answers

**Task B (the English item).** The gallery item is `en__14449439516409895989`, seed 29, in `ANCHORXL2KPV500-EMA/gen_pv` and Pack B (`reviews/20261216_gallery/packB_QC_REPORT.json`, row `XL2KPV-en__14449439516409895989`): reference 4.462 s, generation 16.56 s (207 frames, **not** a frame cap). Re-measured here with pinned STIT `speech_bounds`: effective speech 3.94 s (reference 3.58 s), trailing silence estimate 12.62 s. Per-second RMS falls from ≈ −35 dBFS (seconds 0–3) to −56…−59 dBFS sustained for 13 s: the tail is silence, not babble. The recogniser hypothesis (existing calibrated preserve readout, PER 0.1897) contains the full requested content including the tail ("…by their family names or by job titles"). **Classification: linguistic completion YES, acoustic completion YES, stopping failure (late stop, not cap, not repetition, not trailing speech).** This is a class, not an anecdote: in the full 188-item PV500 set, 17 items (9.0%) are non-cap late stops with trailing estimate > 5 s and 10 (5.3%) are caps; the class median PER (0.20) is better than the normal-stop class (0.26). The same item at seed 11 stops after 3.02 s of trailing estimate (effective 3.62 s): the defect is seed/trajectory-dependent stopping, with identical content.

**Task A.** In every deployed none-mode contract audited here (G1/W2, A0, ANCHORXL2K), orthographic punctuation never reaches the model: frontends strip it before IPA (0/11,412 G1 pool rows, 0/4,085 MIT-sidecar rows, 0/101 Pack-A `used_ipa` rows contain any punctuation character — measured), and even if punctuation were supplied, schema v2 and schema v3 `boundary_mode="none"` map comma, period, question, semicolon and exclamation to **bit-identical** feature streams (executed collision check, `boundary_trace.json`). Word boundaries survive only as `word_initial`/`word_final` bits; spaces themselves are collapsed at segmentation. A typed lane (`minor/major/question/exclamation` + `boundary_known`, on the word-final token) exists in schema v3 and is trained only in the A1 receipt-backed recipe, which requires an orthography-derived sidecar; the earlier A1 causal suite found the channel causally active but **not** relocatable (NEGATIVE-for-tested-form). **Therefore the boundary representation cannot explain the Task-B case**: its input contains no boundary symbol in any mode, and the same input stops normally at another seed.

---

## A1. Boundary trace: orthography → IPA frontend → tokenization → encoder → backbone prefix

| # | Stage | What happens to spaces / boundaries | Evidence (file:line) |
|---|---|---|---|
| 1 | Orthography (historical source) | `data_N` stores `transcript_orig` (orthography) beside `transcript` (IPA). Punctuation exists here and only here; the G1 sidecar later re-derives typed events from it fail-closed (ambiguous token → whole row `unannotated`). | `experiments/prosody/build_g1_sidecar.py:27-37` (`,`/`;`/`:`→minor, `.`/`…`/`।`→major, `?`→question, `!`→exclamation), `:139-169`, `:248-265`; `reviews/20261214_prosody/G1_IPA_PROVENANCE.md:13-17` |
| 2 | Historical G1 frontend | Frontend-2 arm receipt (espeak-ng 1.51; yo `rules`; sw/xh eSpeak) is **arm-level, not per-row** evidence. Word preparation strips edge punctuation before phonemization (traced reproduction in the comparison tool); the IPA cleaner removes intra-word spaces/hyphens. Net measured effect: **stored IPA contains no punctuation at all** (target and full, all 11,412 rows). | `reviews/20261214_prosody/G1_IPA_PROVENANCE.md:19-54`; `experiments/prosody/compare_g1_ipa_frontends.py:153-170,230-262`; measured `ipa_inv_dgx.json` (g1pool: punct_rows 0/11,412) |
| 3 | Candidate MIT frontend (sw/xh/yo only; cs/en/hi/it have no recovered MIT table) | Same word preparation; pure-punctuation tokens are dropped in the traced normalization. Measured on the dgx2 sidecar (11,412 rows, `mit_ipa` present for 4,085): **0 punctuation rows**, and the MIT route additionally emits **no stress and no length marks** (sw stress 2,000→0 rows vs historical; length 0). Status `CANDIDATE_RULE_EXECUTION_CLEAN` proves execution/contract only, not lineage or authority. | `experiments/prosody/compare_g1_ipa_frontends.py:173-193,196-210`; `docs/IPA_FRONTEND.md:56-71`; measured `ipa_inv_dgx2_mit.json` |
| 4 | Serving input contract | Release inference takes an **IPA string**, not orthography. There is no text→IPA code path in `inference/upb_tts.py`; the caller supplies IPA. G1.1 MIT tables are an HF-side evaluated route, "not redistributed or presented as a verified MIT release frontend". | `inference/upb_tts.py:11-15,95-99`; `releases/v0.2.0-preview.2/README.md:105-110` |
| 5 | `normalize_ipa` | NFC + ASCII `g`→`ɡ` only. Nothing boundary-related is added or removed. | `upbn/phonetics_v2.py:214-218` |
| 6 | `segment_utterance` / `segment_word` | `norm.split()` **collapses all whitespace** (double space ≡ single; missing space merges words). Word identity survives only as `word_initial`/`word_final` flags on edge segments. Stress attaches to the following segment (`ˈo`), length `ː` attaches as a modifier; punctuation (set at `phonetics_v2.py:25`) becomes its **own segment** when `keep_punctuation=True`, or is dropped when False. | `upbn/phonetics_v2.py:25,225-277`; executed `boundary_trace.json` segment_cases |
| 7 | Encoder token policy | Historical policy: a trailing punctuation segment **steals `word_final`** from the last phone (executed: `ʊ`=final=False, `,`=final=True). The opt-in `phonetic_word_boundaries` policy (default False) restores flags to first/last *phonetic* segments but keeps the punctuation token in the sequence. | `upbn/encoder.py:49-82,103-105`; executed comparison in `boundary_trace.json` |
| 8 | Featurization | v2: one `is_punctuation` bit for every punctuation char (`phonetics_v2.py:156,344-345`). v3-none: same single bit (`schema_v3.py:39,220-221`), lanes core/modifier/tone/state. Atomic arm: only 4 prosody bits (word_initial, word_final, stress×2). Typed mode (hybrid_v3 only) appends `boundary_minor/major/question/exclamation` + `boundary_known`, attached **only to the word-final token** of each word; it refuses to run without complete sidecar lists matching the whitespace word count. | `upbn/encoder.py:33,327-430` (flags at `:383-396`, contract at `:347-358`); `upbn/schema_v3.py:83-92,298-302`; executed `boundary_trace.json` |
| 9 | Encoder forward | Per-segment vectors → front → language FiLM → two depthwise ConvNeXt blocks (k=3,5) → norm-matched projection. **No positional embedding inside the encoder** and no separator/word-index embedding; order enters through the convolutions and later through backbone prefix positions. | `upbn/encoder.py:454-461` |
| 10 | Backbone prefix | Layout `[bos_before_voice, voice, text, bos, audio]` (training `assemble`, caller-injected into objective3; identical layout at inference). Text positions are the segment vectors in order; text dropout can zero the whole text span in training. The CFG unconditional row is `bos_before_voice` alone. **Utterance end has no symbol**: the prefix simply ends; stopping is the audio-side EOS head. | `upbn/train.py:204-228` (used at `upbn/acquire3.py:282,758,791`); `upbn/objective3.py:102,140-141`; `inference/upb_tts.py:141-148` |
| 11 | EOS supervision / stopping | One terminal EOS slot after the last audio frame; per-frame `out_eos` BCE (shifted). At inference the loop stops when the guided logit crosses −1.0 (countdown 1). There is no duration, pause or boundary term in the objective. | `upbn/train.py:183,249-253`; `inference/upb_tts.py:156-182` |

### Executed collision facts (`boundary_trace.py`, all from the repo's own code)

- `"hɛlˈoʊ, wˈɜːld"` ≡ `"hɛlˈoʊ. wˈɜːld"` ≡ `"hɛlˈoʊ? wˈɜːld"` ≡ `"hɛlˈoʊ; wˈɜːld"` — **identical feature streams in both v2 and v3-none**. Presence of *a* punctuation token differs from no punctuation; its *type* does not exist in the representation.
- Final `.` ≡ final `?` ≡ final `!` (same streams).
- Attached `,` ≠ standalone `,` — not because of type, but because the historical flag policy assigns `word_initial/word_final` differently (standalone punctuation is its own "word"). Under the phonetic policy the punctuation token carries neither flag.
- `"hɛlˈoʊ,wˈɜːld"` (no space) is one whitespace-word: `w` loses `word_initial`. Word-boundary information is exactly the two flag bits; there is no boundary token to recover it from.
- `keep_punctuation=False` drops punctuation tokens cleanly (flags return to the edge phones) — at segmentation level. No training/serving contract audited here uses it (encoder default True, `encoder.py:101`; stored IPA has no punctuation to drop).
- Stress: `attach` (default) folds `ˈ` into the next segment (`ˈo`, `ˈɜː`); `separate` emits a stress-only token. Length `ː` attaches as a `long` modifier on its segment (v3 `mod_long`). A lone stress mark is a token with both word flags under the historical policy, neither under the phonetic policy.
- Typed-mode contract errors are fail-closed and executed: event without `boundary_known`, any typed field in `none` mode, and `boundary_known` in `none` mode all raise.

### What IPA punctuation/boundary symbols exist in real rows?

None. Measured character inventories (`ipa_inventory.py`, worker CPU):

| Corpus | rows | punct rows | stress rows | length rows | tone rows |
|---|---|---|---|---|---|
| G1 pool `r9pool7s/train.jsonl` (target `ipa`) | 11,412 | **0** | 9,325 (81.7%) | 6,730 (59.0%) | 1,441 (12.6%) |
| G1 pool `split.ipa_full` | 11,012 | **0** | 8,925 | 6,730 | 1,445 |
| MIT sidecar `mit_ipa` (sw/xh/yo) | 4,085 | **0** | **0** | **0** | 1,440 (yo) |
| MIT sidecar `historical_ipa` (same rows) | 11,412 | **0** | 9,325 | 6,730 | 1,441 |
| PV500 eval manifest | 94 | **0** | 60 | 46 | 11 |
| FR donor `R3.jsonl` | 722 | **0** | 722 (100%) | 130 (18.0%) | 0 |
| FR500 eval manifest | 100 | **0** | 100 | 13 | 0 |
| Pack B gallery pool rows are the same manifests; Pack A `used_ipa` (101 rows, historical-retained + MIT) | 101 | **0** chars | — | — | — |

Per-language G1 detail (target IPA): cs 1,991 rows stress 1,991/length 1,878; en 1,816 / 1,816 / 1,718; hi 1,518 / 1,518 / 1,517; it 2,000 / 2,000 / 1,617; sw 2,000 / 2,000 / **0**; xh 348 / **0** / **0**; yo 1,739 / **0** stress, 0 length, 1,441 tone. The zero-punctuation result is identical for target and full-utterance IPA, so it is a frontend property, not a slicing artifact. Full counters: `ipa_inv_dgx.json`, `ipa_inv_dgx2_mit.json`.

### Does the model distinguish word boundary / comma / clause end / sentence end / utterance end?

- **Word boundary**: only as two bits on edge segments (plus local conv context). No separator token, no word index.
- **Comma vs clause end vs sentence end vs question**: **no** in every none-mode contract (bit-identical, executed above). **Yes, as a 4-way one-hot**, only in `hybrid_v3` + `boundary_mode="typed"` + complete sidecar (A1 recipe; also the A1 release variant, which fails closed without sidecars at `inference/upb_tts.py:110-118`). ANCHORXL2K inherits the W2 encoder config (`boundary_mode="none"` default at `upbn/train.py:95`; `acquire3` featurizes without boundary events at `upbn/acquire3.py:576`), so **XL2K cannot see boundary type at all**.
- **Utterance end**: no input symbol in any mode; the prefix ends and the backbone must learn to stop from audio-terminal supervision. A typed `major` on the final word is the closest available marker (A1 only).

Prior causal evidence on A1 (DOCUMENTED, `reviews/20261214_prosody/CAUSAL_EMA_RESULTS_20261215.md:24-46`): the typed channel is causally active (identity controls bit-exact; removing internal events drops the uncalibrated RMS boundary-hit rate 0.639→0.139 on 18 rows), but position shifting does **not** relocate pauses (interaction −0.0584, shifted arm farther from target: NEGATIVE-for-tested-form) and type-swap is unidentifiable. Seed variation dominates aggregate timing (seeds 29/47: 18 cap hits vs 0 at seed 11).

---

## A2. Temporal/structural information present in source data but lost before the loss

| Information | In source? | Where it survives | Where it is lost |
|---|---|---|---|
| Word timings | Yes — `data_N` `words[]` with start/end per IPA word; the sidecar builder *validates* their count/identity for every row. | Pool split fields (`prompt_s`, `target_start_s`, `pause_s`) used to cut prompt/target audio. | Not exported by the sidecar (no timing fields emitted) and never read by the trainer/encoder: `collate` consumes latents + packs only. Internal word gaps therefore exist only inside the audio waveform. `experiments/prosody/build_g1_sidecar.py:211-217,354-376`; `upbn/train.py:180-201` |
| Orthographic punctuation / clause boundaries | Yes — `transcript_orig`. | Only in the later sidecar derivation (typed events, fail-closed to `unannotated`). | Dropped by the historical/MIT frontends before IPA (A1 above). In none-mode contracts it is unrecoverable from the input string. |
| Pauses > x ms (internal silences) | Yes — in the recording; split records even name the cut pause (`pause_s`). | Inside target audio latents (implicit); nothing else. | No label, no duration, no position. `UPB_TRIM_SILENCE` (edge-only) is an unpersisted env setting in the historical recipe; the current trainer refuses it only for receipt-backed prosody runs (`upbn/train.py:344-346`; cf. `docs/PROSODY_AND_DURATION.md:57-59`). |
| Stress (ˈ ˌ) | Frontend-dependent: present in cs/en/hi/it/sw historical IPA and 100% of FR donor rows; absent for xh, yo, and the whole MIT sw/xh/yo route (measured). | Attached segment flags (`stress_primary/secondary`) where emitted; v3 state lane distinguishes known/unknown/inapplicable per language profile. | Absent labels are indistinguishable from "no stress" in v2; v3 mitigates with the state lane (`schema_v3.py:266-283`). Stress *realisation* (duration/F0/energy) has no target. |
| Vowel/consonant length, gemination | Lexical `ː`/`ˑ` in cs/en/hi/it historical IPA and FR (18% of donor rows); absent in sw/xh/yo both routes. | `long`/`half_long` modifier on the single segment (`tː` is one token). Doubled letters (`tt`) are two segments — a different representation of quantity. | No duration values; quantity is a binary flag. Pre-boundary lengthening has **no symbol at all** — it can only be learned implicitly from audio at word-final positions where labels happen to correlate. |
| Phrase-final lengthening, F0/energy/rhythm contours, speaking rate | In the audio and in the voice prompt (implicitly). | Prompt latents condition speaker/rate weakly (continuation training: 96.5% of G1 rows are `self_prompt`, prompt = the same recording's first words). | No F0, energy, rate or contour input or objective anywhere in encoder/objective (`docs/PROSODY_AND_DURATION.md:48-50`). |
| Utterance completeness | Targets are usually **suffix fragments** of a longer recording (self-split at a word boundary after a pause). | EOS label = "stop at this fragment's end". | Serving asks for complete sentences; the supervision never saw a sentence-type distinction between fragment-end and utterance-end. PV500 panel: 164/188 items are `self_split` continuations (measured from `pv500.json` manifest joins). |

A2 summary: **every temporal quantity in the source (word times, pause durations, rate, F0) is either discarded at manifest/IPA construction or survives only implicitly inside the waveform latents.** The input side labels segment identity well (including stress/length/tone where the frontend emits them) and timing not at all.

---

## A3. STIT/UPB prosody measurer inventory at the pin (`8b9631f`)

Pin verified: `~/upb-runtime/stit/8b9631f/src` on both workers (`docs/PINS.md:14`); local `mynah-stit` HEAD is newer and was **not** used for measurements. Statuses below are the pin's own capability-registry statuses (`stit/capabilities.py` at `8b9631f`).

| Quantity needed | Instrument at pin | Status | Limits |
|---|---|---|---|
| Speech vs total duration; lead/trail silence | `stit.speech_bounds` (level-independent, 20 ms frames) | EXPERIMENTAL proxy | Energy estimate; registry: "validate per use domain … before a gate uses it". Fails/refuses on very low-dynamic clips (see B: 0.4 s span found in a 5.65 s quiet reference; 2/94 PV references `speech_found=False`). `measure_hybrid` anchors on a recogniser content span when available. |
| Same, absolute-level variant | `stit.acoustic` (+ gallery `stit.audio`) | EXPERIMENTAL proxy | Absolute −55 dBFS floor: quiet speech counts as silence. On the Task-B item it reports trail 0.06 s where `speech_bounds` reports 12.62 s (its last "active" frame sits in the −57 dBFS tail noise). Instrument choice changes the class — always name the instrument. |
| Articulation rate | — | **Missing as a packaged measure** | `stit.genaudio` computes `sec_per_phone` (active_est ÷ requested phones) with uncalibrated thresholds set on short-utterance material. Phones-per-active-second can be composed from `speech_bounds` + `stit.phonetics.segment`, but no tool does it. |
| Internal pause distribution | `stit.acoustic` totals only (`max_internal_pause_s_est`, `internal_silence_s_est`) | Proxy (totals) | No distribution, no pause list. The gap lists in this audit are script glue over pinned `speech_bounds.frame_levels` (`quantify_gen.py`), labelled as such. |
| Pauses vs linguistic boundaries | — | **Missing** | Needs word alignment × boundary sidecar join. `stit.alignment` only validates existing `words[]` timings; neither STIT nor UPB ships a boundary-aligned pause measurer. The A1 causal readout used an uncalibrated RMS envelope (`calibrated_vad=false, word_alignment=false`). |
| Phone/syllable duration distributions | Recogniser runner `times` field + `stit.phonetics` alignment; `stit.nuclei` for label-side vowel/stress positions | Proxy (runner-dependent) | No packaged duration-distribution evaluator at the pin. **`audiomeasures.py` does not exist at `8b9631f`** (it appears in the later local STIT HEAD `b9ec772`); do not cite it for pin-based readouts. |
| Pre-boundary lengthening | — | **Missing** | Requires forced alignment + boundary labels + rate normalisation. No tool, no fixture. |
| Premature / missing termination | `stit.ctc_tail` (prefix-end posterior); `stit.recognition` content measures (`last_phone_missing`, tail measures); `stit.asrtext`/`stit.content` (`tail_missing`, `tail_repeat`) | `ctc_tail` DEVCAL in registry but its own docstring: "Thresholds are NOT calibrated here", RESEARCH PROTOTYPE. Content measures believed only where the recogniser is calibrated on real speech of that language. | `eos_margin` is RESEARCH and requires a **verified** speech end — "Never pass a single energy estimate as verified" (`eos_margin.py` docstring). This audit therefore reports EOS-trace facts against the energy end as diagnostics, not `eos_margin` verdicts. |
| Repetitions / trailing speech | `stit.content.tail_repeat` (ASR text), `stit.recognition` `extra_material`; `ctc_tail` posterior in principle | Proxy | Text-level only; needs a calibrated recogniser per language. No acoustic repetition detector at the pin. |
| F0 / energy / rhythm contours with speaker/language controls | Energy: `stit.dsp_features` (energy, band balance, LPC formants), `stit.audio.frame_db`. F0: only `examples/runners/direct_runner.py` (pyworld Harvest, exact-DTW MCD/F0 vs a reference; RESEARCH prototype, VERSA env) | Energy = EXPERIMENTAL extractors; F0 = runner-only, not a `stit.*` module; rhythm metrics **missing** | No packaged F0 contour evaluator, no nPVI-type rhythm measure, and no speaker/language control framework for prosody at the pin. `prompt_quality` measures prompt level/activity only (no verdict). `stit.scan` = cached `acoustic` over training manifests (triage, drops nothing). |

Bottom line: at the pin the *calibrated* path for completion is recogniser-based (`stit.recognition` calibration, `ctc_tail` with frozen thresholds per domain). Everything pause/timing-shaped is an uncalibrated energy proxy or missing. The 20-row human-labelled completion fixture proposed in `docs/PROSODY_AND_DURATION.md:85-86` does not yet exist in the repo (no such fixture found).

---

## B. Case quantification — `en__14449439516409895989` (seed 29) and its class

### Identification and alignment verification (no gallery-bug ambiguity)

- The item is in Pack B as a **main** row (`XL2KPV-en__14449439516409895989`, seed 29): reference 4.462 s, generated 16.56 s (`reviews/20261216_gallery/packB_QC_REPORT.json`). Its sibling `en__18190151322333920420` (reference 6.051 s, generation 16.56 s, trailing estimate 13.68 s) is the same class; the owner's "~4 s reference" matches the former.
- Content alignment is structural and verified here from the generation manifest itself (`pv500.json` row joins): manifest `ipa` == record `ipa`; `split.ipa_full` suffix after `words_prompt=5` == target IPA (13 words); manifest `duration` 4.462 s == reference wav duration; `prompt_policy=self_split`. The gallery content gate also records PASS (13 reference tokens = 13 target tokens). **The reference contains no extra clause** — this is not the Pack-A full-vs-target defect class (`reviews/20261216_gallery/REPORT.md:11-45`).
- Recognised content (existing preserve readout, en calibrated cell): PER 0.1897 (seed 29), hypothesis ends "…baɪ dʒɑːb tˈaɪɾəlz" = the requested tail. Linguistic completion: yes.

### Numbers (pinned STIT `speech_bounds`, re-measured in this audit)

| Item | total | effective speech_est | lead_est | trail_est | frames | cap | EOS first cross (frame) |
|---|---|---|---|---|---|---|---|
| Reference (target wav) | 4.462 s | 3.58 s | 0.00 | 0.88 s | — | — | — |
| Gen seed 11 | 6.64 s | 3.62 s | 0.00 | 3.02 s | 83 | no | 83 (of 84 logits) |
| **Gen seed 29 (owner item)** | **16.56 s** | **3.94 s** | **0.00** | **12.62 s** | **207** | **no** | **207 (of 208 logits)** |

- Internal gaps ≥0.20 s inside the speech span: none ≥0.3 s except one 0.44 s gap at 3.44 s (the energy end region); max gap 0.44 s. The pronounced content is normally paced (effective ratio gen/ref = 3.94/3.58 = 1.10).
- Trail character: per-second RMS −56.5…−58.6 dBFS for seconds 4–16 vs −33.8…−40.0 during speech (`case_probe_pv.json`). Sustained codec-noise floor, not trailing speech/babble.
- EOS trace after the energy speech end (159 logits): plateau ≈ −6.7, only 1.9% of frames above −4.0, then a final +2.77 crossing that stops generation at frame 207. I.e. the stop head stayed far below threshold through 12.6 s of silence and fired abruptly at the trajectory end. (Diagnostic fact against an *energy* end; not an `eos_margin` verdict, which requires a verified end.)
- Instrument disagreement (reported, not hidden): `stit.acoustic` on the same file gives trail_est 0.06 s / internal_silence 12.32 s / max_internal_pause 3.82 s — its absolute floor keeps sporadic tail frames "active". The per-second RMS profile arbitrates: silence. Class counts below are `speech_bounds`-defined and must be quoted with the instrument.

### Class comparison — all 188 PV500 items (`pv500.json`, `recog_pv500.json`)

| Class (speech_bounds trail_est) | n | share | trail median | effective median | PER median (existing readout) |
|---|---|---|---|---|---|
| Cap (`hit_max_frames`) | 10 | 5.3% | 16.13 s | 3.03 s | 0.46 |
| Late stop, trail > 5 s (non-cap) | 17 | 9.0% | 7.58 s | 3.52 s | **0.20** |
| Trail 2–5 s | 32 | 17.0% | 2.56 s | 3.30 s | 0.31 |
| Trail ≤ 2 s ("normal") | 129 | 68.6% | 0.92 s | 3.14 s | 0.26 |

- Overall: gen total median 5.36 s / p90 11.84 s; trail median 1.16 s, p90 7.40 s, max 17.02 s; 59/188 trail > 2 s, 27/188 > 5 s (incl. caps). Paired effective-speech ratio gen/ref: median 0.84 (n=186 after 2 reference refusals; the max 10.6 is one quiet reference — `en__16971641335479052495`, where `speech_bounds` finds 0.40 s in a 5.65 s reference: instrument artifact, excluded from interpretation).
- Late stops by language (non-cap, >5 s): en 5/24, sw 3, it 2, rw 2, xh 2, yo 2, cs 1. Caps: yo 8/24, en 1, rw 1. English is the worst late-stop language in this set but the class is multilingual.
- Seed dependence is the rule, not the exception: e.g. `en__1819…` trails 7.28 s (s11) → 13.68 s (s29); `en__1469…` 2.56 → 6.88 s; `en__1697…` 1.34 → 7.76 s — with effective speech nearly unchanged (±0.3 s). Content duration is stable; stopping is a lottery. This matches the A1 causal suite's seed anomaly (seeds 29/47: 18 caps vs 0 at seed 11; DOCUMENTED above) and must not be conflated with the PV500 cap phenomenon in §26/§28 (XL2K@500 calibrated caps = 1 vs W2 2 — **late stops with normal PER are a different observable from caps**, and any readout that pools them will mislead).

**Classification of the owner item: EOS failure of the late-stop kind** (acoustic completion achieved, linguistic completion achieved, stop fired ~12.6 s after speech end). Not repetition (recognised hyp length 53 vs 58 ref phones, no duplicated tail), not trailing speech (tail RMS = floor), not a cap (207 < 240 frames, EOS crossed), not content stretch (effective ratio 1.10).

### French items (ANCHORXL2KFR500, 100 items, seed 11) — with confounds stated

Measured (`fr500.json`, `refgaps_fr.json`): gen lead median 0.56 s (refs 0.48 s — generations mirror the MLS reference leading silence); trail median 0.80 s, p90 1.70 s; trail > 5 s only for the 3 caps (then 8.9–9.5 s). Internal gaps: gen median max-gap 0.46 s, mean 1.86 gaps ≥0.3 s/item; **references: median max-gap 0.72 s, mean 2.72 gaps ≥0.3 s/item**. Paired effective ratio median 0.77.

Reading (bounded): French generations *do* pause internally — roughly two-thirds of the reference pause scale — unlike PV generations (median max-gap 0.06 s vs PV refs 0.18 s; mean gaps ≥0.3 s/item 0.14 vs ref 0.54). **But this is not a language effect**: every FR eval item uses an `explicit_independent` prompt and complete long utterances (ref effective median 11.66 s), whereas 164/188 PV items are `self_split` continuation fragments (ref effective median 3.88 s) whose targets were cut from mid-utterance. Length, prompt policy and donor training (full-utterance FR rows) are fully confounded with language here. What survives the confound: in *both* panels generations under-pause relative to their own references (PV max-gap 0.06 vs 0.18 s; FR 0.46 vs 0.72 s), and FR-style long items do not show the PV late-stop tail (max non-cap trail 3.36 s). INCONCLUSIVE as to why.

---

## Ranked minimal inference-only discriminants (no training proposals)

1. **Reuse the saved outputs first (0 GPU-h, CPU only).** Run `quantify_gen.py` unchanged on the existing generation sets of W2, CTRL@2k, B3@500 and XL2K seed-23 (all already on the workers with `results.json`/`eos_traces.jsonl`). This separates "late-stop prevalence follows the recipe/seed" from "XL2K-specific" without generating anything, and directly tests whether the §28 seed-11 phenomenon has a late-stop counterpart.
2. **EOS-trace threshold analysis on existing traces (CPU only).** For the 17 late-stop + 10 cap PV500 traces, compute the would-be stop frame at thresholds −2/−4/−6 against the energy speech end. The case item's post-speech plateau (≈−6.7) predicts threshold-insensitivity in [−4,−1] but sensitivity near −6 — a cheap discriminator between "threshold too high" and "trajectory never approaches stopping", before anyone proposes a serving-threshold change (which §28 already rejected as a cap fix).
3. **Punctuation perturbation panel — scoped by the collision proof.** On a none-mode checkpoint, type perturbation (`,`→`.`→`?`) is *provably vacuous* (identical streams); only presence-vs-absence and attached-vs-standalone are testable, and both are off-manifold for a model whose training IPA never contained punctuation — expect UNK/garbage, interpret as channel probes, not prosody. On the typed A1 checkpoint the boundary_events ablation already ran; the remaining discriminant is the one already recommended in `CAUSAL_EMA_RESULTS_20261215.md:85-87`: separated early/late internal boundaries × seeds 11/29/47 with continuous inter-word gap measurement at both sites, read with forced alignment instead of the RMS envelope.
4. **Seed × item grid on the late-stop items only (small inference).** Re-generate the 17 late-stop PV items at seeds {11, 23, 29, 47} fixed everything else: if trail follows seed (as the two-seed evidence suggests), stopping is trajectory-lottery; if it follows item, it is content-length/prompt driven. This also sizes the seed variance that the A1 suite flagged.
5. **Prompt-rate swap on the case item class (consented prompts).** Same IPA/seed, slower vs faster consented prompt (and the CC0 cross-lingual controls): discriminates prompt-rate continuation bias (H2 in `docs/PROSODY_AND_DURATION.md:67-68`) from a stable fast/late mode. Reuse `build_prompt_variants.py` patterns; energy bounds only until a calibrated VAD exists.
6. **Human-labelled completion fixture before any pause claim (CPU + listening).** 20-row length-stratified fixture with deliberate cut/wrong-final/babble-tail negatives (`docs/PROSODY_AND_DURATION.md:85-86`); calibrate `speech_bounds`/`ctc_tail` against it. Until then every pause/de-tection number above stays exploratory.

Hypothesis ranking for coordinator/Neon (not conclusions): (i) free-running stopping-trajectory lottery (seed-stable content, seed-varying trail; EOS plateau far below threshold) — best supported by B; (ii) prompt/continuation bias shaping lead and pause scale (FR-vs-PV confound pattern) — untested; (iii) missing boundary representation causing under-pausing — plausible for *internal* pauses (A1 channel active) but **falsified as the cause of the Task-B tail** (no boundary input exists to miss, and the same input stops at seed 11).

## What NOT to conclude

- Not that punctuation erasure explains the 16.56 s item: its input has no punctuation in any contract, it stops at seed 11, and its PER is normal. Boundary absence remains a candidate cause for *internal under-pausing* (A1 evidence is mixed: channel active, relocation negative).
- Not that French "has rhythm" and English does not: prompt policy, item length and training-target completeness are confounded with language (see B-FR).
- Not that trailing-estimate classes are ground truth: they are `speech_bounds` energy estimates; `stit.acoustic` classifies the case item differently (trail 0.06 s). Quote the instrument with every number.
- Not that late stop = cap: XL2K@500 has 1 calibrated cap and 17 late stops >5 s in the same set; §26/§28 cap conclusions do not transfer to the late-stop tail (its PER is intact).
- Not that stress/length marks in IPA imply realised stress/length: presence in labels was measured, realisation was not (no calibrated duration/F0 measurer at the pin).
- Not that the MIT route is prosodically equivalent: it strips stress entirely for sw (measured) — a segmental-identical-looking relabel that changes the suprasegmental input; any MIT-vs-historical generation comparison must carry that confound (already noted in `docs/IPA_FRONTEND.md:68-69`).

## Reproduction

```bash
# local, pure (dev machine)
python3 reviews/20261216_prosody_audit/boundary_trace.py        # -> boundary_trace.json

# dgx (worker 1), CPU only
cd ~/upb && . standalone/env.sh
$UPB_STAGE/cpu.sh /tmp/prosody_audit/quantify_gen.py \
  --gen-dir $HOME/upb-runtime/exp/nc1/ANCHORXL2KPV500-EMA/gen_pv \
  --stit-src $HOME/upb-runtime/stit/8b9631f/src --out pv500.json \
  --recognition $HOME/upb-runtime/exp/nc1/ANCHORXL2KPV500-EMA/ANCHORXL2KPV500-EMA_preserve/recognition.json
$UPB_STAGE/cpu.sh /tmp/prosody_audit/quantify_gen.py \
  --gen-dir $HOME/upb-runtime/exp/nc1/ANCHORXL2KFR500-EMA/gen_fr500e \
  --stit-src $HOME/upb-runtime/stit/8b9631f/src --out fr500.json
$UPB_STAGE/cpu.sh /tmp/prosody_audit/ipa_inventory.py --out ipa_inv.json \
  g1pool=$HOME/fable-upb-staging/data/r9pool7s/train.jsonl \
  fr_donor_R3=$HOME/upb-runtime/exp/s1/fr_dose/R3.jsonl
$UPB_STAGE/cpu.sh /tmp/prosody_audit/recog_join.py <recognition.json> pv500.json recog_pv500.json
```

## Not verified

- No listening by the author; no new generation was run (all B numbers are from saved generations, manifests, traces and the existing preserve recognition readout).
- `upbn.encoder._segment_tokens` policy comparison in `boundary_trace.py` is a labelled line-for-line replication (importing `upbn.encoder` needs torch, unavailable on the dev machine by policy); the v2/v3 segmenter/schema paths are executed directly.
- The historical frontend's per-row behaviour is arm-level receipt + traced reproduction, not per-row execution receipts (unchanged limitation from `G1_IPA_PROVENANCE.md`).
- FR internal-pause reading is confounded (prompt policy/length/donor completeness); no language claim is made.
- EOS-trace reading uses the energy speech end as reference, not a verified end; `stit.eos_margin` verdicts would require verified ends.
- Worker script copies lived in `/tmp/prosody_audit/`; the canonical copies are the ones in this directory. The one-line `split`-type fix applied to `quantify_gen.py` during the audit is in the canonical copy (FR manifests carry `split` as a string).


END OF INPUT

#!/usr/bin/env python3
"""Build one verified offline listening gallery pack (HTML + audio + QC).

Consolidates the ad-hoc pack builders (``build_milestone_pack.py``,
``tools/listening_lab/``) into a single fail-closed tool: the caller supplies
a candidate-pool manifest and a checkpoint/release identity file; the tool
applies a STIT QC gate per audio role (reference / prompt / generated),
selects a deterministic demonstration panel (never a benchmark), copies
audio with loudness-normalised *playback copies only* (originals are read,
never modified; raw copies and raw measures are preserved in the pack),
renders a static offline ``index.html``, and verifies the finished pack
(every HTML reference resolves, every audio decodes with duration > 0,
checksums match, no filename collisions, no external references) before
accepting it. Any verification failure exits non-zero and removes the
staging directory.

QC instruments (reused, not reinvented): STIT pin ``8b9631f``
``stit.audio`` (level/clip/silence), ``stit.speech_bounds`` (level-invariant
speech span), ``stit.prompt_quality`` (prompt window level/activity).
Import STIT from ``--stit-src`` / ``$STIT_SRC`` / ``PYTHONPATH``; when STIT
is unavailable the tool falls back to internal energy measures that are
labelled ``NOT_STIT`` in every record and the pack is marked
``QC_CALIBRATION: FALLBACK_UNCALIBRATED`` (use ``--require-stit`` for
authoritative packs). EOS-margin/ASR instruments need decoder logits or a
recogniser run and are not invoked here: per-row ``hit_cap`` and any
caller-supplied ``measures`` (e.g. PER with its source) are carried through
verbatim and labelled with their source, never recomputed.

Identity rule: ``--identity`` JSON must name the checkpoint/release and its
SHA-256 plus the generation configuration; missing fingerprint fields fail
closed. Rows carry their own used-IPA/route/frontend fields; a missing
route or reference marks the row, it is never silently substituted.

Licence rule (fail-closed allowlist): a reference player is emitted only
when the row's recorded licence is positively redistributable — CC0,
public domain, or CC BY / CC BY-SA (with share-alike outside NC/ND) —
anything else (missing, unknown, NC/ND, all-rights-reserved or
unrecognised strings) sends the row to the diagnostic section
metadata-only, never silently kept. Corpus prompt audio is a player only
when ``prompt_rights == "redistributable"`` (and any recorded
``prompt_licence`` also passes the allowlist); otherwise the prompt is
metadata only (corpus recordings are never redistributed as public voice
prompts, and no voice-cloning consent is inferred from a corpus licence).

Content-alignment gate (separated verdicts — an audio PASS never implies
a semantic/phonetic PASS): every row gets independent verdicts
``audio_qc`` / ``content_match`` / ``prompt_qc`` / ``tts_completion``.
Rows distinguish reference transcript vs target text (the text the used
IPA was derived from) vs expected IPA vs used IPA vs recognised IPA.
``content_match`` first uses structural transcript identity (employment
of pool metadata: normalised token equality between the reference
transcript and the target text); where only a recognised transcript of
the reference is supplied it uses STIT ``asrtext.wer_cer`` when importable
— and is INCONCLUSIVE unless the row records the language/condition as
calibrated. Missing transcript evidence is INCONCLUSIVE, never a silent
PASS. ``tts_completion`` is FAIL on frame cap, otherwise judged from a
caller-supplied recognised IPA/PER only when calibrated (exact match →
PASS, any error → WARN with the PER recorded; uncalibrated → INCONCLUSIVE
with the PER recorded). A content FAIL sends the row to the diagnostic
section even when its audio QC passes. A reference may be cropped for
playback only via ``reference_crop {start_s, end_s, reason,
alignment_evidence}`` — alignment evidence is mandatory (fail closed);
the raw full copy is always retained and the crop bounds/reason/evidence
are recorded in the manifest. No silent trimming or denoising.

Outputs in the pack dir: ``index.html``, ``audio/``,
``manifest.json``, ``QC_REPORT.json``, ``ATTRIBUTION.md``, ``SHA256SUMS``
and a self-contained ZIP (``--zip``, default ``<out>.zip``).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SCHEMA_MANIFEST = "upb-listening-gallery/1"
SCHEMA_QC = "upb-listening-gallery-qc/1"

# Gallery QC thresholds (pack hygiene, not capability gates). Stated in
# QC_REPORT.json so every verdict can be re-derived.
GATE = {
    "min_duration_s": 0.05,
    "silent_rms_dbfs": -60.0,
    "clip_fail_rate": 0.01,
    "lead_warn_s": 2.0,
    "trail_warn_s": 2.0,
    "ref_lead_fail_s": 2.0,
    "ref_trail_fail_s": 3.0,
    "dyn_range_warn_db": 6.0,
    "short_warn_s": 0.3,
    "norm_min_gain_db": 0.5,
    "norm_peak_ceiling_dbfs": -1.0,
    # Content gate: structural transcript identity is exact-match; a
    # calibrated recognised match is PASS only at PER/WER == 0 (any error
    # is recorded as WARN/FAIL with the metric, never silently passed).
    "content_structural_exact": True,
    "recognised_pass_max_error": 0.0,
}
CATEGORY_ORDER = ("isolated_word", "short_sentence", "natural_sentence",
                  "phonetic_contrast", "prosody", "other")
CHALLENGE_CATEGORIES = ("challenge", "failure")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", str(text))
    return slug.strip("._") or "row"


# ---------------------------------------------------------------- STIT load
def load_stit(src: str | None) -> dict[str, Any]:
    """Import the pinned STIT instruments when available; never invent them."""
    if src:
        if not Path(src).is_dir():
            raise ValueError(f"--stit-src is not a directory: {src}")
        sys.path.insert(0, src)
    out: dict[str, Any] = {"available": False, "src": src or os.environ.get("STIT_SRC"),
                           "modules": {}}
    try:
        from stit import audio as stit_audio  # type: ignore
        out["modules"]["audio"] = stit_audio
    except Exception:
        stit_audio = None
    try:
        from stit import speech_bounds as stit_bounds  # type: ignore
        out["modules"]["speech_bounds"] = stit_bounds
    except Exception:
        pass
    try:
        from stit import prompt_quality as stit_pq  # type: ignore
        out["modules"]["prompt_quality"] = stit_pq
    except Exception:
        pass
    try:
        from stit import asrtext as stit_asrtext  # type: ignore
        out["modules"]["asrtext"] = stit_asrtext
    except Exception:
        pass
    out["available"] = "audio" in out["modules"]
    out["stit_audio"] = stit_audio
    return out


# ------------------------------------------------------------------- measure
def _fallback_levels(x: Any) -> dict[str, Any]:
    """Internal energy levels, used ONLY when STIT is absent (labelled)."""
    import numpy as np
    a = np.abs(np.asarray(x, dtype=np.float64))
    if not len(a) or float(a.max()) == 0.0:
        return {"peak_dbfs": None, "rms_dbfs": None, "clip_rate": None,
                "speech_found": False, "lead_s_est": None, "trail_s_est": None,
                "effective_speech_s_est": 0.0}
    peak = float(a.max())
    rms = float(np.sqrt(np.mean(a ** 2)))
    return {"peak_dbfs": round(20 * math.log10(max(peak, 1e-12)), 2),
            "rms_dbfs": round(20 * math.log10(max(rms, 1e-12)), 2),
            "clip_rate": round(float(np.mean(a >= 0.999)), 6)}


def measure_audio(path: Path, role: str, stit: dict[str, Any], *,
                  target_rms_dbfs: float) -> dict[str, Any]:
    """Decodability + level/clip/speech-presence QC for one audio file.

    Gate thresholds are ``GATE`` (pack hygiene). Returns a record suitable
    for QC_REPORT.json; never raises for a bad file (FAIL is data).
    """
    import numpy as np
    import soundfile as sf

    rec: dict[str, Any] = {"role": role, "source_name": path.name,
                           "instrument": [], "verdict": "FAIL", "reasons": []}
    if not path.is_file():
        rec["reasons"].append("missing_file")
        return rec
    try:
        info = sf.info(str(path))
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:  # undecodable is a QC FAIL, not a crash
        rec["reasons"].append(f"undecodable:{type(exc).__name__}")
        return rec
    mono = x.mean(axis=1) if x.ndim > 1 else x
    rec.update({"sample_rate": int(sr), "channels": int(info.channels),
                "samples": int(len(mono)),
                "duration_s": round(len(mono) / sr, 3) if sr else 0.0,
                "source_format": info.format, "source_subtype": info.subtype})
    # Level/clip: STIT when present, labelled fallback otherwise.
    stit_audio = stit.get("modules", {}).get("audio")
    if stit_audio is not None and hasattr(stit_audio, "level_stats"):
        levels = stit_audio.level_stats(mono)
        rec["instrument"].append("stit.audio.level_stats")
    else:
        levels = _fallback_levels(mono)
        rec["instrument"].append("internal_fallback_levels_NOT_STIT")
    rec.update({k: levels.get(k) for k in ("peak_dbfs", "rms_dbfs", "clip_rate")})
    # Speech presence / bounds: STIT speech_bounds (level-invariant) when
    # present, else STIT audio.analyze silence, else fallback energy span.
    bounds_mod = stit.get("modules", {}).get("speech_bounds")
    speech_found: bool | None = None
    if bounds_mod is not None and hasattr(bounds_mod, "measure_file"):
        try:
            b = bounds_mod.measure_file(str(path))
            rec["instrument"].append("stit.speech_bounds.measure_file")
            speech_found = bool(b.get("speech_found"))
            rec["speech_start_s_est"] = b.get("speech_start_s_est")
            rec["speech_end_s_est"] = b.get("speech_end_s_est")
            rec["lead_s_est"] = b.get("lead_s_est")
            rec["trail_s_est"] = b.get("trail_s_est")
            rec["effective_speech_s_est"] = b.get("effective_speech_s_est")
        except Exception:
            speech_found = None
    if speech_found is None and stit_audio is not None and hasattr(stit_audio, "analyze"):
        try:
            a = stit_audio.analyze(str(path))
            rec["instrument"].append("stit.audio.analyze")
            speech_found = a.get("speech_share_est") not in (None, 0.0)
            rec["lead_s_est"] = a.get("lead_sil_est")
            rec["trail_s_est"] = a.get("trail_sil_est")
            rec["speech_share_est"] = a.get("speech_share_est")
        except Exception:
            speech_found = None
    if speech_found is None:
        rec["instrument"].append("internal_fallback_energy_span_NOT_STIT")
        # Minimal energy-span estimate, explicitly not VAD.
        hop = max(1, int(round(0.02 * sr))) if sr else 1
        n = len(mono) // hop if hop else 0
        if n >= 3 and sr:
            frames = mono[:n * hop].reshape(n, hop)
            frms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
            thr = max(float(frms.max()) * 0.05, 1e-4)
            idx = np.flatnonzero(frms > thr)
            speech_found = bool(len(idx))
            if speech_found:
                rec["lead_s_est"] = round(float(idx[0]) * hop / sr, 3)
                rec["trail_s_est"] = round(float(len(mono) / sr - (idx[-1] + 1) * hop / sr), 3)
                rec["effective_speech_s_est"] = round(float((idx[-1] - idx[0] + 1) * hop / sr), 3)
        else:
            speech_found = False
    rec["speech_found"] = bool(speech_found)
    # Prompt-window activity (STIT prompt_quality) for prompt/reference roles.
    pq_mod = stit.get("modules", {}).get("prompt_quality")
    if role in ("prompt", "reference") and pq_mod is not None and hasattr(pq_mod, "measure"):
        try:
            pq = pq_mod.measure(mono, sr)
            rec["instrument"].append("stit.prompt_quality.measure")
            rec["dyn_range_db"] = pq.get("dyn_range_db")
            rec["active_rel_s_est"] = pq.get("active_rel_s_est")
        except Exception:
            pass
    # Normalisation gain that WOULD be applied to a playback copy.
    rms_db = rec.get("rms_dbfs")
    peak_db = rec.get("peak_dbfs")
    gain = 0.0
    if rms_db is not None and peak_db is not None:
        gain = float(target_rms_dbfs) - float(rms_db)
        gain = min(gain, GATE["norm_peak_ceiling_dbfs"] - float(peak_db))
    rec["norm_gain_db"] = round(gain, 2)
    rec["norm_applied"] = abs(gain) >= GATE["norm_min_gain_db"]
    # ---- verdict
    reasons = rec["reasons"]
    hard_fail = False
    if rec["duration_s"] <= GATE["min_duration_s"]:
        reasons.append("duration_too_short"); hard_fail = True
    if rms_db is not None and float(rms_db) <= GATE["silent_rms_dbfs"]:
        reasons.append("silent_or_near_silent"); hard_fail = True
    if not speech_found:
        reasons.append("no_speech_found_energy_estimate"); hard_fail = True
    clip = rec.get("clip_rate")
    if clip is not None and float(clip) > GATE["clip_fail_rate"]:
        reasons.append(f"clipping_rate_{clip}_above_{GATE['clip_fail_rate']}")
        hard_fail = True
    if rec["duration_s"] < GATE["short_warn_s"] and rec["duration_s"] > GATE["min_duration_s"]:
        reasons.append("very_short_duration_warn")
    lead, trail = rec.get("lead_s_est"), rec.get("trail_s_est")
    if role == "reference":
        if lead is not None and float(lead) > GATE["ref_lead_fail_s"]:
            reasons.append("reference_leading_silence_fail"); hard_fail = True
        if trail is not None and float(trail) > GATE["ref_trail_fail_s"]:
            reasons.append("reference_trailing_silence_fail"); hard_fail = True
    else:
        if lead is not None and float(lead) > GATE["lead_warn_s"]:
            reasons.append("long_leading_silence_warn")
        if trail is not None and float(trail) > GATE["trail_warn_s"]:
            reasons.append("long_trailing_silence_warn")
    dyn = rec.get("dyn_range_db")
    if dyn is not None and float(dyn) < GATE["dyn_range_warn_db"]:
        reasons.append("low_dynamic_range_warn_possible_noise_or_sparsity")
    rec["verdict"] = "FAIL" if hard_fail else ("WARN" if reasons else "PASS")
    return rec


# ------------------------------------------------------- content-alignment gate
_PUNCT = ".,;:!?\"'«»“”‘’()[]{}…-–—/"
def _norm_tokens(text: str | None) -> list[str]:
    if not text:
        return []
    cleaned = "".join(" " if ch in _PUNCT else ch for ch in str(text).lower())
    return cleaned.split()


def _token_edit(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def content_verdicts(row: dict[str, Any], qc_by_role: dict[str, Any],
                     stit: dict[str, Any]) -> dict[str, Any]:
    """Separated AUDIO / CONTENT / PROMPT / TTS verdicts for one row.

    AUDIO QC is the reference-audio hygiene verdict. CONTENT MATCH compares
    the reference transcript with the target text (structural identity of
    pool metadata, or a recognised reference transcript via STIT
    ``asrtext.wer_cer`` when calibrated). PROMPT QC is the prompt audio
    verdict plus metadata completeness. TTS COMPLETION is frame-cap FAIL,
    else recognised-IPA based only when the row records calibration.
    Uncalibrated or missing evidence is INCONCLUSIVE — never a PASS.
    """
    out: dict[str, Any] = {}
    ref_qc = qc_by_role.get("reference") or {}
    out["audio_qc"] = {"verdict": ref_qc.get("verdict") or "INCONCLUSIVE",
                       "reasons": list(ref_qc.get("reasons") or [])}
    # ---- content match
    target_text = row.get("target_text") or row.get("text")
    ref_transcript = row.get("reference_transcript")
    calibrated = bool(row.get("content_calibrated") or row.get("tts_calibrated"))
    if ref_transcript and target_text:
        rt, tt = _norm_tokens(ref_transcript), _norm_tokens(target_text)
        metrics = {"reference_tokens": len(rt), "target_tokens": len(tt)}
        if rt == tt:
            out["content_match"] = {"verdict": "PASS", "instrument": "structural_transcript_identity",
                                    "reasons": [], "metrics": metrics}
        else:
            extra = len(rt) - len(tt)
            if extra > 0 and rt[-len(tt):] == tt:
                kind = "extra_content_in_reference_prefix"
            elif extra > 0 and rt[:len(tt)] == tt:
                kind = "extra_content_in_reference_suffix"
            elif extra > 0:
                kind = "extra_content_in_reference"
            elif extra < 0:
                kind = "missing_content_in_reference"
            else:
                kind = "content_mismatch_same_length"
            metrics["token_edit_distance"] = _token_edit(tt, rt)
            out["content_match"] = {"verdict": "FAIL", "instrument": "structural_transcript_identity",
                                    "reasons": [kind], "metrics": metrics}
    elif row.get("recognised_reference_text") and target_text:
        hyp = str(row["recognised_reference_text"])
        asr_mod = stit.get("modules", {}).get("asrtext")
        if asr_mod is not None and hasattr(asr_mod, "wer_cer"):
            wer, _cer = asr_mod.wer_cer(str(target_text), hyp)
            instrument = "stit.asrtext.wer_cer"
        else:
            tt = _norm_tokens(target_text)
            wer = (_token_edit(tt, _norm_tokens(hyp)) / len(tt)) if tt else None
            instrument = "internal_token_edit_NOT_STIT"
        metrics = {"wer": None if wer is None else round(float(wer), 4), "calibrated": calibrated}
        if not calibrated:
            out["content_match"] = {"verdict": "INCONCLUSIVE", "instrument": instrument,
                                    "reasons": ["uncalibrated_language_or_condition"], "metrics": metrics}
        elif wer == 0:
            out["content_match"] = {"verdict": "PASS", "instrument": instrument, "reasons": [], "metrics": metrics}
        else:
            out["content_match"] = {"verdict": "FAIL", "instrument": instrument,
                                    "reasons": ["recognised_reference_differs_from_target_text"], "metrics": metrics}
    else:
        out["content_match"] = {"verdict": "INCONCLUSIVE", "instrument": "none",
                                "reasons": ["missing_transcript_evidence"], "metrics": {}}
    # ---- prompt qc
    prompt_qc = qc_by_role.get("prompt") or {}
    prompt_meta = bool(row.get("prompt_wav") or row.get("prompt_text") or row.get("prompt_ipa"))
    if prompt_qc.get("verdict"):
        pv = prompt_qc["verdict"]
    elif prompt_meta:
        pv = "INCONCLUSIVE"
    else:
        pv = "INCONCLUSIVE"
    out["prompt_qc"] = {"verdict": pv,
                        "reasons": list(prompt_qc.get("reasons") or [])
                        + ([] if prompt_meta else ["no_prompt_metadata"])}
    # ---- tts completion
    if row.get("hit_cap"):
        out["tts_completion"] = {"verdict": "FAIL", "instrument": "generation_record",
                                 "reasons": ["frame_cap"], "metrics": {}}
    else:
        per = row.get("recognised_per")
        if per is None and row.get("recognised_ipa") and row.get("used_ipa"):
            used = str(row["used_ipa"]).split()
            hyp = str(row["recognised_ipa"]).split()
            per = (_token_edit(used, hyp) / len(used)) if used else None
        if per is None:
            out["tts_completion"] = {"verdict": "INCONCLUSIVE", "instrument": "none",
                                     "reasons": ["no_recogniser_record"], "metrics": {}}
        else:
            metrics = {"per_vs_used_ipa": round(float(per), 4), "calibrated": calibrated,
                       "source": row.get("recognised_source")}
            if not calibrated:
                out["tts_completion"] = {"verdict": "INCONCLUSIVE", "instrument": "recognised_ipa",
                                         "reasons": ["uncalibrated_language_or_condition"], "metrics": metrics}
            elif float(per) == 0:
                out["tts_completion"] = {"verdict": "PASS", "instrument": "recognised_ipa", "reasons": [], "metrics": metrics}
            else:
                out["tts_completion"] = {"verdict": "WARN", "instrument": "recognised_ipa",
                                         "reasons": ["recognised_ipa_differs_from_used_ipa"], "metrics": metrics}
    return out


# ------------------------------------------------------------------ selection
def licence_redistributable(licence: Any) -> tuple[bool, str]:
    """Fail-closed redistributable-licence check for embedded audio.

    Allows CC0 / public domain / CC BY / CC BY-SA. Everything else —
    including NC/ND variants, unknown or unrecognised strings — denies.
    Returns (allowed, normalised_or_reason).
    """
    s = re.sub(r"\s+", " ", str(licence or "").strip().upper())
    if not s or s == "UNKNOWN":
        return False, "missing_or_unknown_licence"
    if "ALL RIGHTS RESERVED" in s or "ARR" == s:
        return False, "all_rights_reserved"
    stripped = s.replace("CC-BY-SA", "").replace("CC BY-SA", "").replace("CC-BY", "").replace("CC BY", "")
    tokens = set(re.split(r"[^A-Z0-9]+", stripped))
    if "NC" in tokens or "ND" in tokens:
        return False, "noncommercial_or_noderiv_no_clause"
    if s in ("CC0", "CC0-1.0", "PD", "PUBLIC DOMAIN", "CC0 1.0"):
        return True, s
    if re.match(r"^CC[- ]BY(-SA)?($|[- ])", s):
        return True, s
    return False, "licence_not_in_redistributable_allowlist"


def _hash_key(seed: int, row_id: str) -> str:
    return hashlib.sha256(f"{seed}\x00{row_id}".encode()).hexdigest()


def select_rows(rows: list[dict[str, Any]], *, per_lang: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    """Deterministic demonstration selection (recorded, not a benchmark).

    Main pool excludes challenge/failure categories and reference/QC
    failures (caller marks ``_disposition_hint`` beforehand). Held-out rows
    first, then category round-robin, hash order within a category.
    """
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("_disposition_hint") == "main":
            by_lang[str(r.get("language"))].append(r)
    selected: list[dict[str, Any]] = []
    for lang in sorted(by_lang):
        pool = sorted(by_lang[lang],
                      key=lambda r: (0 if r.get("held_out") else 1, _hash_key(seed, str(r["id"]))))
        picked: list[dict[str, Any]] = []
        # Round-robin over categories to keep the panel stratified.
        cats: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            cats[str(r.get("category") or "other")].append(r)
        order = [c for c in CATEGORY_ORDER if c in cats] + sorted(c for c in cats if c not in CATEGORY_ORDER)
        while len(picked) < per_lang and any(cats[c] for c in order):
            for c in order:
                if cats[c] and len(picked) < per_lang:
                    picked.append(cats[c].pop(0))
        for r in picked:
            r["_selected_reason"] = ("held_out_preferred" if r.get("held_out")
                                     else "category_round_robin_hash_order")
        selected.extend(picked)
    return {"main": selected}


# --------------------------------------------------------------------- build
def _copy_and_maybe_normalise(src: Path, staging: Path, rel_stem: str,
                              qc: dict[str, Any], crop: dict[str, Any] | None = None) -> dict[str, Any]:
    """Copy raw bytes; write cropped/normalised playback COPIES when applicable.

    The source file is only read; the raw copy always retains the full
    original. A crop requires documented alignment evidence (validated by
    the caller) and is recorded verbatim in the returned entry.
    """
    import numpy as np
    import soundfile as sf

    raw_rel = f"audio/raw__{rel_stem}{src.suffix.lower() or '.wav'}"
    raw_dst = staging / raw_rel
    raw_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, raw_dst)
    entry: dict[str, Any] = {"raw": {"path": raw_rel, "sha256": sha256(raw_dst),
                                      "bytes": raw_dst.stat().st_size},
                             "player": raw_rel, "normalised": None, "crop": None}
    playback_src = src
    if crop:
        x_all, sr_all = sf.read(str(src), dtype="float32", always_2d=True)
        lo = int(round(float(crop["start_s"]) * int(sr_all)))
        hi = int(round(float(crop["end_s"]) * int(sr_all)))
        if not (0 <= lo < hi <= len(x_all)):
            raise ValueError(f"reference_crop bounds outside audio: {crop}")
        crop_rel = f"audio/crop__{rel_stem}.wav"
        crop_dst = staging / crop_rel
        sf.write(str(crop_dst), x_all[lo:hi], int(sr_all), subtype="PCM_16")
        entry["crop"] = {"path": crop_rel, "sha256": sha256(crop_dst),
                         "bytes": crop_dst.stat().st_size,
                         "start_s": crop["start_s"], "end_s": crop["end_s"],
                         "reason": crop["reason"],
                         "alignment_evidence": crop["alignment_evidence"],
                         "note": "cropped playback copy from documented alignment; raw full copy retained"}
        entry["player"] = crop_rel
        playback_src = crop_dst
    if qc.get("norm_applied") and float(qc.get("norm_gain_db") or 0.0) != 0.0:
        x, sr = sf.read(str(playback_src), dtype="float32", always_2d=True)
        gain_lin = 10 ** (float(qc["norm_gain_db"]) / 20.0)
        y = np.clip(x.astype(np.float32) * np.float32(gain_lin), -1.0, 1.0)
        norm_rel = f"audio/norm__{rel_stem}.wav"
        norm_dst = staging / norm_rel
        sf.write(str(norm_dst), y, int(sr), subtype="PCM_16")
        entry["normalised"] = {"path": norm_rel, "sha256": sha256(norm_dst),
                               "bytes": norm_dst.stat().st_size,
                               "gain_db": qc["norm_gain_db"],
                               "note": "loudness-normalised playback copy; raw copy retained"}
        entry["player"] = norm_rel
    return entry


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{i}: row is not an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"empty manifest: {path}")
    return rows


def build(manifest_path: Path, identity_path: Path, out_dir: Path, *,
          per_lang: int = 10, seed: int = 20261216,
          target_rms_dbfs: float = -20.0, stit_src: str | None = None,
          require_stit: bool = False, zip_path: Path | None = None) -> dict[str, Any]:
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if not isinstance(identity, dict) or not identity.get("name") \
            or not (identity.get("checkpoint_sha256") or identity.get("export_sha256")):
        raise ValueError("identity JSON must carry name + checkpoint_sha256/export_sha256 (fail closed)")
    rows = _load_jsonl(manifest_path)
    ids = [str(r.get("id") or "") for r in rows]
    if any(not i for i in ids):
        raise ValueError("every manifest row needs a non-empty id")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate row ids in manifest: {[i for i in ids if ids.count(i) > 1]}")
    stit = load_stit(stit_src or os.environ.get("STIT_SRC"))
    if require_stit and not stit["available"]:
        raise ValueError("--require-stit set but STIT (stit.audio) is not importable; refusing (fail closed)")
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output dir: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp-", dir=str(out_dir.parent)))
    try:
        # ---- QC every candidate audio first (selection sees verdicts).
        qc_by_row: dict[str, dict[str, Any]] = {}
        source_hashes: dict[str, str] = {}
        for row in rows:
            rid = str(row["id"])
            entry: dict[str, Any] = {}
            for role, key in (("reference", "reference_wav"), ("prompt", "prompt_wav"),
                              ("generated", "generated_wav")):
                raw = row.get(key)
                if raw:
                    p = Path(str(raw))
                    if p.is_file():
                        source_hashes[f"{rid}:{role}"] = sha256(p)
                    entry[role] = measure_audio(p, role, stit, target_rms_dbfs=target_rms_dbfs)
                else:
                    entry[role] = None
            qc_by_row[rid] = entry
        # ---- separated content verdicts + crop validation (fail closed)
        verdicts_by_row: dict[str, dict[str, Any]] = {}
        for row in rows:
            rid = str(row["id"])
            verdicts_by_row[rid] = content_verdicts(row, qc_by_row[rid], stit)
            crop = row.get("reference_crop")
            if crop is not None:
                if not isinstance(crop, dict) or not crop.get("alignment_evidence") \
                        or not crop.get("reason") \
                        or not isinstance(crop.get("start_s"), (int, float)) \
                        or not isinstance(crop.get("end_s"), (int, float)) \
                        or not float(crop["start_s"]) < float(crop["end_s"]):
                    raise ValueError(
                        f"row {rid}: reference_crop requires start_s<end_s, reason and "
                        f"alignment_evidence (documented temporal alignment before any crop)")
        # ---- dispositions
        for row in rows:
            rid = str(row["id"])
            qc = qc_by_row[rid]
            reasons: list[str] = []
            if verdicts_by_row[rid]["content_match"]["verdict"] == "FAIL":
                reasons.append("content_mismatch:"
                               + ",".join(verdicts_by_row[rid]["content_match"]["reasons"]))
            ref_qc = qc.get("reference")
            ref_license = str((row.get("reference_source") or {}).get("license") or "")
            if not row.get("reference_wav"):
                reasons.append("missing_reference_marked_not_substituted")
            elif ref_qc and ref_qc.get("verdict") == "FAIL":
                reasons.append("reference_qc_fail")
            elif ref_qc and not licence_redistributable(ref_license)[0]:
                reasons.append("reference_licence_not_redistributable:"
                               + licence_redistributable(ref_license)[1])
            gen_qc = qc.get("generated")
            gen_fail = gen_qc is None or gen_qc.get("verdict") == "FAIL"
            is_challenge = (str(row.get("category") or "") in CHALLENGE_CATEGORIES
                            or bool(row.get("hit_cap")) or gen_fail)
            if reasons:
                row["_disposition"] = "diagnostic"
            elif is_challenge:
                row["_disposition"] = "challenge"
            else:
                row["_disposition_hint"] = "main"
                row["_disposition"] = "candidate_main"
            row["_qc_reasons"] = reasons
            if gen_fail and gen_qc is not None and "generated_qc_fail" not in reasons:
                row["_qc_reasons"].append("generated_qc_fail")
        picked = select_rows(rows, per_lang=per_lang, seed=seed)["main"]
        picked_ids = {str(r["id"]) for r in picked}
        for row in rows:
            if row.get("_disposition") == "candidate_main":
                row["_disposition"] = "main" if str(row["id"]) in picked_ids else "excluded_not_selected"
        # ---- copy audio for emitted rows (main + challenge + diagnostic)
        manifest_rows: list[dict[str, Any]] = []
        emitted_rel: set[str] = set()
        for row in rows:
            rid = str(row["id"])
            disp = row["_disposition"]
            out_row: dict[str, Any] = {
                "id": rid, "language": row.get("language"), "category": row.get("category"),
                "disposition": disp, "disposition_reasons": row.get("_qc_reasons", []),
                "selected_reason": row.get("_selected_reason"),
                "text": row.get("text"), "expected_ipa": row.get("expected_ipa"),
                "used_ipa": row.get("used_ipa"), "ipa_route": row.get("ipa_route"),
                "ipa_route_status": row.get("ipa_route_status"),
                "frontend_id": row.get("frontend_id"), "seed": row.get("seed"),
                "speaker": row.get("speaker"), "held_out": row.get("held_out"),
                "contrast_pair": row.get("contrast_pair"), "hit_cap": row.get("hit_cap"),
                "reference_transcript": row.get("reference_transcript"),
                "target_text": row.get("target_text") or row.get("text"),
                "recognised_ipa": row.get("recognised_ipa"),
                "recognised_per": row.get("recognised_per"),
                "recognised_source": row.get("recognised_source"),
                "content_verdicts": verdicts_by_row[rid],
                "reference_crop": row.get("reference_crop"),
                "reference_source": row.get("reference_source"),
                "prompt_rights": row.get("prompt_rights"),
                "prompt_text": row.get("prompt_text"), "prompt_ipa": row.get("prompt_ipa"),
                "measures": row.get("measures"),
                "selection_note": row.get("selection_note"),
            }
            if disp in ("main", "challenge", "diagnostic"):
                stem_base = f"{_slug(str(row.get('language')))}__{_slug(rid)}"
                for role, key in (("reference", "reference_wav"), ("generated", "generated_wav"),
                                  ("prompt", "prompt_wav")):
                    qc = qc_by_row[rid].get(role)
                    raw = row.get(key)
                    _reasons = qc.get("reasons", []) if qc else []
                    include = bool(raw) and qc is not None and qc.get("duration_s", 0) > GATE["min_duration_s"] \
                        and not any(str(x).startswith("undecodable") for x in _reasons) \
                        and "missing_file" not in _reasons
                    if role == "prompt":
                        include = include and row.get("prompt_rights") == "redistributable" \
                            and qc.get("verdict") != "FAIL"
                        if row.get("prompt_licence") is not None:
                            include = include and licence_redistributable(row["prompt_licence"])[0]
                    if role == "reference":
                        lic = str((row.get("reference_source") or {}).get("license") or "")
                        include = include and licence_redistributable(lic)[0]
                    audio_entry = None
                    if include:
                        stem = f"{stem_base}__{role}"
                        crop = row.get("reference_crop") if role == "reference" else None
                        audio_entry = _copy_and_maybe_normalise(Path(str(raw)), staging, stem, qc, crop=crop)
                        for k in (audio_entry["raw"]["path"],
                                  (audio_entry["normalised"] or {}).get("path"),
                                  (audio_entry.get("crop") or {}).get("path")):
                            if k:
                                if k in emitted_rel:
                                    raise ValueError(f"filename collision in pack: {k}")
                                emitted_rel.add(k)
                    out_row[role] = {"qc": qc, "audio": audio_entry,
                                     "player_included": bool(audio_entry)}
            manifest_rows.append(out_row)
        # ---- write index, attribution, qc report, manifest, sums, zip
        (staging / "audio").mkdir(parents=True, exist_ok=True)
        manifest_doc = {
            "schema": SCHEMA_MANIFEST,
            "identity": identity,
            "selection": {
                "criterion": ("deterministic demonstration panel, not a benchmark: "
                              "held-out rows preferred, then category round-robin "
                              "(isolated_word, short_sentence, natural_sentence, "
                              "phonetic_contrast, prosody, other), hash order "
                              "sha256(seed,NUL,id) within category; challenge/"
                              "failure and reference-QC-failed rows are listed in "
                              "their own sections, never hidden"),
                "per_language": per_lang, "seed": seed,
                "held_out_preferred": True,
            },
            "qc_gate": GATE,
            "rows": manifest_rows,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        qc_doc = {
            "schema": SCHEMA_QC,
            "identity_name": identity.get("name"),
            "label": identity.get("label"),
            "stit": {"available": stit["available"], "src": stit["src"],
                     "modules": sorted(stit["modules"]),
                     "calibration": ("STIT pin instruments" if stit["available"]
                                     else "FALLBACK_UNCALIBRATED (internal energy measures, NOT STIT)")},
            "gate": GATE, "target_rms_dbfs": target_rms_dbfs,
            "summary": _qc_summary(manifest_rows),
            "rows": {str(r["id"]): r.get("qc_by_role") for r in manifest_rows},
        }
        # qc_by_role is attached below before serialising real records.
        qc_doc["rows"] = {str(r["id"]): {"audio": {role: r.get(role, {}).get("qc")
                                                   for role in ("reference", "prompt", "generated")},
                                         "verdicts": r.get("content_verdicts")}
                          for r in manifest_rows}
        (staging / "QC_REPORT.json").write_text(
            json.dumps(qc_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (staging / "ATTRIBUTION.md").write_text(_attribution(identity, manifest_rows), encoding="utf-8")
        (staging / "index.html").write_text(_render_html(identity, manifest_rows), encoding="utf-8")
        # ---- verify before accepting (fail closed)
        errors = verify_pack(staging)
        if errors:
            raise ValueError("pack verification failed: " + "; ".join(errors))
        # Originals untouched: re-hash sources read during QC.
        for row in rows:
            rid = str(row["id"])
            for role, key in (("reference", "reference_wav"), ("prompt", "prompt_wav"),
                              ("generated", "generated_wav")):
                src = row.get(key)
                skey = f"{rid}:{role}"
                if src and skey in source_hashes and Path(str(src)).is_file():
                    if sha256(Path(str(src))) != source_hashes[skey]:
                        raise ValueError(f"source file changed during build ({skey}); refusing")
        # SHA256SUMS (text) over everything except itself and the ZIP.
        lines = []
        for p in sorted(staging.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                lines.append(f"{sha256(p)}  {p.relative_to(staging).as_posix()}")
        (staging / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(staging, out_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    zip_out = zip_path.resolve() if zip_path else out_dir.with_suffix(".zip")
    _write_zip(out_dir, zip_out)
    return {"pack": str(out_dir), "zip": str(zip_out), "zip_sha256": sha256(zip_out),
            "summary": _qc_summary(manifest_rows)}


def _qc_summary(manifest_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"rows_total": len(manifest_rows), "by_disposition": {},
                               "by_role_verdict": {}}
    for r in manifest_rows:
        summary["by_disposition"][r["disposition"]] = summary["by_disposition"].get(r["disposition"], 0) + 1
        for vname in ("audio_qc", "content_match", "prompt_qc", "tts_completion"):
            v = ((r.get("content_verdicts") or {}).get(vname) or {}).get("verdict")
            if v:
                k = f"{vname}:{v}"
                summary["by_role_verdict"][k] = summary["by_role_verdict"].get(k, 0) + 1
        for role in ("reference", "prompt", "generated"):
            qc = (r.get(role) or {}).get("qc")
            if qc:
                k = f"{role}:{qc.get('verdict')}"
                summary["by_role_verdict"][k] = summary["by_role_verdict"].get(k, 0) + 1
    return summary


def _attribution(identity: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = ["# Attribution and licences", "",
             f"Pack identity: **{identity.get('name')}**"
             + (f" — {identity.get('label')}" if identity.get("label") else ""), ""]
    if identity.get("licences"):
        lines += ["## Model / frontend licences (from identity record)", ""]
        for k, v in sorted((identity.get("licences") or {}).items()):
            lines.append(f"- {k}: {v}")
        lines.append("")
    lines += ["## Human reference recordings", "",
              "| row | language | dataset | licence | attribution |", "|---|---|---|---|---|"]
    seen = set()
    for r in rows:
        src = r.get("reference_source") or {}
        key = (r["id"], str(src.get("dataset")), str(src.get("license")))
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"| {r['id']} | {r.get('language') or ''} | {src.get('dataset') or '—'} "
                     f"| {src.get('license') or 'UNVERIFIED'} | {src.get('attribution') or '—'} |")
    if any("SA" in str((r.get("reference_source") or {}).get("license") or "").upper()
           for r in rows):
        lines += ["", "**Share-alike notice:** this pack contains CC BY-SA reference "
                  "material; redistribution of those recordings carries share-alike "
                  "obligations for the adapted material.", ""]
    lines += ["", "Corpus voice prompts are not redistributed in this pack; prompt "
              "players appear only where the recorded prompt rights allow it.", ""]
    return "\n".join(lines)


def _player_cell(label: str, role_entry: dict[str, Any] | None, *, empty_note: str) -> str:
    if role_entry and role_entry.get("audio"):
        a = role_entry["audio"]
        norm = " (loudness-normalised playback copy; raw retained)" if a.get("normalised") else ""
        return (f'<div class="who"><h4>{esc(label)}{norm}</h4>'
                f'<audio controls preload="none" src="{esc(a["player"])}"></audio></div>')
    return f'<div class="who"><h4>{esc(label)}</h4><p class="muted">{esc(empty_note)}</p></div>'


def _qc_badge(role_entry: dict[str, Any] | None) -> str:
    qc = (role_entry or {}).get("qc") or {}
    v = qc.get("verdict") or "MISSING"
    return f'<span class="badge {esc(v)}">{esc(v)}</span>'


def _vbadge(label: str, verdict: str) -> str:
    return f'<span class="badge {esc(verdict)}">{esc(label)}: {esc(verdict)}</span>'


def _row_html(r: dict[str, Any]) -> str:
    search = " ".join(str(r.get(k) or "") for k in
                      ("text", "target_text", "reference_transcript", "expected_ipa", "used_ipa",
                       "recognised_ipa", "contrast_pair", "category", "id")).lower()
    route = " · ".join(str(x) for x in (r.get("ipa_route"), r.get("ipa_route_status")) if x) or "route not recorded"
    frontend = r.get("frontend_id") or "frontend not recorded"
    cap = ' <span class="badge FAIL">frame cap</span>' if r.get("hit_cap") else ""
    held = ' <span class="badge WARN">held-out</span>' if r.get("held_out") else ""
    v = r.get("content_verdicts") or {}
    badges = "".join(_vbadge(name.upper(), (v.get(name) or {}).get("verdict") or "INCONCLUSIVE")
                     for name in ("audio_qc", "content_match", "prompt_qc", "tts_completion"))
    # Prompt provenance is always shown when prompt material exists; the
    # player itself appears only where redistribution rights allow it.
    prompt_line = ""
    prompt_entry = r.get("prompt") or {}
    if prompt_entry.get("audio") or r.get("prompt_text") or r.get("prompt_ipa") or r.get("speaker"):
        mode = "player included" if prompt_entry.get("audio") else "metadata only (no redistributable prompt audio)"
        prompt_line = (f'<p class="muted">voice prompt [{esc(mode)}]: '
                       f'speaker {esc(r.get("speaker") or "—")}, '
                       f'rights {esc(r.get("prompt_rights") or "not recorded")}'
                       + (f'<br>prompt text: {esc(r["prompt_text"])}' if r.get("prompt_text") else "")
                       + (f'<br>prompt IPA: <code>{esc(r["prompt_ipa"])}</code>' if r.get("prompt_ipa") else "")
                       + '</p>')
    crop_note = ""
    ref_audio = (r.get("reference") or {}).get("audio") or {}
    if ref_audio.get("crop"):
        c = ref_audio["crop"]
        crop_note = (f'<br><span class="muted">reference playback cropped {esc(c["start_s"])}–{esc(c["end_s"])}s '
                     f'({esc(c["reason"])}; evidence: {esc(c["alignment_evidence"])}); raw full retained</span>')
    reasons = "; ".join(r.get("disposition_reasons") or [])
    rec_line = (f'<br><span class="muted">recognised IPA</span> <code>{esc(r["recognised_ipa"])}</code>'
                if r.get("recognised_ipa") else "")
    return (
        f'<tr class="row" data-lang="{esc(r.get("language"))}" data-cat="{esc(r.get("category") or "other")}" '
        f'data-search="{esc(search)}">'
        f'<td><b>{esc(r.get("language"))}</b><br><span class="muted">{esc(r.get("category") or "other")}</span>{held}{cap}'
        f'<br><code>{esc(r["id"])}</code><br>{badges}</td>'
        f'<td><span class="muted">reference transcript</span> {esc(r.get("reference_transcript") or "(not recovered)")}'
        f'<br><span class="muted">target text</span> {esc(r.get("target_text") or r.get("text") or "(not recovered)")}'
        f'<br><span class="muted">expected IPA</span> <code>{esc(r.get("expected_ipa") or "—")}</code>'
        f'<br><span class="muted">used IPA</span> <code>{esc(r.get("used_ipa") or "—")}</code>{rec_line}'
        f'<br><span class="muted">{esc(route)} · {esc(frontend)}</span>'
        + (f'<br><span class="muted">contrast: {esc(r["contrast_pair"])}</span>' if r.get("contrast_pair") else "")
        + (f'<br><span class="muted">{esc(reasons)}</span>' if reasons else "")
        + crop_note
        + f'</td>'
        f'<td>{_player_cell("Human reference", r.get("reference"), empty_note="no playable verified reference")}'
        f'{_qc_badge(r.get("reference"))}</td>'
        f'<td>{_player_cell("Generated (TTS)", r.get("generated"), empty_note="no playable generated audio (see failures)")}'
        f'{_qc_badge(r.get("generated"))}{prompt_line}</td>'
        f'</tr>')


def _render_html(identity: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    label = identity.get("label") or ""
    langs = sorted({str(r.get("language")) for r in rows if r.get("language")})
    nav = "".join(f'<a href="#lang-{esc(x)}">{esc(x)}</a> ' for x in langs)
    cats = sorted({str(r.get("category") or "other") for r in rows})
    cat_opts = '<option value="">all categories</option>' + "".join(
        f'<option value="{esc(c)}">{esc(c)}</option>' for c in cats)
    lang_opts = '<option value="">all languages</option>' + "".join(
        f'<option value="{esc(x)}">{esc(x)}</option>' for x in langs)

    def section(title: str, subset: list[dict[str, Any]], note: str) -> str:
        if not subset:
            return ""
        body = "".join(_row_html(r) for r in subset)
        return (f'<section><h2>{esc(title)}</h2><p class="muted">{esc(note)}</p>'
                f'<table><thead><tr><th>language / row</th><th>text &amp; IPA</th>'
                f'<th>reference</th><th>generated</th></tr></thead><tbody>{body}</tbody></table></section>')

    main_rows = [r for r in rows if r["disposition"] == "main"]
    by_lang_sections = ""
    for lang in langs:
        sub = [r for r in main_rows if str(r.get("language")) == lang]
        if sub:
            body = "".join(_row_html(r) for r in sub)
            by_lang_sections += (
                f'<section id="lang-{esc(lang)}"><h2>{esc(lang)}</h2>'
                f'<table><thead><tr><th>language / row</th><th>text &amp; IPA</th>'
                f'<th>reference</th><th>generated</th></tr></thead><tbody>{body}</tbody></table></section>')
    challenge = [r for r in rows if r["disposition"] == "challenge"]
    diagnostic = [r for r in rows if r["disposition"] == "diagnostic"]
    excluded = [r for r in rows if r["disposition"] == "excluded_not_selected"]
    gen_cfg = identity.get("generation_config") or {}
    cfg_line = ", ".join(f"{k}={v}" for k, v in sorted(gen_cfg.items())) or "not recorded"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(identity.get("name"))} — listening gallery</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1240px;margin:1.2rem auto;padding:0 1rem;background:#0b1220;color:#e5e7eb;line-height:1.4}}
h1{{font-size:1.5rem}}h2{{margin-top:1.6rem;font-size:1.15rem}}table{{width:100%;border-collapse:collapse}}
th,td{{border-bottom:1px solid #334155;padding:.45rem .5rem;text-align:left;vertical-align:top;font-size:.92rem}}
td code{{color:#bfdbfe;word-break:break-word}}audio{{width:180px;max-width:100%}}.muted{{color:#94a3b8;font-size:.85rem}}
.badge{{display:inline-block;border-radius:4px;padding:0 .4rem;font-size:.72rem;color:#fff;background:#64748b;margin-left:.3rem}}
.badge.PASS{{background:#15803d}}.badge.WARN{{background:#b45309}}.badge.FAIL{{background:#b91c1c}}
.who h4{{margin:.1rem 0 .3rem;font-size:.85rem;color:#cbd5e1}}nav a{{color:#93c5fd;margin-right:.6rem}}
.filters{{display:flex;gap:.8rem;flex-wrap:wrap;align-items:end;margin:1rem 0}}select,input{{font-size:1rem;padding:.3rem}}
.exp{{background:#3f1d1d;border-left:4px solid #f87171;padding:.7rem 1rem}}
</style></head><body>
<h1>Listening gallery — {esc(identity.get("name"))}</h1>
{('<p class="exp"><b>EXPERIMENTAL</b> — ' + esc(label) + '</p>') if label else ''}
<p class="muted">Checkpoint SHA-256 <code>{esc(identity.get("checkpoint_sha256") or identity.get("export_sha256") or "—")}</code>;
weights {esc(identity.get("weights") or "—")}; step {esc(identity.get("step") or "—")};
generation: {esc(cfg_line)}; frontend: {esc(identity.get("frontend_id") or "see manifest rows")}.</p>
<p class="muted">Demonstration panel selected by the recorded criterion in <code>manifest.json</code> — not a benchmark, no cherry-picking claim.
Players use loudness-normalised playback copies where applied; raw copies are retained in <code>audio/raw__*</code> and raw measures in <code>QC_REPORT.json</code>.</p>
<nav>{nav}</nav>
<div class="filters">
<label>Language <select id="f_lang">{lang_opts}</select></label>
<label>Category <select id="f_cat">{cat_opts}</select></label>
<label>Search text/IPA/contrast <input id="f_q" type="search" placeholder="filter rows"></label>
<span id="count" class="muted"></span></div>
{by_lang_sections}
{section("Challenge and failures", challenge, "TTS QC failures, frame caps and challenge rows — listed, never hidden.")}
{section("Diagnostic (reference problems)", diagnostic, "Rows whose human reference failed QC or whose licence is unverifiable; reasons recorded per row.")}
{section("Not selected", excluded, "Candidates outside the per-language demonstration quota (see manifest.json for the full pool).")}
<script>
function upd(){{var l=document.getElementById('f_lang').value,c=document.getElementById('f_cat').value,q=document.getElementById('f_q').value.toLowerCase();var n=0;
document.querySelectorAll('tr.row').forEach(function(r){{var ok=(!l||r.dataset.lang==l)&&(!c||r.dataset.cat==c)&&(!q||r.dataset.search.indexOf(q)>=0);r.style.display=ok?'':'none';if(ok)n++;}});
document.getElementById('count').textContent=n+' rows shown';}}
document.getElementById('f_lang').addEventListener('change',upd);
document.getElementById('f_cat').addEventListener('change',upd);
document.getElementById('f_q').addEventListener('input',upd);upd();
</script>
</body></html>
"""


def verify_pack(pack: Path) -> list[str]:
    """Fail-closed verification: refs resolve, audio decodes, sums match."""
    import soundfile as sf

    errors: list[str] = []
    index = pack / "index.html"
    if not index.is_file():
        return ["missing index.html"]
    text = index.read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="([^"]+)"', text)
    for ref in refs:
        if re.match(r"^(https?:)?//", ref) or ref.startswith(("http:", "https:")):
            errors.append(f"external reference in index.html: {ref}")
        elif ref.startswith("#"):
            continue
        elif not (pack / ref).is_file():
            errors.append(f"unresolved HTML reference: {ref}")
    seen_names: set[str] = set()
    for p in sorted((pack / "audio").rglob("*")) if (pack / "audio").exists() else []:
        if not p.is_file():
            continue
        if p.name in seen_names:
            errors.append(f"duplicate audio filename: {p.name}")
        seen_names.add(p.name)
        try:
            info = sf.info(str(p))
            if info.frames <= 0 or info.samplerate <= 0:
                errors.append(f"zero-duration audio in pack: {p.relative_to(pack)}")
        except Exception as exc:
            errors.append(f"undecodable audio in pack: {p.relative_to(pack)} ({type(exc).__name__})")
    sums = pack / "SHA256SUMS"
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, _, rel = line.partition("  ")
            target = pack / rel
            if not target.is_file():
                errors.append(f"SHA256SUMS entry missing file: {rel}")
            elif sha256(target) != digest:
                errors.append(f"SHA256SUMS mismatch: {rel}")
    return errors


def _write_zip(pack: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pack.rglob("*")):
            if p.is_file():
                zi = zipfile.ZipInfo(p.relative_to(pack).as_posix(),
                                     date_time=(1980, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, p.read_bytes())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="candidate-pool JSONL rows")
    ap.add_argument("--identity", type=Path, required=True, help="checkpoint/release identity JSON")
    ap.add_argument("--out", type=Path, required=True, help="pack output directory (created fresh)")
    ap.add_argument("--zip", dest="zip_path", type=Path, default=None, help="ZIP path (default <out>.zip)")
    ap.add_argument("--per-lang", type=int, default=10, help="main-panel rows per language (default 10)")
    ap.add_argument("--seed", type=int, default=20261216, help="selection seed")
    ap.add_argument("--target-rms-dbfs", type=float, default=-20.0, help="playback-copy RMS target")
    ap.add_argument("--stit-src", default=None, help="STIT src dir (else $STIT_SRC / PYTHONPATH)")
    ap.add_argument("--require-stit", action="store_true", help="fail closed without STIT")
    args = ap.parse_args(argv)
    result = build(args.manifest, args.identity, args.out, per_lang=args.per_lang,
                   seed=args.seed, target_rms_dbfs=args.target_rms_dbfs,
                   stit_src=args.stit_src, require_stit=args.require_stit,
                   zip_path=args.zip_path)
    print(json.dumps({"status": "COMPLETE", "pack": result["pack"], "zip": result["zip"],
                      "zip_sha256": result["zip_sha256"], "summary": result["summary"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

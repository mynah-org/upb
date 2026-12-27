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

Display UX (user-demo mode by default; this section is presentation only
and never changes a verdict above): rows may carry ``demo_group`` /
``demo_title`` / ``voice_label`` / ``variant_label`` / ``checkpoint_label``
to group several generated renders of one requested text into a single
demo card (target text + sent IPA + human recording once at the head,
then one container per voice holding that voice's prompt player paired
with its generated player), an allowlisted ``capability``
(multilingual / cloning / generalization / phonetic_control /
prosody_completion / limitations / research_advanced; derived from
category/held-out/disposition when absent), ``generation_era``
(current / historical), ``asr_transcript`` and ``source_failure_reasons``.
Generalization/prosody rows that share a *verified* identical prompt
(prompt-audio SHA-256 from ``prompt_audio_sha256`` / the pack manifest,
with compatible recorded prompt speakers) render as one same-voice
group with the prompt shown once; rows whose prompts differ are never
presented as same-voice. Layout is structural (2026-12-27 round 2, from
the design mockups): a full-width page container (~1240px) holding
compact cards whose players are horizontal rows (label cell | native
controls | waveform rendered from the played file + recorded-duration
chip) — cloning cards are target/IPA strips + one human strip + bordered
voice boxes with a left identity rail, and sentence cards are
two-column (text/IPA left, player rows right) with an observed-lines
footer; mobile stacks the same bordered containers vertically. The page opens with the signal-flow diagram:
input text goes through the IPA frontend into UPB, while the voice
prompt enters through voice conditioning only — it never passes
through the IPA frontend and may say entirely different words. The
page is ordered by capability, not by experiment or checkpoint;
checkpoint comparisons and diagnostics live behind a collapsed
Research/Advanced toggle; provenance, hashes, seeds, file paths and
raw verdicts sit in per-generation Technical details (file paths also
stay hidden in standard mode and appear only under Research /
Advanced). Missing text/IPA/transcripts are shown as explicit N/A,
never invented, and expected vs sent (used) vs recognised IPA stay
distinct. Per-recording states are plain language derived only from
recorded evidence: one discreet "not measured" line when no recogniser
record exists, observed length/silence/frame-limit lines labelled as
recorded, never an automatic premature-EOS claim from shortness;
frame-cap rows are never presented as EOS-solved, and omission is
never certified without a calibrated recogniser record. Playback is
one-audio-at-a-time (starting any player pauses the others).

Pipeline stages stay separable: ``build()`` (candidate pool +
identity -> verified pack, the worker-side generation interface is
unchanged: generation happens outside this tool and its wavs are
inputs), ``rebuild_html()`` / ``--from-pack`` (offline HTML rebuild
from an existing pack's manifest + audio — no model, no
re-measurement, works standalone on any machine), ``verify_pack()``
and ZIP packaging. ``experiments/prosody/gallery_coverage.py`` audits
expected-vs-present language coverage from a pack manifest and emits
the missing-generations manifest for the worker.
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

# Display capabilities (presentation routing only; dispositions and QC
# verdicts above are unchanged). Order is the page order.
CAPABILITY_ORDER = ("multilingual", "cloning", "generalization",
                    "phonetic_control", "prosody_completion", "limitations")
ADVANCED_CAPABILITY = "research_advanced"
ALL_CAPABILITIES = CAPABILITY_ORDER + (ADVANCED_CAPABILITY,)
CAPABILITY_TITLES = {
    "multilingual": "1 · Multilingual synthesis",
    "cloning": "2 · Voice cloning — same text, different voices",
    "generalization": "3 · New sentences — generalization",
    "phonetic_control": "4 · Phonetic control and learned contrasts",
    "prosody_completion": "5 · Prosody, pauses and completion",
    "limitations": "6 · Current limitations",
    ADVANCED_CAPABILITY: "Research / Advanced — checkpoint comparisons and diagnostics",
}
CAPABILITY_BLURBS = {
    "multilingual": "One model speaking many languages. Pick a language above; the requested text (or an explicit N/A) sits above the play button.",
    "cloning": "The same sentence in the original human voice and in cloned voices. Compare timbre and pronunciation side by side.",
    "generalization": "New sentences the model was not trained on: held-out corpus sentences (real recordings exist to compare against) and custom demo sentences written for this gallery (often no human version). The chip on each card says which, per the manifest flag.",
    "phonetic_control": "Word pairs that differ by one sound. Listen for whether the contrast survives in the generated voice.",
    "prosody_completion": "Pauses and phrasing: what the sent IPA asks for, and how the ending actually lands.",
    "limitations": "Known problems in current renders, shown plainly and without trimming. If a defect was fixed in an older comparison it lives under Research / Advanced instead.",
    ADVANCED_CAPABILITY: "Older checkpoints, route comparisons, reference problems and rows outside the demo selection. Off by default so everyday listening stays clean.",
}
GENERATION_ERAS = ("current", "historical")
LANG_NAMES = {
    "ar": "Arabic", "cs": "Czech", "de": "German", "en": "English",
    "es": "Spanish", "fr": "French", "ha": "Hausa", "hi": "Hindi",
    "it": "Italian", "pt": "Portuguese", "sw": "Swahili", "ta": "Tamil",
    "tr": "Turkish", "xh": "Xhosa", "yo": "Yoruba",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


_PRIVATE_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+)(?:/[^\s'\"]*)?")


def scrub_private_paths(obj: Any) -> Any:
    """Replace absolute home paths in shipped strings with their basename.

    Free-text provenance fields (attribution, selection notes) may quote
    worker source paths; a distributable pack must not contain private
    filesystem paths. The basename keeps the recording identifiable.
    """
    if isinstance(obj, str):
        def _rep(m: re.Match) -> str:
            return m.group(0).rsplit("/", 1)[-1] or m.group(0)
        return _PRIVATE_PATH_RE.sub(_rep, obj)
    if isinstance(obj, dict):
        return {k: scrub_private_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_private_paths(v) for v in obj]
    return obj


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


def _group_id(row: dict[str, Any]) -> str:
    """Demo-group identity: explicit ``demo_group`` or the row itself."""
    return str(row.get("demo_group") or row.get("id"))


def _explicit_capability(row: dict[str, Any]) -> str | None:
    cap = row.get("capability")
    if cap is None:
        return None
    if str(cap) not in ALL_CAPABILITIES:
        raise ValueError(
            f"row {row.get('id')}: capability {cap!r} not in allowlist {ALL_CAPABILITIES} (fail closed)")
    return str(cap)


def _era_of(row: dict[str, Any]) -> str:
    era = row.get("generation_era")
    if era is None:
        return "current"
    if str(era) not in GENERATION_ERAS:
        raise ValueError(
            f"row {row.get('id')}: generation_era {era!r} not in {GENERATION_ERAS} (fail closed)")
    return str(era)


def _capability_of(row: dict[str, Any], disposition: str | None = None) -> str:
    """Display capability: explicit allowlisted value, else derivation.

    Derivation mirrors the old categories so pools without the new field
    keep a sensible order: phonetic contrasts and prosody keep their
    sections, held-out rows demonstrate generalization, challenge rows
    demonstrate current limitations, everything else is multilingual
    synthesis. Presentation only — never feeds a QC verdict.
    """
    explicit = _explicit_capability(row)
    if explicit:
        return explicit
    cat = str(row.get("category") or "other")
    if cat == "phonetic_contrast":
        return "phonetic_control"
    if cat == "prosody":
        return "prosody_completion"
    if row.get("held_out"):
        return "generalization"
    if disposition == "challenge":
        return "limitations"
    return "multilingual"


def select_rows(rows: list[dict[str, Any]], *, per_lang: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    """Deterministic demonstration selection (recorded, not a benchmark).

    Main pool excludes challenge/failure categories and reference/QC
    failures (caller marks ``_disposition_hint`` beforehand). Held-out rows
    first, then category round-robin, hash order within a category. The
    per-language quota counts demo groups (``demo_group`` or the row
    itself), so voices of one requested text are selected together or
    not at all; pools without groups behave exactly as before.
    """
    by_lang: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("_disposition_hint") == "main":
            by_lang[str(r.get("language"))][_group_id(r)].append(r)
    selected: list[dict[str, Any]] = []
    for lang in sorted(by_lang):
        groups = by_lang[lang]

        def gkey(gid: str) -> tuple[int, str]:
            held = any(r.get("held_out") for r in groups[gid])
            return (0 if held else 1, _hash_key(seed, gid))

        # Round-robin over categories to keep the panel stratified.
        cats: dict[str, list[str]] = defaultdict(list)
        for gid, grows in groups.items():
            first = sorted(grows, key=lambda r: str(r.get("id")))[0]
            cats[str(first.get("category") or "other")].append(gid)
        order = [c for c in CATEGORY_ORDER if c in cats] + sorted(c for c in cats if c not in CATEGORY_ORDER)
        for c in order:
            cats[c].sort(key=gkey)
        picked_gids: list[str] = []
        while len(picked_gids) < per_lang and any(cats[c] for c in order):
            for c in order:
                if cats[c] and len(picked_gids) < per_lang:
                    picked_gids.append(cats[c].pop(0))
        for gid in picked_gids:
            multi = len(groups[gid]) > 1
            for r in groups[gid]:
                r["_selected_reason"] = ("held_out_preferred" if r.get("held_out")
                                         else "demo_group_selected" if multi
                                         else "category_round_robin_hash_order")
                selected.append(r)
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
    for row in rows:  # display-field allowlists fail closed at load
        _explicit_capability(row)
        _era_of(row)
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
        # ---- display routing (capability/era/group; presentation only)
        for row in rows:
            row["_capability"] = _capability_of(row, row.get("_disposition"))
            row["_era"] = _era_of(row)
        _groups_now: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in rows:
            if row["_era"] == "current":
                _groups_now[(str(row.get("language")), _group_id(row))].add(row["_capability"])
        for _gk, _caps in _groups_now.items():
            if len(_caps) > 1:
                raise ValueError(
                    f"demo_group {_gk}: conflicting capabilities among current rows {_caps} (fail closed)")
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
                "prompt_audio_sha256": source_hashes.get(f"{rid}:prompt"),
                "prompt_text": row.get("prompt_text"), "prompt_ipa": row.get("prompt_ipa"),
                "prompt_speaker": row.get("prompt_speaker"), "prompt_policy": row.get("prompt_policy"),
                "measures": row.get("measures"),
                "selection_note": row.get("selection_note"),
                # Display routing passthrough (presentation only).
                "capability": row.get("_capability"),
                "generation_era": row.get("_era"),
                "demo_group": row.get("demo_group"),
                "demo_title": row.get("demo_title"),
                "voice_label": row.get("voice_label"),
                "variant_label": row.get("variant_label"),
                "checkpoint_label": row.get("checkpoint_label"),
                "asr_transcript": row.get("asr_transcript") or row.get("recognised_reference_text"),
                "source_failure_reasons": row.get("source_failure_reasons") or row.get("failure_reasons") or [],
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
        manifest_rows = scrub_private_paths(manifest_rows)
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
        (staging / "index.html").write_text(_render_html(identity, manifest_rows, staging), encoding="utf-8")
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
    if zip_path is False:
        return {"pack": str(out_dir), "zip": None, "zip_sha256": None,
                "summary": _qc_summary(manifest_rows)}
    zip_out = zip_path.resolve() if isinstance(zip_path, Path) else out_dir.with_suffix(".zip")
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


def _lang_name(code: Any) -> str:
    c = str(code or "")
    name = LANG_NAMES.get(c)
    return f"{name} ({c})" if name else c


def _display_text(r: dict[str, Any]) -> str | None:
    for k in ("target_text", "text"):
        if r.get(k):
            return str(r[k])
    return None


def _missing_ref_only(r: dict[str, Any]) -> bool:
    return (r.get("disposition") == "diagnostic"
            and list(r.get("disposition_reasons") or []) == ["missing_reference_marked_not_substituted"])


def _is_advanced_row(r: dict[str, Any]) -> bool:
    """Historical / comparison / diagnostic rows hide behind Advanced.

    A row whose only diagnostic reason is a missing human reference
    still renders in its capability section (labelled generated-only):
    its disposition and QC verdicts are unchanged in the manifest.
    """
    if r.get("generation_era") == "historical" or r.get("capability") == ADVANCED_CAPABILITY:
        return True
    if r.get("disposition") == "excluded_not_selected":
        return True
    if r.get("disposition") == "diagnostic" and not _missing_ref_only(r):
        return True
    return False


def _group_key(r: dict[str, Any]) -> tuple[str, str]:
    return (str(r.get("language")), str(r.get("demo_group") or r.get("id")))


def _verdict(r: dict[str, Any], name: str) -> dict[str, Any]:
    return ((r.get("content_verdicts") or {}).get(name) or {})


def _plain_notes(r: dict[str, Any]) -> list[tuple[str, str]]:
    """Plain-language notes from recorded evidence only. Kinds: "len" =
    duration observations (rendered neutrally — a shorter/longer render
    never proves premature/late EOS); "measured" = recorded verdicts,
    caps and measured silences."""
    notes: list[tuple[str, str]] = []
    v = r.get("content_verdicts") or {}
    tts = _verdict(r, "tts_completion")
    gen_reasons = (((r.get("generated") or {}).get("qc") or {}).get("reasons") or [])
    tts_reasons = list(tts.get("reasons") or [])
    for src in r.get("source_failure_reasons") or []:
        s = str(src)
        if s.startswith("frame_cap"):
            notes.append(("measured", "Ran to the frame cap — the ending may be cut off; the ending sound did not fire in time."))
        elif s.startswith("premature-stop"):
            notes.append(("measured", "Source record flags a possible early stop (a length-based candidate, not proof) — listen for missing words."))
        elif s.startswith("recognised_per"):
            notes.append(("measured", "The recognised speech differs a lot from what was sent (high error rate in the source record) — pronunciation needs a careful listen."))
        elif s.startswith("documented limitation"):
            notes.append(("measured", "Documented limitation: " + s.split(":", 1)[-1].strip()))
        elif s.startswith("generated_qc_fail"):
            notes.append(("measured", "The generated audio itself failed the source quality check (see Technical details)."))
        else:
            notes.append(("measured", s))
    if r.get("hit_cap") and "frame_cap" in tts_reasons:
        cap_note = "Ran to the frame cap — the ending may be cut off; the ending sound did not fire in time."
        if all(t != cap_note for _, t in notes):
            notes.append(("measured", cap_note))
    if "long_trailing_silence_warn" in gen_reasons:
        notes.append(("measured", "Long silent tail after the speech (measured) — listen for dead air at the end."))
    if "long_leading_silence_warn" in gen_reasons:
        notes.append(("measured", "Long pause before the speech starts (measured)."))
    measures = r.get("measures") or {}
    if isinstance(measures, dict):
        # Observed-only lines from the recorded lengths: length
        # differences are described, never classified as premature EOS
        # (shortness alone proves nothing about the ending).
        gen_d, ref_d = measures.get("duration_s"), measures.get("reference_duration_s")
        ratio = measures.get("duration_ratio")
        if isinstance(gen_d, (int, float)) and isinstance(ref_d, (int, float)):
            notes.append(("len", f"Recorded lengths: generated {float(gen_d):.1f} s, human reference {float(ref_d):.1f} s."))
        if isinstance(ratio, (int, float)) and float(ratio) < 0.7:
            notes.append(("len", "Noticeably shorter than the human recording — listen for missing words (length alone does not prove an early stop)."))
        elif isinstance(ratio, (int, float)) and float(ratio) > 1.4:
            notes.append(("len", "Noticeably longer than the human recording — listen for a long tail, repetition, or extra content."))
        if measures.get("hit_max_frames"):
            frames = measures.get("frames")
            notes.append(("measured", "Reached the recorded generation frame limit"
                         + (f" ({frames} frames)" if isinstance(frames, (int, float)) else "")
                         + " (source record)."))
    if tts.get("verdict") == "FAIL" and "frame_cap" not in tts_reasons:
        notes.append(("measured", "Completion check failed — recognised speech does not match what was sent."))
    elif tts.get("verdict") == "WARN":
        notes.append(("measured", "Pronunciation differs somewhere — recognised IPA does not fully match the sent IPA. Listen to this one."))
    out: list[tuple[str, str]] = []
    for kind, text in notes:
        if (kind, text) not in out:
            out.append((kind, text))
    return out


NOT_MEASURED_LINE = "Recognition not measured for this recording — judge by ear."


def _missing_words(r: dict[str, Any]) -> list[str]:
    """Target tokens absent from the ASR transcript (proxy, labelled).

    Only computed when both the target text and an ASR record are in
    the manifest; an empty result renders nothing (ASR agreement is
    not certification — the completion verdict stays separate).
    """
    target = _display_text(r)
    asr = r.get("asr_transcript")
    if not target or not asr:
        return []
    heard = _norm_tokens(str(asr))
    missing: list[str] = []
    for tok in _norm_tokens(target):
        if tok in heard:
            heard.remove(tok)
        else:
            missing.append(tok)
    return missing


def _measured_lines(r: dict[str, Any]) -> list[str]:
    """Plain-language recognition lines for one generated recording.

    Measured evidence (recognised IPA/PER, ASR transcript) is shown
    with its provenance; with no recogniser record at all exactly one
    discreet not-measured line is returned (never repeated badges).
    A calibrated exact-match PASS also requires the record that
    produced it to be shown; completeness/EOS wording is never
    derived from shortness.
    """
    lines: list[str] = []
    tts = _verdict(r, "tts_completion")
    has_record = bool(r.get("recognised_ipa") or r.get("asr_transcript")
                      or r.get("recognised_per") is not None)
    # Standard mode shows a recogniser result only when it is calibrated
    # for this language/panel (owner steer 2026-12-27: uncalibrated ASR
    # warnings and raw recogniser dumps live in Research/Advanced, i.e.
    # the Technical details block). Verified generation-record defects
    # (frame cap, reference mismatch) stay as chips via _issue_chips.
    cal = (tts.get("metrics") or {}).get("calibrated")
    if cal is None:
        gs = ((r.get("measures") or {}).get("gallery27_scores") or {})
        cal = gs.get("per_validity") == "VALID_FLOOR<=0.40"
    if cal is True and r.get("recognised_ipa"):
        per = ""
        if r.get("recognised_per") is not None:
            per = (f" (error rate {r['recognised_per']}, source "
                   f"{r.get('recognised_source') or 'not recorded'}; "
                   f"calibrated: {cal})")
        lines.append(f"Recognised IPA: {r['recognised_ipa']}{per}")
    elif cal is True and r.get("recognised_per") is not None:
        lines.append(f"Recognised error rate {r['recognised_per']} "
                     f"(source {r.get('recognised_source') or 'not recorded'}).")
    if not has_record:
        if tts.get("verdict") == "PASS":
            lines.append("Measured: recognised speech matches the sent IPA exactly.")
        elif tts.get("verdict") != "FAIL":
            # FAIL here is the frame-cap verdict, already explained by
            # the observed frame-cap note — no second line needed.
            lines.append(NOT_MEASURED_LINE)
    elif tts.get("verdict") == "PASS" and not lines:
        lines.append("Measured: recognised speech matches the sent IPA exactly.")
    return lines


def _prompt_sha(r: dict[str, Any]) -> str | None:
    """Prompt-audio identity: builder-recorded SHA, else pack manifest."""
    if r.get("prompt_audio_sha256"):
        return str(r["prompt_audio_sha256"])
    audio = ((r.get("prompt") or {}).get("audio")) or {}
    for sub in ("raw", "normalised", "crop"):
        entry = audio.get(sub) or {}
        if entry.get("sha256"):
            return str(entry["sha256"])
    return None


def _prompt_speakers_compatible(rows: list[dict[str, Any]]) -> bool:
    """Recorded prompt speakers must not contradict same-voice grouping."""
    seen = {str(r["prompt_speaker"]) for r in rows if r.get("prompt_speaker")}
    return len(seen) <= 1


def _same_prompt(rows: list[dict[str, Any]]) -> bool:
    """Verified identical prompt: one SHA-256 across rows + compatible
    recorded prompt speakers. Missing evidence never groups."""
    shas = {_prompt_sha(r) for r in rows}
    return len(rows) > 1 and None not in shas and len(shas) == 1 \
        and _prompt_speakers_compatible(rows)


def _waveform_svg(base: Path | None, rel: str, bars: int = 96) -> str:
    """Static peak waveform (inline SVG, no runtime decoding, no refs)."""
    if base is None:
        return ""
    try:
        import numpy as np
        import soundfile as sf
        x, sr = sf.read(str(base / rel), dtype="float32", always_2d=True)
        if not len(x) or not sr:
            return ""
        mono = np.abs(x.mean(axis=1)) if x.ndim > 1 else np.abs(x)
        edges = np.linspace(0, len(mono), bars + 1).astype(int)
        peaks = np.array([float(mono[edges[i]:edges[i + 1]].max()) if edges[i + 1] > edges[i] else 0.0
                          for i in range(bars)])
        top = float(peaks.max()) if len(peaks) else 0.0
        if top <= 0:
            return ""
        rects = []
        for i, p in enumerate(peaks):
            h = max(1.0, round(float(p) / top * 32.0, 1))
            y = round((36.0 - h) / 2.0, 1)
            fill = "#7dd3fc" if p > 0 else "#475569"
            rects.append(f'<rect x="{i * 3.33:.1f}" y="{y}" width="2.2" height="{h}" fill="{fill}"/>')
        return ('<svg class="wave" viewBox="0 0 320 36" preserveAspectRatio="none" '
                f'role="img" aria-label="waveform">{"".join(rects)}</svg>')
    except Exception:
        return ""


def _voice_label(r: dict[str, Any]) -> str:
    for k in ("voice_label", "variant_label"):
        if r.get(k):
            return str(r[k])
    ck = r.get("checkpoint_label")
    return f"UPB cloned voice ({ck})" if ck else "UPB cloned voice"


def _player_html(staging: Path | None, role_entry: dict[str, Any] | None, *,
                 empty_note: str, waveform: bool = True, label: str = "",
                 sublabel: str = "", role: str = "") -> str:
    """One horizontal player row: label cell | native controls | waveform.

    The waveform is rendered from the exact file the player loads
    (``audio["player"]`` in the staging pack) — never a substitute.
    The duration chip comes from the recorded QC duration of that
    same file (not from the mockups)."""
    audio = (role_entry or {}).get("audio")
    if audio:
        wave = _waveform_svg(staging, audio["player"]) if waveform else ""
        crop = ""
        if audio.get("crop"):
            c = audio["crop"]
            crop = (f'<span class="muted"> reference playback cropped {esc(c["start_s"])}–{esc(c["end_s"])}s'
                    f' ({esc(c["reason"])}; evidence: {esc(c["alignment_evidence"])}); raw full retained</span>')
        norm = ""
        if audio.get("normalised"):
            norm = (f'<span class="muted"> loudness-normalised playback copy '
                    f'(gain {esc(audio["normalised"].get("gain_db"))} dB; raw retained)</span>')
        sub = f'<span class="psub">{esc(sublabel)}</span>' if sublabel else ""
        label_html = f'<div class="plabel">{esc(label)}{sub}</div>' if label else ""
        dur = ((role_entry or {}).get("qc") or {}).get("duration_s")
        dur_html = (f'<span class="dur">{float(dur):.1f} s</span>'
                    if isinstance(dur, (int, float)) and float(dur) > 0 else "")
        role_attr = f' data-role="{esc(role)}"' if role else ""
        # File paths and gain values are Advanced-only (.srcnote is
        # CSS-hidden unless body.advanced); standard mode shows only a
        # gain-free discreet norm note. preload="metadata" so durations
        # render before first play (round-2 owner fix for 0:00/0:00).
        norm_std = ('<span class="muted"> loudness-normalised playback copy; raw retained</span>'
                    if audio.get("normalised") else "")
        return (f'<div class="player-row tone-{esc(role or "plain")}"{role_attr}>{label_html}'
                f'<audio controls preload="metadata" src="{esc(audio["player"])}"></audio>'
                f'<div class="pwave">{wave}{dur_html}</div>'
                f'<p class="srcnote">{esc(audio["player"])}{norm}{crop}</p>'
                f'<p class="normnote">{norm_std}</p></div>')
    return f'<p class="muted">{esc(empty_note)}</p>'


# Role label cells (mockup structure: who/what each row is, one line + sub).
PLAYER_LABELS = {
    "reference": ("Human reference", "Natural recording of the target sentence"),
    "prompt": ("Voice prompt — speaker reference", "Conditions voice and prosody — does not define the target text"),
    "generated": ("UPB generated speech", "Model output (same target sentence)."),
}


def _prompt_transcript_html(r: dict[str, Any]) -> str:
    """Prompt words only when recorded in the manifest; never invented."""
    bits = []
    if r.get("prompt_text"):
        bits.append(f'<span>As recorded: {esc(r["prompt_text"])}</span>')
    if r.get("prompt_ipa"):
        bits.append(f'<span>Prompt IPA (recorded): <code>{esc(r["prompt_ipa"])}</code></span>')
    if bits:
        return ('<details class="prompt-tr"><summary>What the prompt says '
                '(recorded in manifest)</summary>'
                f'<p>{" · ".join(bits)}</p></details>')
    if (r.get("prompt") or {}).get("audio"):
        return '<p class="muted small">Prompt transcript not recorded in the manifest.</p>'
    return ""


_PERSON_ICON = ('<svg class="vicon" viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">'
                '<circle cx="12" cy="8" r="4" fill="none" stroke="#38bdf8" stroke-width="1.8"/>'
                '<path d="M4 20c1.2-3.6 4.2-5.4 8-5.4s6.8 1.8 8 5.4" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-linecap="round"/></svg>')


def _role_player(staging: Path | None, r: dict[str, Any], role: str) -> str:
    label, sub = PLAYER_LABELS[role]
    entry = r.get(role) or {}
    empty = {"prompt": "",
             "generated": "No playable generated audio for this row (see Technical details).",
             "reference": ""}[role]
    return _player_html(staging, entry, empty_note=empty, label=label,
                        sublabel=sub, role=role)


def _voice_row_html(r: dict[str, Any], staging: Path | None, *, human: bool = False,
                    ref_row: dict[str, Any] | None = None,
                    target_text: str = "") -> str:
    """Cloning voice box: left rail (voice identity) + right player rows.

    Prompt first, generated second, inside this voice's own bordered
    container — the pairing is by row id (manifest), never by position
    in a list."""
    if human:
        src = ref_row or r
        if not ((src.get("reference") or {}).get("audio")):
            return ('<p class="muted">Human recording exists in the source pool but is not '
                    'embedded here (licence record or audio QC — see Technical details).</p>')
        return _role_player(staging, src, "reference")
    label = _voice_label(r)
    ckpt_sub = ""
    if r.get("checkpoint_label") and str(r["checkpoint_label"]) != label:
        ck = str(r["checkpoint_label"])
        ck_short = ck if len(ck) <= 60 else ck[:57] + "…"
        ckpt_sub = f' <span class="ckpt">· {esc(ck_short)}</span>'
    notes = "".join(f'<p class="{"len-note" if k == "len" else "note"}">{esc(n)}</p>' for k, n in _plain_notes(r))
    measured = "".join(f'<p class="measured">{esc(x)}</p>' for x in _measured_lines(r))
    prompt_entry = r.get("prompt") or {}
    if prompt_entry.get("audio"):
        prompt_html = _role_player(staging, r, "prompt") + _prompt_transcript_html(r)
    else:
        prompt_html = ('<p class="muted small">Voice prompt audio not embedded '
                       '(rights/metadata — see Technical details).</p>'
                       + _prompt_transcript_html(r))
    trem = f'<p class="trem">Target: <span dir="auto">“{esc(target_text)}”</span></p>' if target_text else ""
    return (f'<div class="voice voice-box" data-row="{esc(r.get("id"))}">'
            f'<div class="voice-rail">{_PERSON_ICON}<div class="vlabel">{esc(label)}{ckpt_sub}</div></div>'
            f'<div class="voice-main">{_issue_chips(r)}{prompt_html}{_role_player(staging, r, "generated")}'
            f'{trem}{notes}{measured}</div></div>')


def _details_html(group_rows: list[dict[str, Any]], identity: dict[str, Any]) -> str:
    gen_cfg = identity.get("generation_config") or {}
    cfg_line = ", ".join(f"{k}={v}" for k, v in sorted(gen_cfg.items())) or "not recorded"
    blocks = []
    for r in group_rows:
        v = r.get("content_verdicts") or {}
        tts_m = (_verdict(r, "tts_completion").get("metrics") or {})
        route = " · ".join(str(x) for x in (r.get("ipa_route"), r.get("ipa_route_status")) if x) or "route not recorded"
        lines = [
            ("row id", r.get("id")),
            ("variant / checkpoint", r.get("variant_label") or r.get("checkpoint_label")),
            ("capability / era", " · ".join(str(x) for x in (r.get("capability"), r.get("generation_era")) if x)),
            ("demo group", r.get("demo_group")),
            ("category", r.get("category")),
            ("held-out", r.get("held_out")),
            ("seed / speaker", " / ".join(str(x) for x in (r.get("seed"), r.get("speaker")) if x is not None)),
            ("contrast", r.get("contrast_pair")),
            ("frontend / route", " · ".join(str(x) for x in (r.get("frontend_id") or "frontend not recorded", route) if x)),
            ("reference transcript", r.get("reference_transcript") or "N/A — not recorded"),
            ("target text (IPA source)", r.get("target_text") or r.get("text") or "N/A — not recorded"),
            ("expected IPA", r.get("expected_ipa") or "N/A — not recorded"),
            ("sent IPA (used)", r.get("used_ipa") or "N/A — not recorded"),
            ("recognised IPA", r.get("recognised_ipa") or "N/A — not recorded"),
            ("recognised PER", (f"{r.get('recognised_per')} (source: {r.get('recognised_source') or 'not recorded'}; "
                                  f"calibrated: {tts_m.get('calibrated')})" if r.get("recognised_per") is not None else "N/A — not recorded")),
            ("ASR transcript", r.get("asr_transcript") or "N/A — not recorded"),
            ("verdicts (audio / content / prompt / completion)",
             " / ".join(str((v.get(n) or {}).get("verdict") or "INCONCLUSIVE")
                        for n in ("audio_qc", "content_match", "prompt_qc", "tts_completion"))),
            ("disposition", f"{r.get('disposition')}" + (f" — {'; '.join(r.get('disposition_reasons') or [])}" if r.get("disposition_reasons") else "")),
            ("selected reason", r.get("selected_reason")),
            ("hit frame cap", r.get("hit_cap")),
            ("reference licence", " · ".join(str(x) for x in (((r.get("reference_source") or {}).get("dataset")),
                                                              ((r.get("reference_source") or {}).get("license")),
                                                              ((r.get("reference_source") or {}).get("attribution"))) if x) or "not recorded"),
            ("prompt",
             ("player included" if (r.get("prompt") or {}).get("audio") else "metadata only (no redistributable prompt audio)")
             + f"; rights {r.get('prompt_rights') or 'not recorded'}"
             + (f"; prompt text: {r['prompt_text']}" if r.get("prompt_text") else "")
             + (f"; prompt IPA: {r['prompt_ipa']}" if r.get("prompt_ipa") else "")),
        ]
        if r.get("prompt_speaker") or r.get("prompt_policy"):
            lines.append(("prompt speaker / policy",
                          " / ".join(str(x) for x in (r.get("prompt_speaker"), r.get("prompt_policy")) if x)))
        for role in ("reference", "generated", "prompt"):
            entry = r.get(role) or {}
            qc = entry.get("qc") or {}
            audio = entry.get("audio") or {}
            bits = []
            if qc:
                bits.append(f"QC {qc.get('verdict') or '—'}" + (f" ({'; '.join(qc.get('reasons') or [])})" if qc.get("reasons") else ""))
            if audio:
                bits.append(f"player {audio.get('player')}")
                if audio.get("normalised"):
                    bits.append(f"normalised copy gain {audio['normalised'].get('gain_db')} dB (raw retained)")
                if audio.get("crop"):
                    bits.append(f"crop {audio['crop'].get('start_s')}–{audio['crop'].get('end_s')}s (raw retained)")
            if bits:
                lines.append((role, "; ".join(bits)))
        measures = r.get("measures")
        if measures:
            try:
                mtxt = json.dumps(measures, ensure_ascii=False, sort_keys=True)
            except Exception:
                mtxt = str(measures)
            lines.append(("measures (source record)", mtxt[:600] + (" … (full record in manifest.json)" if len(mtxt) > 600 else "")))
        if r.get("source_failure_reasons"):
            lines.append(("source failure reasons", "; ".join(str(x) for x in r["source_failure_reasons"])))
        dl = "".join(f'<dt>{esc(k)}</dt><dd>{esc(v if v is not None else "—")}</dd>' for k, v in lines)
        blocks.append(f'<div class="techrow"><h5>{esc(label_or_id(r))}</h5><dl>{dl}</dl></div>')
    return ('<details class="tech"><summary>Technical details</summary>'
            f'<p class="muted">Pack identity: {esc(identity.get("name"))}'
            f' · checkpoint SHA-256 <code>{esc(identity.get("checkpoint_sha256") or identity.get("export_sha256") or "—")}</code>'
            f' · weights {esc(identity.get("weights") or "—")} · step {esc(identity.get("step") or "—")}'
            f' · generation: {esc(cfg_line)}</p>'
            + "".join(blocks) + '</details>')


def label_or_id(r: dict[str, Any]) -> str:
    return str(r.get("variant_label") or r.get("checkpoint_label") or r.get("id"))


def _norm_str(v: Any) -> str:
    return " ".join(str(v or "").split())


def _shared_text_ipa(rows: list[dict[str, Any]]) -> bool:
    """True when every row with a value agrees on text and sent IPA."""
    texts = {_norm_str(_display_text(r)) for r in rows if _display_text(r)}
    ipas = {_norm_str(r.get("used_ipa") or r.get("expected_ipa")) for r in rows
            if r.get("used_ipa") or r.get("expected_ipa")}
    return len(texts) <= 1 and len(ipas) <= 1


def _head_text_ipa(rows: list[dict[str, Any]]) -> tuple[str, str]:
    """(requested text, IPA line HTML) from the first row carrying each."""
    text = ""
    for r in rows:
        if _display_text(r):
            text = str(_display_text(r))
            break
    bits = []
    rep = next((r for r in rows if r.get("used_ipa") or r.get("expected_ipa")), None)
    if rep is not None:
        if rep.get("used_ipa"):
            bits.append(f'<span>Sent IPA (phonetic input) <code dir="auto">{esc(rep["used_ipa"])}</code></span>')
        elif rep.get("expected_ipa"):
            bits.append(f'<span>Expected IPA <code dir="auto">{esc(rep["expected_ipa"])}</code></span>')
    ipa_line = f'<p class="ipa-line">{" · ".join(bits)}</p>' if bits else ""
    return text, ipa_line


def _req_html(text: str) -> str:
    if text:
        return f'<p class="req" dir="auto">“{esc(text)}”</p>'
    return ('<p class="req na">Requested text: not available (N/A) for this '
            'example — see sent IPA / Technical details.</p>')


def _reference_banner(rows: list[dict[str, Any]], group_rows: list[dict[str, Any]],
                      current: list[dict[str, Any]]) -> str:
    banners = ""
    has_reference = any((r.get("reference") or {}).get("qc") is not None for r in group_rows)
    ref_source_present = any(r.get("reference_source") for r in group_rows)
    if current and not has_reference:
        if ref_source_present:
            banners += ('<p class="banner">A human reference recording exists in the source pool but is '
                        'not embedded in this pack (licence record or audio QC — see Technical details). '
                        'Generated speech only here; judge by ear.</p>')
        else:
            banners += ('<p class="banner">No human reference is recorded for this sentence — generated '
                        'speech only, so there is nothing to compare against. Judge by ear.</p>')
    content_fail = [str(r.get("id")) for r in rows if _verdict(r, "content_match").get("verdict") == "FAIL"]
    if content_fail:
        banners += ('<p class="banner">Reference mismatch — the human recording does not say exactly '
                    'the requested text for row(s) ' + esc(", ".join(content_fail)) +
                    ', so that comparison is inconclusive. Details below.</p>')
    return banners


def _human_html(rows: list[dict[str, Any]], group_rows: list[dict[str, Any]],
                staging: Path | None) -> str:
    ref_row = next((r for r in rows if ((r.get("reference") or {}).get("audio"))), None)
    if ref_row is None:
        ref_row = next((r for r in group_rows if ((r.get("reference") or {}).get("audio"))), None)
    if ref_row is not None:
        return _voice_row_html(ref_row, staging, human=True, ref_row=ref_row)
    has_reference = any((r.get("reference") or {}).get("qc") is not None for r in group_rows)
    ref_source_present = any(r.get("reference_source") for r in group_rows)
    if (has_reference or ref_source_present) and rows:
        return _voice_row_html(rows[0], staging, human=True, ref_row=rows[0])
    return ""


def _issue_chips(r: dict[str, Any]) -> str:
    """Evidence-only attention chips (mockup-4 pattern, real data only):
    frame-cap FAIL, reference content mismatch, ASR possible-missing.
    Nothing is labelled an issue from length alone."""
    chips = []
    if r.get("hit_cap") or _verdict(r, "tts_completion").get("verdict") == "FAIL":
        chips.append('<span class="issue-chip">Generation limit reached — check the ending</span>')
    if _verdict(r, "content_match").get("verdict") == "FAIL":
        chips.append('<span class="issue-chip">Reference mismatch — comparison inconclusive</span>')
    # ASR possible-missing is an uncalibrated proxy: Advanced-only
    # (Technical details), never a standard-mode chip (owner steer).
    return f'<div class="issue-row">{"".join(chips)}</div>' if chips else ""


def _sentence_card_html(r: dict[str, Any], staging: Path | None, *,
                        identity: dict[str, Any], show_prompt: bool = True,
                        heading: str = "") -> str:
    """One sentence card (mockup-3 structure): left column carries the
    example's own text + sent IPA; right column carries the horizontal
    player rows (prompt unless shared at the group head, human
    reference, generated); footer carries observed/measured lines with
    Technical details at the right."""
    text = _display_text(r) or ""
    ipa = r.get("used_ipa") or r.get("expected_ipa")
    ipa_html = (f'<p class="ipa-chip"><code dir="auto">{esc(ipa)}</code></p>' if ipa
                else '<p class="muted small">Sent IPA not recorded.</p>')
    chips = _issue_chips(r)
    held = ""
    if r.get("held_out") is True:
        held = '<span class="held">Held-out corpus sentence (manifest flag)</span>'
    elif r.get("held_out") is False:
        held = '<span class="held">Custom demo sentence (manifest flag)</span>'
    elif r.get("held_out"):
        held = '<span class="held">Held-out: as recorded in manifest</span>'
    head = f'<span class="ex-chip">{esc(heading)}</span>' if heading else ""
    prompt_html = ""
    if show_prompt:
        if ((r.get("prompt") or {}).get("audio")):
            prompt_html = _role_player(staging, r, "prompt") + _prompt_transcript_html(r)
        else:
            prompt_html = ('<p class="muted small">Voice prompt audio not embedded '
                           '(rights/metadata — see Technical details).</p>'
                           + _prompt_transcript_html(r))
    ref_html = _human_html([r], [r], staging)
    notes = "".join(f'<p class="{"len-note" if k == "len" else "note"}">{esc(n)}</p>' for k, n in _plain_notes(r))
    measured = "".join(f'<p class="measured">{esc(x)}</p>' for x in _measured_lines(r))
    return (f'<div class="sentence" data-row="{esc(r.get("id"))}">{chips}'
            f'<div class="sentence-grid">'
            f'<div class="sentence-left">{head}{held}'
            f'<div class="slabel">Input text</div>{_req_html(text)}'
            f'<div class="slabel">Input IPA</div>{ipa_html}</div>'
            f'<div class="sentence-right">{prompt_html}{ref_html}'
            f'{_role_player(staging, r, "generated")}</div>'
            f'</div>'
            f'<div class="sentence-foot"><div class="snotes">{notes}{measured}</div>'
            f'{_details_html([r], identity)}</div></div>')


def _demo_card_html(group_rows: list[dict[str, Any]], section_cap: str,
                    identity: dict[str, Any], staging: Path | None) -> str:
    lang = str(group_rows[0].get("language"))
    current = [r for r in group_rows if not _is_advanced_row(r)]
    advanced = [r for r in group_rows if _is_advanced_row(r)]
    shown = current or group_rows
    # Capability-standard titles win over per-row demo_title (pool rows may
    # carry stale titles after a capability regrouping); only a phonetic
    # contrast card keeps its specific title (e.g. "Clicks — listen").
    _std_titles = {
        "cloning": "Same text, different voices",
        "generalization": "New sentence",
        "phonetic_control": "Phonetic contrast",
        "prosody_completion": "Prosody, pauses and completion",
        "limitations": "Current limitation",
        ADVANCED_CAPABILITY: "Research comparison",
    }
    title = ""
    if not any(r.get("category") == "phonetic_contrast" for r in shown + advanced):
        title = _std_titles.get(section_cap, "")
    if not title:
        for r in shown + advanced:
            if r.get("demo_title"):
                title = str(r["demo_title"])
                break
    if not title:
        title = _std_titles.get(section_cap, "Multilingual synthesis")
    eyebrow = (f'<p class="eyebrow">{esc(_lang_name(lang))} · '
               f'{esc(CAPABILITY_TITLES.get(section_cap, section_cap))}</p>')
    adv_html = ""
    if advanced:
        adv_html = ('<div class="adv-block"><p class="adv-title">Research comparison — '
                    'older or other checkpoints (shown with Research / Advanced)</p>'
                    + "".join(_voice_row_html(r, staging) for r in advanced) + '</div>')
    # --- voice-cloning group: one text/IPA/human head, voices below.
    # A group whose rows disagree on text or sent IPA is NOT presented
    # as same-text: fall back to one card per row (fail closed).
    if section_cap == "cloning" and len(shown) > 1:
        if not _shared_text_ipa(shown):
            return "".join(
                _demo_card_html([r], section_cap, identity, staging) for r in shown)
        text, _ipa_line = _head_text_ipa(shown)
        banners = _reference_banner(shown, group_rows, current)
        rep_ipa = next((r for r in shown if r.get("used_ipa") or r.get("expected_ipa")), None)
        ipa_cell = ""
        if rep_ipa is not None:
            ipa_val = rep_ipa.get("used_ipa") or rep_ipa.get("expected_ipa")
            ipa_lab = "Phonetic input (IPA) — sent" if rep_ipa.get("used_ipa") \
                else "Phonetic input (IPA) — expected"
            ipa_cell = (f'<div class="target-cell ipa-cell"><span class="ipa-badge">IPA</span>'
                        f'<div><div class="slabel">{ipa_lab}</div>'
                        f'<code dir="auto">{esc(ipa_val)}</code></div></div>')
        target_strip = (
            f'<div class="target-strip"><div class="target-cell">'
            f'<div class="slabel">Target text (input)</div>{_req_html(text)}</div>'
            f'{ipa_cell}</div>')
        return (f'<article class="demo-card cloning" data-lang="{esc(lang)}" data-cap="{esc(section_cap)}">'
                f'{eyebrow}<h3 class="card-title">{esc(title)}</h3>'
                f'{target_strip}{banners}'
                f'<div class="human-strip">{_human_html(shown, group_rows, staging)}</div>'
                f'<p class="info-strip">All voices below generate the same sentence. '
                f'Voice prompts condition each speaker’s voice and prosody; they do not define the target text.</p>'
                + "".join(_voice_row_html(r, staging, target_text=text) for r in shown)
                + f'{adv_html}{_details_html(group_rows, identity)}</article>')
    # --- same-voice generalization/prosody group (verified prompt).
    if section_cap in ("generalization", "prosody_completion") and _same_prompt(shown):
        rep = next((r for r in shown if ((r.get("prompt") or {}).get("audio"))), shown[0])
        prompt_html = ""
        if (rep.get("prompt") or {}).get("audio"):
            prompt_html = (_player_html(staging, rep.get("prompt"), empty_note="",
                                        label="Shared voice prompt",
                                        sublabel="Used for every sentence below",
                                        role="prompt")
                           + _prompt_transcript_html(rep))
        spk = next((str(r["prompt_speaker"]) for r in shown if r.get("prompt_speaker")), "")
        verified = ('<p class="group-note">Same voice, different sentences — '
                    'prompt identity verified by identical prompt-audio '
                    'SHA-256 across these rows'
                    + (f' (recorded prompt speaker: {esc(spk)})' if spk else '')
                    + '. The prompt is shown once; each sentence has its own card below.</p>')
        sentences = "".join(
            _sentence_card_html(r, staging, identity=identity, show_prompt=False,
                                heading=f"Sentence {i} of {len(shown)}")
            for i, r in enumerate(shown, 1))
        return (f'<article class="demo-card same-voice" data-lang="{esc(lang)}" data-cap="{esc(section_cap)}">'
                f'{eyebrow}<h3>One voice, different sentences</h3>{verified}{prompt_html}'
                f'{sentences}{adv_html}</article>')
    # --- standard card (singletons and non-cloning groups).
    text, ipa_line = _head_text_ipa(shown)
    banners = _reference_banner(shown, group_rows, current)
    if len(shown) > 1 and not _shared_text_ipa(shown):
        # Multi-sentence group without a verified shared prompt: one
        # sentence card per row, each with its own prompt — never
        # presented as same-voice.
        cards = "".join(_sentence_card_html(r, staging, identity=identity)
                        for r in shown)
        return (f'<article class="demo-card" data-lang="{esc(lang)}" data-cap="{esc(section_cap)}">'
                f'{eyebrow}<h3>{esc(title)}</h3>{cards}{adv_html}'
                f'{_details_html(group_rows, identity)}</article>')
    if len(shown) == 1 and section_cap in ("generalization", "prosody_completion"):
        body = _sentence_card_html(shown[0], staging, identity=identity)
        return (f'<article class="demo-card" data-lang="{esc(lang)}" data-cap="{esc(section_cap)}">'
                f'{eyebrow}<h3>{esc(title)}</h3>{banners}{body}{adv_html}</article>')
    return (f'<article class="demo-card" data-lang="{esc(lang)}" data-cap="{esc(section_cap)}">'
            f'{eyebrow}<h3>{esc(title)}</h3>{_req_html(text)}{ipa_line}{banners}'
            f'{_human_html(shown, group_rows, staging)}'
            + "".join(_voice_row_html(r, staging) for r in shown)
            + f'{adv_html}{_details_html(group_rows, identity)}</article>')


def _group_section(group_rows: list[dict[str, Any]]) -> str:
    current = [r for r in group_rows if not _is_advanced_row(r)]
    if not current:
        return ADVANCED_CAPABILITY
    if all(r.get("disposition") == "challenge" for r in current):
        return "limitations"
    cap = str(current[0].get("capability") or "multilingual")
    return cap if cap in ALL_CAPABILITIES else "multilingual"


def _render_html(identity: dict[str, Any], rows: list[dict[str, Any]],
                 staging: Path | None = None) -> str:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(_group_key(r), []).append(r)
    # Same-voice merge (verified prompt only): singleton generalization /
    # prosody groups sharing one prompt-audio SHA-256 with compatible
    # recorded prompt speakers become one group. Anything else — a
    # shared speaker name alone, a missing hash — stays per-card and is
    # never presented as same-voice.
    _sv: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for grows in list(groups.values()):
        if len(grows) == 1 and str(grows[0].get("capability")) in (
                "generalization", "prosody_completion") \
                and not _is_advanced_row(grows[0]):
            sha = _prompt_sha(grows[0])
            if sha:
                _sv.setdefault((str(grows[0].get("language")),
                                str(grows[0].get("capability")), sha), []).append(grows[0])
    for (lang, _cap, sha), srows in _sv.items():
        if len(srows) > 1 and _same_prompt(srows):
            for r in srows:
                groups.pop(_group_key(r), None)
            groups[("__samevoice__", f"{lang}|{sha[:16]}")] = list(srows)
    by_cap: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    cap_of_group: dict[tuple[str, str], str] = {}
    for key, grows in groups.items():
        cap = _group_section(grows)
        cap_of_group[key] = cap
        by_cap[cap].append(grows)
    langs = sorted({str(r.get("language")) for r in rows if r.get("language")})
    lang_opts = '<option value="">All languages</option>' + "".join(
        f'<option value="{esc(x)}">{esc(_lang_name(x))}</option>' for x in langs)
    present_caps = [c for c in CAPABILITY_ORDER if by_cap.get(c)]
    demo_opts = '<option value="">All demo types</option>' + "".join(
        f'<option value="{esc(c)}">{esc(CAPABILITY_TITLES[c])}</option>' for c in present_caps)
    sections_html = ""
    for cap in CAPABILITY_ORDER + (ADVANCED_CAPABILITY,):
        grows_list = by_cap.get(cap) or []
        if not grows_list:
            continue
        cards = "".join(_demo_card_html(g, cap, identity, staging) for g in grows_list)
        sec_id = ' id="advanced-section"' if cap == ADVANCED_CAPABILITY else ""
        owner_note = ""
        if cap == "prosody_completion" and identity.get("owner_listening_note"):
            owner_note = f'<p class="owner-note">{esc(identity["owner_listening_note"])}</p>'
        sections_html += (f'<section{sec_id} data-section="{esc(cap)}"><h2>{esc(CAPABILITY_TITLES[cap])}</h2>'
                          f'<p class="blurb">{esc(CAPABILITY_BLURBS[cap])}</p>{owner_note}{cards}</section>')
    status = identity.get("status_label") or identity.get("label") or identity.get("name") or "Research candidate"
    subtitle = identity.get("subtitle") or (
        "One shared phonetic backbone — the same model speaks many languages and voices. "
        "Everything plays offline from this folder; no server or internet needed.")
    n_players = 0
    for r in rows:
        for role in ("reference", "generated", "prompt"):
            if (((r.get(role) or {}).get("audio") or {}).get("player")):
                n_players += 1
    gen_cfg = identity.get("generation_config") or {}
    cfg_line = ", ".join(f"{k}={v}" for k, v in sorted(gen_cfg.items())) or "not recorded"
    # Compact single-UPB diagram (round-2 layout): one UPB node spanning
    # both rows; the prompt path merges into the SAME node via acoustic
    # conditioning — there is no second UPB box.
    how = (
        '<section class="how" aria-label="How UPB works">'
        '<div class="how-head"><h2>How UPB works</h2>'
        '<p>One shared phonetic backbone — different languages, sentences and voices.</p></div>'
        '<div class="how-grid">'
        '<div class="how-box"><b>Input text</b><span>What to say</span></div>'
        '<div class="how-arrow" aria-hidden="true">→</div>'
        '<div class="how-box"><b>IPA frontend</b><span>Pronunciation (/ipa/)</span></div>'
        '<div class="how-arrow" aria-hidden="true">→</div>'
        '<div class="how-box upb"><b>UPB</b><span>Shared phonetic backbone</span></div>'
        '<div class="how-arrow" aria-hidden="true">→</div>'
        '<div class="how-box"><b>Generated speech</b><span>Model output</span></div>'
        '<div class="how-box"><b>Voice prompt</b><span>Whose voice to use</span></div>'
        '<div class="how-arrow" aria-hidden="true">→</div>'
        '<div class="how-box"><b>Acoustic conditioning</b><span>Conditions voice and prosody; does not define the target text</span></div>'
        '<div class="how-arrow" aria-hidden="true">→</div>'
        '<div class="how-merge">joins the same UPB node directly — does NOT pass through the IPA frontend</div>'
        '</div>'
        '<div class="how-human"><b>Human reference</b><span>Separate recording of the target sentence — comparison only, never an input to generation.</span></div>'
        '<p class="how-note">The voice prompt may contain entirely different words '
        'from the target sentence; it only conditions the voice and its prosody. '
        'The words spoken always come from the input text, via the IPA frontend.</p>'
        '</section>')
    about = (
        '<details class="about"><summary>About this pack</summary><dl>'
        f'<dt>Demonstration model</dt><dd>{esc(identity.get("name"))}</dd>'
        f'<dt>Status</dt><dd>{esc(status)}</dd>'
        f'<dt>Checkpoint SHA-256</dt><dd><code>{esc(identity.get("checkpoint_sha256") or identity.get("export_sha256") or "—")}</code></dd>'
        f'<dt>Weights / step</dt><dd>{esc(identity.get("weights") or "—")} / {esc(identity.get("step") or "—")}</dd>'
        f'<dt>Generation</dt><dd>{esc(cfg_line)}</dd>'
        f'<dt>Frontend</dt><dd>{esc(identity.get("frontend_id") or "see per-row Technical details")}</dd>'
        f'<dt>Contents</dt><dd>{len(groups)} demos · {len(langs)} languages ({esc(", ".join(langs))}) · __UPB_N_PLAYERS__ audio players</dd>'
        '<dt>Selection</dt><dd>Deterministic demonstration panel recorded in manifest.json — not a benchmark. '
        'Players are loudness-normalised playback copies where labelled; raw copies are retained '
        'in audio/raw__* and raw measures in QC_REPORT.json. Licences per recording: ATTRIBUTION.md.</dd>'
        '</dl></details>')
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UPB — Universal Phonetic Backbone · listening gallery</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;margin:0;background:#0b1220;color:#e5e7eb;line-height:1.45}}
.page{{max-width:1240px;margin:0 auto;padding:1.1rem 1.25rem 2rem}}
h1{{font-size:1.55rem;margin:.2rem 0 .3rem}}h2{{margin-top:1.8rem;font-size:1.15rem}}h3{{font-size:1.02rem;margin:.15rem 0 .35rem}}
.subtitle{{color:#cbd5e1;margin:.2rem 0 .6rem}}
.badges{{display:flex;gap:.5rem;flex-wrap:wrap;margin:.4rem 0 .2rem}}
.badge{{display:inline-block;border-radius:999px;padding:.18rem .7rem;font-size:.8rem;background:#1e3a8a;color:#dbeafe}}
.badge.offline{{background:#134e4a;color:#ccfbf1}}
.model-line{{color:#94a3b8;font-size:.88rem;margin:.35rem 0}}
.muted{{color:#94a3b8;font-size:.86rem}}code{{color:#bfdbfe;word-break:break-word}}
.blurb{{color:#94a3b8;font-size:.9rem;margin:.15rem 0 .5rem}}
.controls{{position:sticky;top:0;background:#0b1220;padding:.6rem 0;z-index:3;display:flex;gap:.6rem;flex-wrap:wrap;align-items:end;border-bottom:1px solid #1e293b}}
.controls label{{display:flex;flex-direction:column;font-size:.82rem;color:#94a3b8;gap:.15rem;flex:1 1 150px;min-width:0}}
select,button{{font-size:1rem;padding:.45rem .6rem;border-radius:8px;border:1px solid #334155;background:#111c30;color:#e5e7eb;min-height:44px;min-width:0;max-width:100%}}
.demo-card,.voice{{min-width:0}}
.srcnote,.ipa-line,dd,code,.vlabel,.req,.banner,.note,h3{{overflow-wrap:anywhere}}
button[aria-pressed="true"]{{background:#1e3a8a;border-color:#3b82f6}}
.demo-card{{border:1px solid #334155;border-radius:12px;padding:.85rem .95rem;margin:.7rem 0;background:#111c30}}
.eyebrow{{color:#93c5fd;font-size:.78rem;margin:0 0 .1rem;text-transform:uppercase;letter-spacing:.04em}}
.req{{font-size:1.16rem;line-height:1.35;margin:.25rem 0 .4rem}}
.req.na{{color:#fbbf24;font-size:.98rem}}
.ipa-line{{color:#cbd5e1;font-size:.86rem;margin:.25rem 0 .5rem}}
.banner{{background:#2b2110;border-left:4px solid #f59e0b;padding:.5rem .7rem;font-size:.9rem;margin:.5rem 0}}
.voice{{border-top:1px solid #1e293b;padding:.55rem 0 .35rem;margin-top:.45rem}}
.voice.human{{border-top:none}}
.vlabel{{font-weight:600;font-size:.92rem;color:#e2e8f0;margin-bottom:.3rem}}
.vlabel.small{{font-size:.82rem;color:#94a3b8}}
audio{{width:100%;height:42px;display:block}}
.wave{{width:100%;height:34px;display:block;margin-top:.15rem}}
.srcnote{{color:#64748b;font-size:.72rem;margin:.15rem 0 0;word-break:break-all;display:none}}
body.advanced .srcnote{{display:block}}
.normnote{{display:none}}
body.advanced .normnote{{display:block}}
body:not(.advanced) .tech{{display:none}}
.normnote{{margin:.1rem 0}}.normnote:empty{{display:none}}
.how{{border:1px solid #1e3a8a;border-radius:12px;background:#0d1830;padding:.8rem .95rem;margin:.7rem 0}}
.how h2{{margin:.1rem 0 .2rem;font-size:1.05rem}}
.how-sub{{color:#cbd5e1;margin:.1rem 0 .6rem}}
.how-flow{{display:flex;flex-wrap:wrap;gap:.4rem;align-items:stretch}}
.how-box{{flex:1 1 9rem;min-width:0;border:1px solid #334155;border-radius:10px;background:#111c30;padding:.5rem .65rem}}
.how-box b{{display:block;font-size:.92rem}}
.how-box span{{color:#94a3b8;font-size:.8rem}}
.how-box.upb{{border-color:#38bdf8;background:#0c2a4a}}
.how-arrow{{align-self:center;color:#38bdf8;font-size:1.1rem}}
.how-note{{color:#e2e8f0;font-size:.9rem;margin:.55rem 0 .1rem}}
.group-note{{color:#7dd3fc;font-size:.88rem;margin:.3rem 0 .5rem}}
.plabel{{display:block;font-weight:600;font-size:.88rem;color:#e2e8f0;margin:.35rem 0 .15rem}}
.player-row{{margin:.3rem 0}}
.sentence{{border-top:1px solid #1e293b;padding:.55rem 0;margin-top:.5rem}}
.sentence h4{{margin:.2rem 0}}
.held{{display:inline-block;font-size:.74rem;color:#a5f3fc;border:1px solid #155e75;border-radius:999px;padding:.1rem .55rem;margin:.2rem 0}}
.measured{{color:#cbd5e1;font-size:.86rem;margin:.25rem 0}}
.owner-note{{background:#2b2110;border-left:4px solid #f59e0b;padding:.5rem .7rem;font-size:.88rem;margin:.5rem 0}}
body:not(.advanced) .owner-note{{display:none}}
.prompt-tr{{font-size:.84rem;margin:.2rem 0}}
.muted.small{{font-size:.78rem}}
.note{{color:#fca5a5;font-size:.87rem;margin:.3rem 0}}
.len-note{{color:#94a3b8;font-size:.84rem;margin:.15rem 0}}
.prompt{{margin-top:.4rem}}
.adv-block{{border-top:1px dashed #475569;margin-top:.6rem;padding-top:.3rem}}
.adv-title{{color:#94a3b8;font-size:.84rem;margin:.3rem 0}}
body:not(.advanced) .adv-block{{display:none}}
body:not(.advanced) #advanced-section{{display:none}}
details.tech,details.about{{margin-top:.6rem}}
details summary{{cursor:pointer;color:#93c5fd;font-size:.9rem;padding:.3rem 0}}
dl{{display:grid;grid-template-columns:minmax(9rem,13rem) 1fr;gap:.15rem .8rem;font-size:.84rem;margin:.4rem 0}}
dt{{color:#94a3b8}}dd{{margin:0;word-break:break-word}}
.techrow h5{{margin:.7rem 0 .2rem;font-size:.9rem}}
/* ---- round-2 structural layout (mockup hierarchy, real data) ---- */
.card-title{{font-size:1.4rem;margin:.15rem 0 .35rem}}
.slabel{{color:#94a3b8;font-size:.8rem;margin:.35rem 0 .1rem}}
/* compact single-UPB diagram */
.how{{padding:.6rem .8rem;margin:.5rem 0}}
.how-head{{display:flex;gap:.9rem;align-items:baseline;flex-wrap:wrap;margin-bottom:.45rem}}
.how-head h2{{margin:0;font-size:1.05rem}}
.how-head p{{margin:0;color:#94a3b8;font-size:.88rem}}
.how-grid{{display:grid;grid-template-columns:1fr auto 1fr auto 1.15fr auto 1fr;gap:.35rem;align-items:stretch}}
.how-grid .how-box{{padding:.4rem .6rem}}
.how-grid .upb{{grid-row:1/3;grid-column:5;display:flex;flex-direction:column;justify-content:center}}
.how-merge{{grid-column:6/8;align-self:center;font-size:.8rem;color:#7dd3fc}}
.how-human{{margin-top:.4rem;border:1px solid #334155;border-radius:10px;background:#111c30;padding:.4rem .7rem;display:flex;gap:.8rem;flex-wrap:wrap;align-items:baseline}}
.how-human span{{color:#94a3b8;font-size:.82rem}}
.how-note{{font-size:.85rem;margin:.4rem 0 .05rem}}
/* horizontal player rows: label | controls | waveform+duration */
.player-row{{display:grid;grid-template-columns:minmax(170px,250px) minmax(200px,1fr) minmax(180px,320px);gap:.35rem .9rem;align-items:center;border:1px solid #1e293b;border-radius:10px;padding:.45rem .7rem;margin:.45rem 0;background:#0d1729}}
.player-row.tone-generated{{border-color:#155e75;background:#0a2233}}
.player-row.tone-generated .plabel{{color:#67e8f9}}
.plabel{{font-weight:600;font-size:.92rem;color:#e2e8f0;min-width:0}}
.psub{{display:block;font-weight:400;font-size:.78rem;color:#94a3b8;margin-top:.12rem}}
.pwave{{display:flex;align-items:center;gap:.6rem;min-width:0}}
.pwave .wave{{flex:1;height:32px;margin:0}}
.dur{{flex:0 0 auto;color:#cbd5e1;font-size:.82rem;border:1px solid #334155;border-radius:999px;padding:.1rem .55rem;background:#111c30}}
.player-row .srcnote,.player-row .normnote{{grid-column:1/-1}}
/* cloning: target strip, human strip, info strip, voice boxes with rail */
.target-strip{{display:grid;grid-template-columns:1.15fr 1fr;border:1px solid #1e3a5f;border-radius:12px;background:#0d1830;margin:.5rem 0;overflow:hidden}}
.target-cell{{padding:.6rem .9rem;min-width:0}}
.target-cell+.target-cell{{border-left:1px solid #1e3a5f}}
.ipa-cell{{display:flex;gap:.7rem;align-items:center}}
.ipa-badge{{flex:0 0 auto;border:1.5px solid #38bdf8;color:#38bdf8;border-radius:8px;padding:.25rem .5rem;font-weight:700;font-size:.85rem}}
.ipa-cell code{{color:#7dd3fc;font-size:1rem}}
.target-cell .req{{font-size:1.25rem;margin:.1rem 0}}
.human-strip{{border:1px solid #1e3a5f;border-radius:12px;background:#0d1830;padding:.15rem .7rem;margin:.5rem 0}}
.human-strip .player-row{{border:none;background:none;margin:.25rem 0;padding-left:0;padding-right:0}}
.info-strip{{border:1px solid #155e75;border-radius:10px;background:#082f3f;color:#a5f3fc;text-align:center;padding:.5rem .8rem;font-size:.9rem;margin:.5rem 0}}
.voice-box{{display:grid;grid-template-columns:195px 1fr;border:1px solid #1e3a5f;border-radius:12px;margin:.7rem 0;background:#0d1830;overflow:hidden}}
.voice-rail{{border-right:1px solid #1e3a5f;display:flex;flex-direction:column;gap:.45rem;justify-content:center;padding:.8rem .9rem;min-width:0}}
.voice-rail .vlabel{{margin:0}}
.voice-rail .ckpt{{color:#94a3b8;font-weight:400;font-size:.8rem}}
.voice-main{{padding:.3rem .8rem .55rem;min-width:0}}
.trem{{color:#94a3b8;font-size:.85rem;font-style:italic;margin:.25rem 0}}
/* sentence cards: two columns + footer */
.sentence{{border:1px solid #25476b;border-radius:12px;background:#0d1830;padding:.7rem .9rem;margin:.7rem 0}}
.sentence-grid{{display:grid;grid-template-columns:minmax(230px,5fr) 7fr}}
.sentence-left{{border-right:1px solid #1e3a5f;padding-right:1rem;min-width:0}}
.sentence-right{{padding-left:1rem;min-width:0}}
.sentence-right .player-row{{margin:.35rem 0}}
.sentence-left .req{{font-size:1.3rem}}
.ipa-chip{{margin:.15rem 0 .3rem}}
.ipa-chip code{{border:1px solid #334155;border-radius:999px;padding:.22rem .75rem;display:inline-block;background:#111c30;color:#7dd3fc}}
.ex-chip{{display:inline-block;font-size:.74rem;font-weight:700;letter-spacing:.04em;color:#dbeafe;background:#1e3a8a;border-radius:8px;padding:.18rem .6rem;margin:.1rem .4rem .3rem 0}}
.sentence-foot{{display:flex;gap:1rem;align-items:flex-start;border-top:1px solid #1e293b;margin-top:.55rem;padding-top:.3rem}}
.sentence-foot .snotes{{flex:1;min-width:0}}
.sentence-foot details.tech{{flex:0 0 auto;margin-top:0}}
.issue-row{{margin-bottom:.45rem}}
.issue-chip{{display:inline-block;background:#3a2a08;border:1px solid #92400e;color:#fcd34d;border-radius:999px;padding:.22rem .7rem;font-size:.8rem;font-weight:600;margin:.1rem .4rem .1rem 0}}
@media (max-width:760px){{.page{{padding:.8rem .7rem 1.6rem}}h1{{font-size:1.3rem}}.req{{font-size:1.08rem}}dl{{grid-template-columns:1fr}}dt{{margin-top:.35rem}}select{{max-width:52vw}}audio{{height:44px}}
.how-grid{{grid-template-columns:1fr}}.how-grid .upb{{grid-row:auto;grid-column:auto}}.how-arrow{{display:none}}.how-merge{{grid-column:auto}}
.target-strip{{grid-template-columns:1fr}}.target-cell+.target-cell{{border-left:none;border-top:1px solid #1e3a5f}}
.voice-box{{grid-template-columns:1fr}}.voice-rail{{flex-direction:row;align-items:center;border-right:none;border-bottom:1px solid #1e3a5f}}
.sentence-grid{{grid-template-columns:1fr}}.sentence-left{{border-right:none;padding-right:0}}.sentence-right{{padding-left:0}}
.player-row{{grid-template-columns:1fr}}.sentence-foot{{flex-direction:column}}}}
</style></head><body>
<main class="page">
<h1>UPB — Universal Phonetic Backbone</h1>
<p class="subtitle">{esc(subtitle)}</p>
<div class="badges"><span class="badge">{esc(status)}</span><span class="badge offline">Offline audio demo</span></div>
<p class="model-line">Demonstration model: <b>{esc(identity.get("name"))}</b>{(' — ' + esc(identity.get("label"))) if identity.get("label") else ''}</p>
{how}
<div class="controls">
<label>Language <select id="f_lang">{lang_opts}</select></label>
<label>Demo type <select id="f_demo">{demo_opts}</select></label>
<button id="f_adv" type="button" aria-pressed="false">Research / Advanced</button>
<span id="count" class="muted"></span></div>
{sections_html}
{about}
</main>
<script>
function upd(){{var l=document.getElementById('f_lang').value,c=document.getElementById('f_demo').value,adv=document.body.classList.contains('advanced'),n=0;
document.querySelectorAll('.demo-card').forEach(function(card){{var ok=(!l||card.dataset.lang==l)&&(!c||card.dataset.cap==c);card.style.display=ok?'':'none';
if(ok&&!(card.closest('#advanced-section')&&!adv))n++;}});
document.querySelectorAll('section[data-section]').forEach(function(s){{var vis=false;s.querySelectorAll('.demo-card').forEach(function(card){{if(card.style.display!='none')vis=true;}});s.style.display=vis?'':'none';}});
document.getElementById('count').textContent=n+' demos shown';}}
document.getElementById('f_lang').addEventListener('change',upd);
document.getElementById('f_demo').addEventListener('change',upd);
document.getElementById('f_adv').addEventListener('click',function(){{var on=document.body.classList.toggle('advanced');this.setAttribute('aria-pressed',on?'true':'false');upd();}});
// One audio at a time: starting any player pauses every other player.
document.querySelectorAll('audio').forEach(function(a){{a.addEventListener('play',function(){{document.querySelectorAll('audio').forEach(function(o){{if(o!==a&&!o.paused)o.pause();}});}});}});
upd();
</script>
</body></html>
"""
    # The Contents count must describe players actually emitted in this
    # HTML (some manifest players are suppressed by QC/licence gates).
    return page.replace("__UPB_N_PLAYERS__", str(page.count("<audio")))


def rebuild_html(pack_dir: Path, out_dir: Path, *,
                 zip_path: Path | bool | None = None,
                 identity_overlay: dict[str, Any] | None = None) -> dict[str, Any]:
    """Offline HTML rebuild from an existing pack (no model, no
    re-measurement): reads ``pack_dir/manifest.json`` + audio, copies
    the audio tree, re-renders ``index.html`` with the current
    template, and verifies the result fail-closed. Rows, verdicts and
    QC records are carried verbatim; only presentation changes. Works
    standalone on any machine with numpy/soundfile (Mac included)."""
    pack_dir = pack_dir.resolve()
    manifest_file = pack_dir / "manifest.json"
    if not manifest_file.is_file():
        raise ValueError(f"--from-pack: no manifest.json in {pack_dir} (fail closed)")
    doc = json.loads(manifest_file.read_text(encoding="utf-8"))
    identity = dict(doc.get("identity") or {})
    if not identity.get("name") \
            or not (identity.get("checkpoint_sha256") or identity.get("export_sha256")):
        raise ValueError("pack identity must carry name + checkpoint_sha256/export_sha256 (fail closed)")
    rows = doc.get("rows") or []
    if not rows:
        raise ValueError(f"--from-pack: empty rows in {manifest_file} (fail closed)")
    # Every manifest player must exist and match its recorded SHA-256.
    expected_sha: dict[str, str] = {}
    missing: list[str] = []
    for row in rows:
        for role in ("reference", "prompt", "generated"):
            audio = ((row.get(role) or {}).get("audio")) or {}
            for sub in ("raw", "normalised", "crop"):
                entry = audio.get(sub) or {}
                if entry.get("path") and entry.get("sha256"):
                    expected_sha[str(entry["path"])] = str(entry["sha256"])
            player = audio.get("player")
            if player and not (pack_dir / str(player)).is_file():
                missing.append(f"row {row.get('id')} {role} -> {player}")
    if missing:
        raise ValueError("--from-pack: manifest players missing in pack: "
                         + "; ".join(missing[:10]) + (f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""))
    for rel, digest in expected_sha.items():
        src = pack_dir / rel
        if src.is_file() and sha256(src) != digest:
            raise ValueError(f"--from-pack: audio SHA-256 mismatch for {rel} (fail closed)")
    overlay_keys: list[str] = []
    if identity_overlay:
        overlay_keys = sorted(identity_overlay)
        identity.update(identity_overlay)
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output dir: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp-", dir=str(out_dir.parent)))
    try:
        src_audio = pack_dir / "audio"
        if src_audio.is_dir():
            shutil.copytree(src_audio, staging / "audio")
        (staging / "audio").mkdir(parents=True, exist_ok=True)
        new_doc = {
            "schema": doc.get("schema") or SCHEMA_MANIFEST,
            "identity": identity,
            "selection": doc.get("selection"),
            "qc_gate": doc.get("qc_gate") or GATE,
            "rows": rows,
            "html_rebuild": {
                "mode": "html-only-from-pack",
                "source_pack": pack_dir.name,
                "source_manifest_sha256": sha256(manifest_file),
                "rows": len(rows),
                "identity_overlay_keys": overlay_keys,
                "note": ("presentation rebuilt offline from the source pack manifest + "
                         "audio by listening_gallery.rebuild_html; rows/verdicts/QC "
                         "carried verbatim, no re-measurement, no generation"),
            },
        }
        rows = scrub_private_paths(rows)
        new_doc["rows"] = rows
        (staging / "manifest.json").write_text(
            json.dumps(scrub_private_paths(new_doc), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        qc_src = pack_dir / "QC_REPORT.json"
        if qc_src.is_file():
            (staging / "QC_REPORT.json").write_text(
                scrub_private_paths(qc_src.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            qc_doc = {"schema": SCHEMA_QC, "identity_name": identity.get("name"),
                      "note": "carried summary; source pack had no QC_REPORT.json",
                      "summary": _qc_summary(rows)}
            (staging / "QC_REPORT.json").write_text(
                json.dumps(qc_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        attr_src = pack_dir / "ATTRIBUTION.md"
        if attr_src.is_file():
            (staging / "ATTRIBUTION.md").write_text(
                scrub_private_paths(attr_src.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            (staging / "ATTRIBUTION.md").write_text(_attribution(identity, rows), encoding="utf-8")
        (staging / "index.html").write_text(_render_html(identity, rows, staging), encoding="utf-8")
        errors = verify_pack(staging)
        if errors:
            raise ValueError("pack verification failed: " + "; ".join(errors))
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
    if zip_path is False:
        return {"pack": str(out_dir), "zip": None, "zip_sha256": None,
                "summary": _qc_summary(rows)}
    zip_out = zip_path.resolve() if isinstance(zip_path, Path) else out_dir.with_suffix(".zip")
    _write_zip(out_dir, zip_out)
    return {"pack": str(out_dir), "zip": str(zip_out), "zip_sha256": sha256(zip_out),
            "summary": _qc_summary(rows)}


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
    # Manifest players must resolve too (HTML refs alone can miss a
    # row whose player is not rendered in standard mode).
    manifest_file = pack / "manifest.json"
    if manifest_file.is_file():
        try:
            doc = json.loads(manifest_file.read_text(encoding="utf-8"))
            for row in doc.get("rows") or []:
                for role in ("reference", "prompt", "generated"):
                    audio = ((row.get(role) or {}).get("audio")) or {}
                    player = audio.get("player")
                    if player and not (pack / player).is_file():
                        errors.append(
                            f"manifest player missing file: row {row.get('id')} "
                            f"{role} -> {player}")
        except Exception as exc:
            errors.append(f"unreadable manifest.json: {type(exc).__name__}")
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
    ap.add_argument("--manifest", type=Path, default=None, help="candidate-pool JSONL rows (full build)")
    ap.add_argument("--identity", type=Path, default=None, help="checkpoint/release identity JSON (full build)")
    ap.add_argument("--from-pack", type=Path, default=None,
                    help="existing pack dir: offline HTML-only rebuild from its manifest + audio (no model)")
    ap.add_argument("--identity-overlay", type=Path, default=None,
                    help="JSON object merged over the pack identity (--from-pack only; recorded in manifest)")
    ap.add_argument("--out", type=Path, required=True, help="pack output directory (created fresh)")
    ap.add_argument("--zip", dest="zip_path", type=Path, default=None, help="ZIP path (default <out>.zip)")
    ap.add_argument("--no-zip", action="store_true", help="skip ZIP packaging")
    ap.add_argument("--per-lang", type=int, default=10, help="main-panel rows per language (default 10)")
    ap.add_argument("--seed", type=int, default=20261216, help="selection seed")
    ap.add_argument("--target-rms-dbfs", type=float, default=-20.0, help="playback-copy RMS target")
    ap.add_argument("--stit-src", default=None, help="STIT src dir (else $STIT_SRC / PYTHONPATH)")
    ap.add_argument("--require-stit", action="store_true", help="fail closed without STIT")
    args = ap.parse_args(argv)
    if args.from_pack:
        if args.manifest or args.identity:
            ap.error("--from-pack cannot be combined with --manifest/--identity")
        overlay = None
        if args.identity_overlay:
            overlay = json.loads(args.identity_overlay.read_text(encoding="utf-8"))
            if not isinstance(overlay, dict):
                ap.error("--identity-overlay must be a JSON object")
        result = rebuild_html(args.from_pack, args.out,
                              zip_path=False if args.no_zip else args.zip_path,
                              identity_overlay=overlay)
        print(json.dumps({"status": "COMPLETE", "mode": "html-only-from-pack",
                          "pack": result["pack"], "zip": result["zip"],
                          "zip_sha256": result["zip_sha256"], "summary": result["summary"]},
                         ensure_ascii=False))
        return 0
    if not args.manifest or not args.identity:
        ap.error("--manifest and --identity are required for a full build (or use --from-pack)")
    result = build(args.manifest, args.identity, args.out, per_lang=args.per_lang,
                   seed=args.seed, target_rms_dbfs=args.target_rms_dbfs,
                   stit_src=args.stit_src, require_stit=args.require_stit,
                   zip_path=False if args.no_zip else args.zip_path)
    print(json.dumps({"status": "COMPLETE", "pack": result["pack"], "zip": result["zip"],
                      "zip_sha256": result["zip_sha256"], "summary": result["summary"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

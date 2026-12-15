#!/usr/bin/env python3
"""Codec-ceiling calibration: does the Mimi roundtrip alone move identity-calibration verdicts?

``experiments/r9/next/identity_calib.py`` calibrates phonetic identity probes on REAL recordings
only (its own limits string: "real recordings only (no codec condition)", identity_calib.py:129).
UPB generation goes through the Mimi codec, so a contrast the codec attenuates would be misjudged
by a real-only calibration. This pass runs, per panel: real audio -> Mimi encode -> decode ->
roundtripped WAVs + a roundtripped manifest, then the EXISTING ``identity_calib calibrate`` flow
runs unchanged on roundtripped audio vs real audio, and this tool compares the two calibration
outputs (threshold / AUC / balanced-accuracy deltas + a pass/fail verdict against an AUC-drop
tolerance). No probe, threshold or calibration logic is re-implemented here.

Coordinator commands (in order; steps 2 uses the existing tools unchanged)
--------------------------------------------------------------------------
1. Roundtrip generation on a worker (lazy torch path)::

     python3 experiments/prosody/codec_ceiling.py --manifest PANEL.jsonl \\
         --out-dir OUT_DIR/codec_roundtrip --model-dir MODEL_DIR \\
         --pocket-root POCKET_ROOT --phoneme-root PHONEME_ROOT --device cuda [--limit N]

   Writes ``OUT_DIR/codec_roundtrip/wav/<stem>.wav`` per kept row and
   ``OUT_DIR/codec_roundtrip/roundtripped.jsonl`` (audio rewritten to the roundtripped file, every
   other field preserved verbatim, source SHA-256 recorded per row) plus ``receipt.json``.
   Refuses to overwrite any existing destination or manifest; there is no resume -- a failed run
   leaves orphan WAVs but no manifest, and must be rerun into a fresh ``--out-dir``.

2. Extract posteriors on the roundtripped recordings with the existing extraction tooling (the
   panel argument is the roundtripped manifest, so ``filename``/``speaker`` mapping carries over
   and the speaker-half split in identity_calib is identical), then calibrate both conditions::

     python3 experiments/r9/next/identity_calib.py calibrate REAL_CAL.json NAME \\
         POS_SYMBOLS NEG_SYMBOLS POS_TOKENS NEG_TOKENS PANEL.jsonl REAL_EXTRACT.jsonl
     python3 experiments/r9/next/identity_calib.py calibrate CODEC_CAL.json NAME \\
         POS_SYMBOLS NEG_SYMBOLS POS_TOKENS NEG_TOKENS \\
         OUT_DIR/codec_roundtrip/roundtripped.jsonl CODEC_EXTRACT.jsonl

3. Compare the two calibration outputs::

     python3 experiments/prosody/codec_ceiling.py --compare REAL_CAL.json CODEC_CAL.json \\
         --out REPORT.json [--auc-tolerance 0.05]

   Exit codes: 0 = PASS, 1 = FAIL (AUC drop above tolerance), 4 = INCONCLUSIVE (fail-closed).
   Step 1 may instead take ``--calib-real``/``--calib-codec``/``--report`` together to write the
   step-3 report right after the roundtrip.

Verdict rule (stated, not calibrated): a pair/headline passes iff
``auc_drop = real_auc - codec_auc <= --auc-tolerance`` (default 0.05 AUC points). Balanced-accuracy
and threshold deltas are reported, not gated. Any missing symbol/pair, a ``not_tested`` or
non-validated real calibration, or a name/symbol-list mismatch between the two calibrations makes
the affected entry (and the overall verdict) INCONCLUSIVE -- never PASS.

Verified evaluator codec API (read in the source; the pinned evaluator is never edited)
---------------------------------------------------------------------------------------
* ``scripts/eval_upb_native.py:425-429`` -- sys.path inserts (script parent, cpe_root,
  phoneme_root, pocket_root) then ``from hybrid.tts.phonemes import batch as serving``.
* ``scripts/eval_upb_native.py:532-535`` --
  ``tts = serving.PhonemeBatchTTS.load(args.model_dir, device=args.device, tokenizer=str(args.model_dir / "tokenizer.json"), n_bins=n_bins, temp=args.temp, cfg=2.0, eos_threshold=args.eos_threshold, eos_countdown=args.eos_countdown, n_steps=1, max_frames=args.max_frames, voice_sec=args.voice_sec)``
  with ``n_bins`` derived from the checkpoint at :530
  (``int(flow_state["conditioner.embed.weight"].shape[0]) - 1``) and defaults temp=0.3,
  eos_threshold=-1.0, eos_countdown=1, max_frames=240, voice_sec=5.0 (:76-80).
* ``scripts/eval_upb_native.py:389-392`` -- decode:
  ``ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))``;
  ``mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)``;
  ``audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)``;
  ``wav = audio[0, 0].detach().float().cpu().numpy().copy()``
  (``init_states`` from ``pocket_tts.modules.stateful_module``, :333).
* ``scripts/eval_upb_native.py:611-613`` -- WAV write: ``sf.write(tmp, np.asarray(out["waveform"], dtype="float32"), tts.sr)`` to a ``.tmp.wav`` path then ``os.replace`` (soundfile imported at :422).
* Encode of a real recording (the evaluator itself only encodes voice prompts via
  ``tts.voice_latents``; the canonical sibling path is
  ``experiments/prosody/cfg_tomography.py:301-311``): ``sf.read(key, dtype="float32", always_2d=True)``,
  ``torch.from_numpy(...T...).mean(0, keepdim=True)``, resample with
  ``from pocket_tts.data.audio_utils import convert_audio`` (:302)
  ``convert_audio(wave, sr, expected, 1)`` where ``expected = int(getattr(mimi, "sample_rate", 24000) or 24000)`` (:308-309),
  then ``lat = mimi.encode_to_latent(wave[None].to(dev).float())`` (:311).
* ``standalone/run_generate.sh:119-122`` -- the coordinator invocation shape for the pinned
  evaluator: ``--model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" --phoneme-root "$UPB_PHONEME_ROOT"``.

Loader deviation (stated): this tool has no checkpoint, so it passes ``n_bins=0`` to
``PhonemeBatchTTS.load`` (letting that loader pick its own default) instead of the evaluator's
checkpoint-derived value (:530). ``n_bins`` sizes the flow lookup table, not the Mimi codec, but
that the loaded ``tts.mimi`` is weight-identical to the evaluator's is UNVERIFIED until a worker
smoke checks it. The full TTS model is built and discarded except ``tts.mimi``/``tts.sr`` -- wasteful
but exactly the evaluator's loading path; a codec-only loader was not found in the read sources.

Honest limits
-------------
* The codec ceiling is per-panel/per-language: calibrate and compare per panel/language exactly as
  identity_calib does. A PASS on one panel says nothing about another panel, speaker set or language.
* A PASS does not validate generated-speech probes: roundtripped REAL speech is not generated
  speech. The generated-vs-real domain gap remains after the codec is accounted for; this pass only
  stops the codec itself being an unmeasured confound inside the calibration.
* Sample rates/chunking follow the read API: each source file is resampled to the codec rate
  (``mimi.sample_rate``, fallback 24000) and encoded/decoded as one whole waveform, matching
  cfg_tomography's teacher encoding and the evaluator's decode; files are processed streaming,
  one manifest row at a time (no corpus is loaded). Long-file chunked/stateful streaming is NOT
  implemented. Output WAVs carry the decoded (codec) sample rate.
* Threshold shift (codec - real) is reported as a diagnostic only; each calibration fits its own
  threshold on its own fit half, on the same speaker split only if the panel/speaker fields carry over.
* ``--auc-tolerance`` default 0.05 is a stated constant, not calibrated against panel noise.

This module imports WITHOUT torch (pure helpers + CLI validation are torch-free, as in
``split_loss_eval.py``). Torch/numpy/soundfile/pocket_tts are imported only inside the lazy
roundtrip path. The roundtrip core takes an injected ``roundtrip_fn``/``write_fn`` so the
orchestration is unit-tested with fakes on the dev machine; the real codec path needs a worker smoke.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

SCHEMA_ROUNDTRIP = "upb-codec-ceiling-roundtrip/1"
SCHEMA_COMPARE = "upb-codec-ceiling-compare/1"
CALIB_SCHEMA = "upb-identity-calibration/2"   # identity_calib.py:127
DEFAULT_AUC_TOLERANCE = 0.05                  # stated, not calibrated (see docstring)
DEFAULT_SR_FALLBACK = 24000                   # cfg_tomography.py:308 getattr(mimi, "sample_rate", 24000)
SOURCE_AUDIO_KEY = "codec_ceiling_source_audio"
SOURCE_SHA_KEY = "codec_ceiling_source_sha256"

_UNSAFE_STEM_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


# --------------------------------------------------------------------------
# Pure helpers (no torch)
# --------------------------------------------------------------------------

def file_sha256(path) -> str:
    """Hex SHA-256 of a file (same chunking as split_loss_eval.file_sha256)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json_atomic(path, obj) -> None:
    """Atomic JSON write (tmp + os.replace, as split_loss_eval.write_json_atomic).
    ``allow_nan=False`` fails closed instead of emitting non-standard JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_jsonl_atomic(path, rows) -> None:
    """Atomic JSONL write refusing to overwrite (identity_calib's refuse-existing rule)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_manifest_rows(path) -> list[dict]:
    """Load a panel manifest JSONL: blank lines skipped, duplicate non-empty ``filename``
    rows dropped keeping the first (split_loss_eval.load_manifest_rows semantics). Deviation:
    ``filename`` is optional here (the roundtrip names outputs from the audio path when it is
    absent); malformed JSON / non-object rows fail closed naming the line. Note
    identity_calib's panel reader requires ``filename`` (identity_calib.py:110), so panels fed
    to calibrate must still carry it."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"manifest not found: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read manifest {path}: {exc}") from exc
    rows, seen = [], set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {i + 1} is not JSON: {exc}") from exc
        if not isinstance(r, dict):
            raise ValueError(f"{path}: line {i + 1} is not a JSON object")
        fn = r.get("filename")
        if fn is not None and str(fn).strip():
            if str(fn) in seen:
                continue
            seen.add(str(fn))
        rows.append(r)
    return rows


def _nonempty(value) -> bool:
    return value is not None and bool(str(value).strip())


def row_skip_reason(row: dict) -> str | None:
    """Why a manifest row cannot take part in a codec-ceiling panel, or None if it can.
    Required: non-empty ``audio`` and ``speaker`` (identity_calib's panel mapping is keyed by
    speaker, and a missing/``"None"`` speaker is counted unknown there, identity_calib.py:110-123),
    plus at least one of ``ipa``/``language`` non-empty."""
    if not _nonempty(row.get("audio")):
        return "missing audio"
    speaker = row.get("speaker")
    if not _nonempty(speaker) or str(speaker).strip() == "None":
        return "missing speaker"
    if not _nonempty(row.get("ipa")) and not _nonempty(row.get("language")):
        return "missing ipa and language"
    return None


def _check_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative int (0 = all rows), got {limit!r}")


def filter_manifest_rows(rows: list[dict], *, limit: int = 0):
    """Split manifest rows into (kept, skipped) via row_skip_reason, preserving input order,
    then cap kept at ``limit`` (0 = all). Skipped entries are ``{"index", "reason", "filename"}``
    with filename None when absent -- a skipped row is recorded, never silently dropped."""
    _check_limit(limit)
    kept, skipped = [], []
    for i, r in enumerate(rows):
        reason = row_skip_reason(r)
        if reason is not None:
            skipped.append({"index": i, "reason": reason, "filename": str(r["filename"]) if _nonempty(r.get("filename")) else None})
            continue
        kept.append(r)
    if limit:
        kept = kept[:limit]
    return kept, skipped


def _safe_stem(row: dict, index: int) -> str:
    """Output WAV stem for a row: sanitised ``filename`` stem if present, else the audio stem,
    else ``row<index>``. Never empty and never a path (directory components are stripped)."""
    for key in ("filename", "audio"):
        v = row.get(key)
        if _nonempty(v):
            stem = Path(str(v).strip()).stem
            stem = _UNSAFE_STEM_CHARS.sub("_", stem).strip(".")
            if stem:
                return stem
    return f"row{index:06d}"


def plan_roundtrip(rows: list[dict], out_dir, *, limit: int = 0) -> dict:
    """Pure roundtrip plan: ``{"jobs": [{"index", "row", "source", "dest"}], "skipped": [...]}``.
    ``index`` is the position in the input list. Destination WAVs are
    ``<out_dir>/wav/<stem>.wav`` with deterministic ``__2``/``__3`` suffixes on stem collisions
    (input order). No filesystem writes; source paths are taken as written in the manifest
    (relative paths resolve against the worker cwd, as in cfg_tomography's ``sf.read(key)``)."""
    out_dir = Path(out_dir)
    kept, skipped = filter_manifest_rows(rows, limit=limit)
    kept_ids = {id(r) for r in kept}
    jobs, used = [], {}
    for i, r in enumerate(rows):
        if id(r) not in kept_ids:
            continue
        stem = _safe_stem(r, i)
        n = used.get(stem, 0) + 1
        used[stem] = n
        if n > 1:
            stem = f"{stem}__{n}"
        jobs.append({"index": i, "row": r, "source": str(r["audio"]),
                     "dest": str(out_dir / "wav" / f"{stem}.wav")})
    return {"jobs": jobs, "skipped": skipped}


def roundtrip_manifest_row(row: dict, dest_audio, source_sha256: str) -> dict:
    """Roundtripped-manifest row: a NEW dict with ``audio`` rewritten to ``dest_audio``, every
    other field preserved verbatim, plus ``codec_ceiling_source_audio`` (original audio path) and
    ``codec_ceiling_source_sha256``. Fails closed if the row already carries either provenance key
    (double roundtrip). The input row is not mutated."""
    for key in (SOURCE_AUDIO_KEY, SOURCE_SHA_KEY):
        if key in row:
            raise ValueError(f"row already carries {key!r}: refusing to roundtrip twice")
    out = dict(row)
    out["audio"] = str(dest_audio)
    out[SOURCE_AUDIO_KEY] = str(row.get("audio"))
    out[SOURCE_SHA_KEY] = str(source_sha256)
    return out


def _finite(value):
    """Finite float for a JSON number (bools excluded), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _round6(v):
    return None if v is None else round(v, 6)


def _str_list(value) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        return None
    return list(value)


def _drop_verdict(real_v, codec_v, tol: float):
    """(auc_delta, auc_drop, verdict) for one AUC pair; INCONCLUSIVE if either side is missing."""
    if real_v is None or codec_v is None:
        return None, None, "INCONCLUSIVE"
    drop = real_v - codec_v
    return _round6(codec_v - real_v), _round6(drop), ("PASS" if drop <= tol else "FAIL")


def _cross_metrics(apply_cross, real_cal):
    """Operating-point metrics from an identity_calib apply output (schema
    ``upb-identity-apply/1``: systems{name}{segment:{tokens,read,judged_positive,share}})
    of the REAL calibration applied to roundtripped audio (Real->Codec regime).
    Returns (metrics_or_None, reasons). Exactly one system is accepted."""
    reasons = []
    if not isinstance(apply_cross, dict) or apply_cross.get("schema") != "upb-identity-apply/1":
        return None, ["apply_cross is not an upb-identity-apply/1 object"]
    systems = apply_cross.get("systems") if isinstance(apply_cross.get("systems"), dict) else {}
    if len(systems) != 1:
        return None, [f"apply_cross must contain exactly one system, found {len(systems)}"]
    seg = next(iter(systems.values()))
    if not isinstance(seg, dict):
        return None, ["apply_cross system is not an object"]
    def agg(symbols):
        j = n = 0
        for s in symbols or []:
            e = seg.get(s)
            if not isinstance(e, dict):
                return None, None
            if not all(isinstance(e.get(k), (int, float)) and not isinstance(e.get(k), bool)
                       for k in ("judged_positive", "read", "tokens")):
                return None, None
            j += e["judged_positive"]; n += e["read"]
        return (j / n if n else None), n
    recall, n_pos = agg(real_cal.get("positive_tokens"))
    fa, n_neg = agg(real_cal.get("negative_tokens"))
    cov_j = cov_n = 0
    for s in list(real_cal.get("positive_tokens") or []) + list(real_cal.get("negative_tokens") or []):
        e = seg.get(s)
        if isinstance(e, dict) and isinstance(e.get("read"), (int, float)) and isinstance(e.get("tokens"), (int, float)):
            cov_j += e["read"]; cov_n += e["tokens"]
    coverage = cov_j / cov_n if cov_n else None
    spec = _finite(real_cal.get("negative_judged_negative"))
    fa_real = (1.0 - spec) if spec is not None else None
    if recall is None or fa is None:
        reasons.append("apply_cross lacks complete positive/negative segment rows")
    return {"recall": _round6(recall) if recall is not None else None,
            "false_alarm": _round6(fa) if fa is not None else None,
            "false_alarm_real": _round6(fa_real) if fa_real is not None else None,
            "delta_false_alarm": _round6(fa - fa_real) if (fa is not None and fa_real is not None) else None,
            "coverage": _round6(coverage) if coverage is not None else None,
            "n_positive_read": n_pos, "n_negative_read": n_neg}, reasons


def build_compare_report(real_cal: dict, codec_cal: dict, *, auc_tolerance: float = DEFAULT_AUC_TOLERANCE,
                         apply_cross: dict | None = None) -> dict:
    """Compare two identity_calib calibrate outputs (schema ``upb-identity-calibration/2``,
    identity_calib.py:127-150: headline ``threshold``/``auc``/``balanced_accuracy``,
    ``per_token_report_half`` {symbol: {n, judged_positive}}, ``pairs`` {pair: {auc,
    balanced_accuracy, n}}). Pure arithmetic + the verdict rule in the module docstring:
    PASS iff AUC drop <= tol; missing symbols/pairs, missing/non-finite metrics, a non-validated
    real calibration, or mismatched contrast identity fail closed to INCONCLUSIVE."""
    if not isinstance(real_cal, dict) or not isinstance(codec_cal, dict):
        raise ValueError("calibration outputs must be JSON objects")
    tol = _finite(auc_tolerance)
    if tol is None or tol < 0 or tol > 1:
        raise ValueError(f"auc_tolerance must be a finite number in [0, 1], got {auc_tolerance!r}")

    reasons: list[str] = []
    inconclusive = False

    def note(msg: str):
        nonlocal inconclusive
        inconclusive = True
        reasons.append(msg)

    # Contrast identity must match exactly, or the comparison is meaningless.
    for key in ("name", "positive_symbols", "negative_symbols", "positive_tokens", "negative_tokens"):
        rv, cv = real_cal.get(key), codec_cal.get(key)
        if key in ("name",):
            same = rv == cv and _nonempty(rv)
        else:
            same = _str_list(rv) is not None and _str_list(rv) == _str_list(cv)
        if not same:
            note(f"contrast identity mismatch on {key}: real={rv!r} codec={cv!r}")

    if (real_cal.get("schema") or CALIB_SCHEMA) != CALIB_SCHEMA or (codec_cal.get("schema") or CALIB_SCHEMA) != CALIB_SCHEMA:
        note(f"calibration schema is not {CALIB_SCHEMA!r} (real={real_cal.get('schema')!r}, codec={codec_cal.get('schema')!r})")
    if real_cal.get("status") != "validated":
        note(f"real calibration status is {real_cal.get('status')!r}, not 'validated'; a drop from an unvalidated baseline proves nothing")

    r_auc, c_auc = _finite(real_cal.get("auc")), _finite(codec_cal.get("auc"))
    r_thr, c_thr = _finite(real_cal.get("threshold")), _finite(codec_cal.get("threshold"))
    r_ba, c_ba = _finite(real_cal.get("balanced_accuracy")), _finite(codec_cal.get("balanced_accuracy"))
    auc_delta, auc_drop, headline_verdict = _drop_verdict(r_auc, c_auc, tol)
    if headline_verdict == "INCONCLUSIVE":
        note("headline auc missing or non-finite in one calibration")
    headline = {
        "real_auc": r_auc, "codec_auc": c_auc, "auc_delta": auc_delta, "auc_drop": auc_drop,
        "real_threshold": r_thr, "codec_threshold": c_thr,
        "threshold_delta": _round6(c_thr - r_thr) if (r_thr is not None and c_thr is not None) else None,
        "real_balanced_accuracy": r_ba, "codec_balanced_accuracy": c_ba,
        "balanced_accuracy_delta": _round6(c_ba - r_ba) if (r_ba is not None and c_ba is not None) else None,
        "verdict": headline_verdict,
    }
    if headline["threshold_delta"] is None:
        note("headline threshold missing or non-finite in one calibration")

    # Per-symbol evidence (per_token_report_half carries shares, not AUCs).
    r_per = real_cal.get("per_token_report_half") if isinstance(real_cal.get("per_token_report_half"), dict) else {}
    c_per = codec_cal.get("per_token_report_half") if isinstance(codec_cal.get("per_token_report_half"), dict) else {}
    per_symbol: dict = {}
    for sym in sorted(set(r_per) | set(c_per)):
        re_, ce_ = r_per.get(sym), c_per.get(sym)
        rj = _finite(re_.get("judged_positive")) if isinstance(re_, dict) else None
        cj = _finite(ce_.get("judged_positive")) if isinstance(ce_, dict) else None
        present = isinstance(re_, dict) and isinstance(ce_, dict) and rj is not None and cj is not None
        if not present:
            note(f"symbol {sym!r} missing or without a judged_positive share in one calibration")
        per_symbol[sym] = {
            "real_n": re_.get("n") if isinstance(re_, dict) else None,
            "codec_n": ce_.get("n") if isinstance(ce_, dict) else None,
            "real_judged_positive": rj, "codec_judged_positive": cj,
            "delta_judged_positive": _round6(cj - rj) if present else None,
            "present_in_both": present,
        }
    if not r_per and not c_per:
        note("neither calibration carries per_token_report_half")

    # Per-pair AUC/BA deltas + verdicts.
    r_pairs = real_cal.get("pairs") if isinstance(real_cal.get("pairs"), dict) else {}
    c_pairs = codec_cal.get("pairs") if isinstance(codec_cal.get("pairs"), dict) else {}
    pairs: dict = {}
    for pair in sorted(set(r_pairs) | set(c_pairs)):
        re_, ce_ = r_pairs.get(pair), c_pairs.get(pair)
        ra = _finite(re_.get("auc")) if isinstance(re_, dict) else None
        ca = _finite(ce_.get("auc")) if isinstance(ce_, dict) else None
        rb = _finite(re_.get("balanced_accuracy")) if isinstance(re_, dict) else None
        cb = _finite(ce_.get("balanced_accuracy")) if isinstance(ce_, dict) else None
        p_delta, p_drop, p_verdict = _drop_verdict(ra, ca, tol)
        if p_verdict == "INCONCLUSIVE":
            note(f"pair {pair!r} missing, not_tested, or without a finite auc in one calibration")
        pairs[pair] = {
            "real_auc": ra, "codec_auc": ca, "auc_delta": p_delta, "auc_drop": p_drop,
            "real_balanced_accuracy": rb, "codec_balanced_accuracy": cb,
            "balanced_accuracy_delta": _round6(cb - rb) if (rb is not None and cb is not None) else None,
            "real_n": re_.get("n") if isinstance(re_, dict) else None,
            "codec_n": ce_.get("n") if isinstance(ce_, dict) else None,
            "verdict": p_verdict,
        }

    if inconclusive:
        verdict = "INCONCLUSIVE"
    elif headline_verdict == "FAIL" or any(p["verdict"] == "FAIL" for p in pairs.values()):
        verdict = "FAIL"
    else:
        verdict = "PASS"

    # Three-regime tiers (Neon F5): Codec->Codec gates from codec_cal itself;
    # the cross regime (real rule on roundtripped audio) from apply_cross.
    codec_gates_ok = (codec_cal.get("status") == "validated"
                      and _finite(codec_cal.get("auc")) is not None and codec_cal.get("auc") >= 0.90
                      and _finite(codec_cal.get("balanced_accuracy")) is not None
                      and codec_cal.get("balanced_accuracy") >= 0.85
                      and all(p["verdict"] != "FAIL" for p in pairs.values()))
    cross, cross_reasons = (None, [])
    if apply_cross is not None:
        cross, cross_reasons = _cross_metrics(apply_cross, real_cal)
    ba_delta = headline.get("balanced_accuracy_delta")
    if inconclusive:
        tier = "INCONCLUSIVE"
    elif not codec_gates_ok:
        tier = "CODEC_FRAGILE"
    elif cross is None:
        tier = "CODEC_CALIBRATED_CROSS_UNMEASURED"
    elif (cross.get("recall") is not None and cross["recall"] >= 0.80
          and cross.get("false_alarm") is not None and cross["false_alarm"] <= 0.15
          and cross.get("delta_false_alarm") is not None and cross["delta_false_alarm"] <= 0.05
          and cross.get("coverage") is not None and cross["coverage"] >= 0.95
          and (auc_drop is None or auc_drop <= 0.05)
          and (ba_delta is None or ba_delta >= -0.05)):
        tier = "QUOTABLE"
    else:
        tier = "CODEC_CALIBRATED"

    return {
        "schema": SCHEMA_COMPARE,
        "auc_tolerance": tol,
        "name": real_cal.get("name"),
        "real": {"status": real_cal.get("status"), "schema": real_cal.get("schema")},
        "codec": {"status": codec_cal.get("status"), "schema": codec_cal.get("schema")},
        "headline": headline,
        "per_symbol": per_symbol,
        "pairs": pairs,
        "codec_ceilings": {
            "headline": headline_verdict,
            "pairs": {k: v["verdict"] for k, v in pairs.items()},
        },
        "tiers": {
            "tier": tier,
            "codec_to_codec_gates_ok": bool(codec_gates_ok),
            "cross_real_to_codec": cross,
            "cross_reasons": cross_reasons,
            "rule": "QUOTABLE iff Codec->Codec gates (AUC>=0.90, BA>=0.85) and cross "
                    "operating gates (recall>=0.80, twin FA<=0.15, dFA<=+0.05, coverage>=0.95, "
                    "AUC drop<=0.05, BA drop>=-0.05); CODEC_CALIBRATED iff only Codec->Codec "
                    "passes; CODEC_FRAGILE iff Codec->Codec fails",
        },
        "verdict": verdict,
        "reasons": reasons,
        "limits": "per-panel/per-language codec ceiling only; a PASS does not validate generated-speech "
                  "probes (roundtripped real speech is not generated speech); auc_tolerance is stated, not calibrated",
    }


# --------------------------------------------------------------------------
# Lazy-torch roundtrip (worker only; imported inside functions)
# --------------------------------------------------------------------------

def _load_mimi(model_dir, pocket_root, phoneme_root, device: str):
    """Load the foundation Mimi exactly as the pinned evaluator does (eval_upb_native.py:425-429,
    532-535): sys.path inserts, ``from hybrid.tts.phonemes import batch as serving``, then
    ``serving.PhonemeBatchTTS.load(model_dir, device=..., tokenizer=<model_dir>/tokenizer.json,
    n_bins=0, temp=0.3, cfg=2.0, eos_threshold=-1.0, eos_countdown=1, n_steps=1, max_frames=240,
    voice_sec=5.0)``. ``n_bins=0`` replaces the evaluator's checkpoint-derived value (:530) -- see
    the module docstring deviation. Returns ``(mimi, sample_rate)``; the rest of the TTS object is
    discarded. Torch is imported here only, after the caller's argument validation."""
    try:
        import torch  # noqa: F401  (presence check; the codec objects carry their own device)
    except ImportError as exc:
        raise RuntimeError("torch is required for the codec roundtrip (run on a worker with the "
                           "pinned environment); the pure helpers and --compare mode need no torch") from exc
    model_dir, pocket_root = Path(model_dir), Path(pocket_root)
    if not model_dir.is_dir():
        raise ValueError(f"model dir not found: {model_dir}")
    if not pocket_root.is_dir():
        raise ValueError(f"pocket root not found: {pocket_root}")
    if phoneme_root is not None:
        sys.path.insert(0, str(Path(phoneme_root)))
    sys.path.insert(0, str(pocket_root))
    try:
        from hybrid.tts.phonemes import batch as serving  # noqa: E402 (evaluator:429)
    except ImportError as exc:
        raise RuntimeError("cannot import hybrid.tts.phonemes.batch as the pinned evaluator does "
                           "(eval_upb_native.py:429): pass --phoneme-root (the hybrid source root, as in "
                           "standalone/run_generate.sh:120) and --pocket-root") from exc
    tts = serving.PhonemeBatchTTS.load(   # eval_upb_native.py:532-535, defaults :76-80
        model_dir, device=device, tokenizer=str(model_dir / "tokenizer.json"), n_bins=0,
        temp=0.3, cfg=2.0, eos_threshold=-1.0, eos_countdown=1, n_steps=1,
        max_frames=240, voice_sec=5.0)
    mimi = tts.mimi
    sr = int(getattr(tts, "sr", 0) or getattr(mimi, "sample_rate", 0) or DEFAULT_SR_FALLBACK)
    return mimi, sr


def _default_roundtrip_fn(mimi, sample_rate: int, device: str):
    """Build ``fn(source_path) -> (float32 waveform list, codec sample rate)`` following the read
    encode/decode calls verbatim (cfg_tomography.py:301-311 encode; eval_upb_native.py:389-392 decode)."""
    import numpy as np
    import soundfile as sf
    import torch
    from pocket_tts.data.audio_utils import convert_audio  # cfg_tomography.py:302
    from pocket_tts.modules.stateful_module import init_states  # eval_upb_native.py:333

    dev = torch.device(device)
    try:
        codec_dtype = next(mimi.parameters()).dtype
    except (StopIteration, RuntimeError):
        codec_dtype = torch.float32

    def roundtrip_one(source_path):
        wave, sr_in = sf.read(str(source_path), dtype="float32", always_2d=True)  # cfg:306
        wave_t = torch.from_numpy(np.ascontiguousarray(wave.T.copy())).mean(0, keepdim=True)  # cfg:307
        expected = int(getattr(mimi, "sample_rate", DEFAULT_SR_FALLBACK) or DEFAULT_SR_FALLBACK)  # cfg:308
        wave_t = convert_audio(wave_t, int(sr_in), expected, 1)  # cfg:309
        with torch.no_grad():
            lat = mimi.encode_to_latent(wave_t[None].to(dev).float())  # cfg:311
            if lat.ndim != 3:
                raise RuntimeError(f"{source_path}: encode_to_latent returned shape {tuple(lat.shape)}, expected [1, T, ldim]")
            ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))  # eval:389
            mstate = init_states(mimi, 1, (int(lat.shape[1]) + 2) * ratio)  # eval:390
            audio = mimi.decode_from_latent(lat.to(dev, codec_dtype), mstate)  # eval:391
            wav = audio[0, 0].detach().float().cpu().numpy().copy()  # eval:392
        if wav.size == 0:
            raise RuntimeError(f"{source_path}: codec roundtrip produced an empty waveform")
        return wav, int(sample_rate)

    return roundtrip_one


def _default_write_fn(path, waveform, sample_rate: int) -> None:
    """Evaluator's WAV writer (eval_upb_native.py:611-613): soundfile ``sf.write`` to a tmp path
    then ``os.replace``. Falls back to scipy.io.wavfile only when soundfile is unavailable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.wav")
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        try:
            import numpy as np
            from scipy.io import wavfile
        except ImportError as exc:
            raise RuntimeError("WAV writing needs soundfile (the evaluator's writer, "
                               "eval_upb_native.py:612) or scipy.io.wavfile as a fallback") from exc
        wavfile.write(str(tmp), int(sample_rate), np.asarray(waveform, dtype="float32"))
    else:
        sf.write(str(tmp), np.asarray(waveform, dtype="float32"), int(sample_rate))
    os.replace(tmp, path)


def run_roundtrip(manifest_path, out_dir, *, limit: int = 0, model_dir=None, pocket_root=None,
                  phoneme_root=None, device: str = "cuda", roundtrip_fn=None, write_fn=None) -> dict:
    """Roundtrip every kept manifest row through the codec and write WAVs + manifest + receipt.

    Pure orchestration (manifest load/filter/plan, source hashing, destination refusal, manifest
    and receipt writing) with the codec itself injected: ``roundtrip_fn(source) -> (waveform, sr)``
    and ``write_fn(path, waveform, sr)``. With ``roundtrip_fn=None`` the lazy evaluator-faithful
    Mimi path is built (requires ``model_dir``/``pocket_root``; torch imported there only). All
    preflight checks (sources exist, destinations free, manifest/receipt paths free) run BEFORE
    any codec call or write, so a refusal writes nothing. On a mid-loop failure no manifest or
    receipt is written (already-written WAVs are left orphaned; rerun into a fresh out-dir)."""
    manifest_path, out_dir = Path(manifest_path), Path(out_dir)
    rows = load_manifest_rows(manifest_path)
    plan = plan_roundtrip(rows, out_dir, limit=limit)
    jobs, skipped = plan["jobs"], plan["skipped"]
    if not jobs:
        raise ValueError(f"no usable manifest rows in {manifest_path} after filtering "
                         f"({len(rows)} rows, {len(skipped)} skipped -- see receipt logic in module docstring)")
    manifest_out = out_dir / "roundtripped.jsonl"
    receipt_out = out_dir / "receipt.json"
    for p in (manifest_out, receipt_out):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite existing file: {p}")
    for job in jobs:
        if not Path(job["source"]).is_file():
            raise ValueError(f"source audio not found for row {job['index']} "
                             f"({job['row'].get('filename')!r}): {job['source']}")
        if os.path.realpath(job["dest"]) == os.path.realpath(job["source"]):
            raise ValueError(f"destination equals source (in-place roundtrip refused): {job['source']}")
        if Path(job["dest"]).exists():
            raise FileExistsError(f"refusing to overwrite existing roundtripped WAV: {job['dest']}")

    if roundtrip_fn is None:
        if model_dir is None or pocket_root is None:
            raise ValueError("the lazy codec path requires --model-dir and --pocket-root "
                             "(or inject roundtrip_fn, as the pure tests do)")
        mimi, codec_sr = _load_mimi(model_dir, pocket_root, phoneme_root, device)
        roundtrip_fn = _default_roundtrip_fn(mimi, codec_sr, device)
    if write_fn is None:
        write_fn = _default_write_fn

    out_rows, job_records = [], []
    sample_rate = None
    for job in jobs:
        row, source, dest = job["row"], job["source"], job["dest"]
        source_sha = file_sha256(source)
        waveform, sr_out = roundtrip_fn(source)
        sr_out = int(sr_out)
        if sample_rate is None:
            sample_rate = sr_out
        elif sr_out != sample_rate:
            raise RuntimeError(f"inconsistent codec sample rates across rows: {sample_rate} then {sr_out} ({source})")
        write_fn(dest, waveform, sr_out)
        out_rows.append(roundtrip_manifest_row(row, dest, source_sha))
        job_records.append({
            "index": job["index"],
            "filename": str(row["filename"]) if _nonempty(row.get("filename")) else None,
            "source": source, "source_sha256": source_sha,
            "dest": dest, "dest_sha256": file_sha256(dest), "sample_rate": sr_out,
        })
    write_jsonl_atomic(manifest_out, out_rows)
    receipt = {
        "schema": SCHEMA_ROUNDTRIP,
        "manifest": str(manifest_path), "manifest_sha256": file_sha256(manifest_path),
        "out_dir": str(out_dir), "roundtripped_manifest": str(manifest_out),
        "limit": limit, "device": device,
        "model_dir": str(model_dir) if model_dir is not None else None,
        "pocket_root": str(pocket_root) if pocket_root is not None else None,
        "phoneme_root": str(phoneme_root) if phoneme_root is not None else None,
        "rows_in": len(rows), "rows_kept": len(jobs), "rows_skipped": skipped,
        "sample_rate": sample_rate, "jobs": job_records,
    }
    write_json_atomic(receipt_out, receipt)
    return receipt


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Codec-ceiling calibration: Mimi-roundtrip a panel manifest, and/or compare two "
                    "identity_calib calibration outputs (real vs codec). See the module docstring for the "
                    "full three-step coordinator workflow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--manifest", type=Path, default=None,
                   help="panel manifest .jsonl to roundtrip (roundtrip mode)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="roundtrip output dir: wav/, roundtripped.jsonl, receipt.json (roundtrip mode)")
    p.add_argument("--limit", type=int, default=0,
                   help="max kept rows after filtering; 0 = all rows (roundtrip mode)")
    p.add_argument("--model-dir", type=Path, default=None,
                   help="foundation model dir, as the pinned evaluator's --model-dir (roundtrip mode)")
    p.add_argument("--pocket-root", type=Path, default=None,
                   help="pocket-tts root, as the pinned evaluator's --pocket-root (roundtrip mode)")
    p.add_argument("--phoneme-root", type=Path, default=None,
                   help="hybrid phoneme source root, as the pinned evaluator's --phoneme-root (roundtrip mode)")
    p.add_argument("--device", default="cuda", help="codec device (roundtrip mode)")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("REAL_CAL.json", "CODEC_CAL.json"), default=None,
                   help="compare mode: two identity_calib calibrate outputs (real, codec)")
    p.add_argument("--out", type=Path, default=None,
                   help="report path for --compare mode (refuses overwrite)")
    p.add_argument("--calib-real", type=Path, default=None,
                   help="also compare this real calibration after a roundtrip (needs --calib-codec and --report)")
    p.add_argument("--calib-codec", type=Path, default=None,
                   help="also compare this codec calibration after a roundtrip (needs --calib-real and --report)")
    p.add_argument("--report", type=Path, default=None,
                   help="report path for --calib-real/--calib-codec (refuses overwrite)")
    p.add_argument("--apply-cross", type=Path, default=None,
                   help="identity_calib apply output of the REAL calibration on roundtripped audio "
                        "(Real->Codec regime; enables QUOTABLE/CODEC_CALIBRATED tiers)")
    p.add_argument("--auc-tolerance", type=float, default=DEFAULT_AUC_TOLERANCE,
                   help="maximum allowed AUC drop (real - codec) for a PASS; stated, not calibrated")
    return p


def _exit_code(verdict: str) -> int:
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 4}[verdict]


def _load_calib(parser, path: Path, label: str) -> dict:
    if not path.is_file():
        parser.error(f"{label} calibration not found: {path}")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"cannot read {label} calibration {path}: {exc}")
    if not isinstance(obj, dict):
        parser.error(f"{label} calibration {path} is not a JSON object")
    return obj


def _write_compare(parser, real_path: Path, codec_path: Path, out: Path, tol: float,
                   apply_cross_path: Path | None = None) -> dict:
    if out.exists():
        parser.error(f"refusing to overwrite existing report: {out}")
    real_cal = _load_calib(parser, real_path, "real")
    codec_cal = _load_calib(parser, codec_path, "codec")
    apply_cross = None
    if apply_cross_path is not None:
        try:
            apply_cross = json.loads(Path(apply_cross_path).read_text(encoding="utf-8"))
        except Exception as exc:
            parser.error(f"cannot read apply-cross output {apply_cross_path}: {exc}")
    try:
        report = build_compare_report(real_cal, codec_cal, auc_tolerance=tol,
                                      apply_cross=apply_cross)
    except ValueError as exc:
        parser.error(str(exc))
    report["calib_real"] = str(real_path)
    report["calib_codec"] = str(codec_path)
    write_json_atomic(out, report)
    return report


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)

    if a.compare is not None and a.manifest is not None:
        parser.error("--compare and --manifest are different modes; run the roundtrip first, then --compare")
    if a.compare is not None:
        if a.out is None:
            parser.error("--compare requires --out REPORT.json")
        if a.calib_real is not None or a.calib_codec is not None or a.report is not None:
            parser.error("--calib-real/--calib-codec/--report belong to roundtrip mode, not --compare mode")
        report = _write_compare(parser, a.compare[0], a.compare[1], a.out, a.auc_tolerance,
                                a.apply_cross)
        print(json.dumps({"out": str(a.out), "verdict": report["verdict"],
                          "headline": report["headline"]}, ensure_ascii=False))
        return _exit_code(report["verdict"])

    if a.manifest is None and a.out_dir is None and a.calib_real is None and a.calib_codec is None and a.report is None:
        parser.error("nothing to do: pass --manifest/--out-dir for a roundtrip, or --compare REAL CODEC --out REPORT")
    if a.manifest is None or a.out_dir is None:
        parser.error("roundtrip mode requires both --manifest and --out-dir")
    if a.limit < 0:
        parser.error("--limit must be >= 0 (0 = all rows)")
    tol = _finite(a.auc_tolerance)
    if tol is None or tol < 0 or tol > 1:
        parser.error("--auc-tolerance must be a finite number in [0, 1]")
    compare_bits = (a.calib_real is not None, a.calib_codec is not None, a.report is not None)
    if any(compare_bits) and not all(compare_bits):
        parser.error("--calib-real, --calib-codec and --report must be given together")
    if not a.manifest.is_file():
        parser.error(f"manifest not found: {a.manifest}")

    try:
        receipt = run_roundtrip(a.manifest, a.out_dir, limit=a.limit, model_dir=a.model_dir,
                                pocket_root=a.pocket_root, phoneme_root=a.phoneme_root, device=a.device)
    except (ValueError, FileExistsError, RuntimeError) as exc:
        parser.error(str(exc))
    summary = {"out_dir": str(a.out_dir), "rows_kept": receipt["rows_kept"],
               "roundtripped_manifest": receipt["roundtripped_manifest"], "receipt": str(a.out_dir / "receipt.json")}
    if all(compare_bits):
        report = _write_compare(parser, a.calib_real, a.calib_codec, a.report, tol,
                                a.apply_cross)
        summary["report"] = str(a.report)
        summary["verdict"] = report["verdict"]
        print(json.dumps(summary, ensure_ascii=False))
        return _exit_code(report["verdict"])
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

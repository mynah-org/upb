#!/usr/bin/env python3
"""Per-item temporal failure-mode classification from EXISTING recognition artifacts (CPU, stdlib only).

Problem: a generation that hits the frame cap, stops early, repeats, or drifts in
duration leaves different traces in the campaign ``score_recognition.py`` readout, but
the readout's headline numbers (PER, cap rate) collapse those modes together. This tool
reads a ``recognition.json`` and classifies EVERY item into explicit temporal-failure
categories -- each ``PASS`` / ``FAIL`` / ``ABSTAIN`` with a reason -- and aggregates
counts and shares per arm/language. No audio is read and no model is run: this is a
post-hoc classifier over logged fields, a complement (not a replacement) to the EOS
machinery in ``eos_offline_roc.py`` (trigger ROC on logged traces) and
``cfg_tomography.py`` (decoupled-flow/EOS generation diagnostics), whose arguments it
does not duplicate. The cap/tail vocabulary follows the receipts in
``reviews/20261215_research/CFG_TOMOGRAPHY_READOUT_20261215.md`` (clean caps vs
high-deletion caps) and ``R0_PARENT_RETENTION_20261215.md`` (cap rows beside PER).

Status: **Experimental protocol layer over STIT measures, not a replacement.** STIT
owns the audio-grounded instruments (speech bounds, EOS margin, completion calibration);
this tool only classifies what the recognition readout's own fields can decide and
abstains -- loudly, per category -- where they cannot (see the decidability table).

Recognition item format consumed (read from ``experiments/nc1/paired_recognition.py``
``items_of`` and the campaign scorer): each entry of ``items`` carries ``language``,
``filename``, ``seed``, ``condition``, ``edits``, ``ref_len``, ``hit_max_frames`` and,
in scorer versions that emit them, ``ref``/``hyp`` phone-token lists and ``frames``.
This tool additionally accepts (and documents, per category below) OPTIONAL fields
*only if present*: an edits decomposition (``deletions``/``substitutions``/
``insertions``, the ``n_``-prefixed spellings, or an ``edits`` object with those keys),
recognised tokens (``hyp``/``hyp_tokens``/``recognised_tokens``/``recognized_tokens``/
``hypothesis``/``recognised``/``recognized``) or a recognised length
(``hyp_len``/``recognised_len``/``hyp_length``/``recognised_length``), generated frames
(``frames``/``generated_frames``/``n_frames``) and per-item reference frames
(``reference_frames``/``ref_frames``/``target_frames``). The scorer versions in this
repository emit NO edit decomposition, so decomposition-dependent categories abstain on
real readouts unless a future scorer adds the fields; the report states which fields
were actually present. Loader validation mirrors ``items_of`` (status COMPLETE/PARTIAL,
a single condition unless ``--condition`` names one, no duplicate
``(language, filename, seed)`` keys, ``language``/``filename`` required) except that a
missing ``hit_max_frames`` abstains per item instead of aborting the file.

Categories (FAIL = the failure mode is evidenced; PASS = decidable and not evidenced;
ABSTAIN = the consumed fields are absent/incoherent -- abstention is per category):

* ``cap_hit`` -- ``hit_max_frames`` boolean. True -> FAIL, False -> PASS, missing or
  non-boolean -> ABSTAIN (a missing field must not read as "not at the cap").
* ``premature_stop_proxy`` -- NOT cap-based: a premature stop is generation that ended
  BEFORE the cap (``hit_max_frames`` false) while the recognised content is dominated by
  deletions (``deletions > substitutions + insertions`` in an edits decomposition whose
  parts sum to ``edits``) -- the tail of the requested phone sequence never sounded.
  Requires the decomposition; without it ABSTAIN (current readouts carry none, so this
  abstains there, correctly). A capped item PASSes here by definition (it did not stop
  early). ``cap_hit`` remains its own category above.
* ``budget_truncation_suspect`` -- capped (``hit_max_frames`` true) AND trailing
  deletions dominate (same decomposition requirement): the generation ran to the frame
  budget with the tail missing -- budget truncation, not a clean overrun. Decomposition
  required, else ABSTAIN. This is the class the cfg readout calls a high-deletion cap.
* ``missing_stop`` -- capped AND deletions do NOT dominate (the clean-cap pattern: the
  recogniser heard the content, generation just never stopped). Decomposition required,
  else ABSTAIN. Non-capped items PASS on ``missing_stop``/``budget_truncation_suspect``
  vacuously ("not flagged").
* ``truncation`` -- length-deficit proxy ``(ref_len - recognised_len) / ref_len >=
  --truncation-threshold`` (default 0.20) -> FAIL; needs recognised tokens/length and a
  positive ``ref_len`` in the same units, else ABSTAIN. Negative deficit (insertions)
  is a PASS here, not evidence of truncation.
* ``repetition`` -- excess immediate repeats: when reference tokens are present
  (``ref``/``ref_tokens``/``reference_tokens``/``reference``), the scored quantity is
  ``hyp_repeats - ref_repeats`` (immediate-repeat counts in the recognised vs reference
  token sequences), FAIL iff strictly above ``--repeat-threshold`` (default 2); the
  verdict evidence records ``mode="excess_over_ref"`` with both counts. Without
  reference tokens the absolute recognised count is used as a fallback, labelled
  ``mode="absolute_ref_unavailable"`` in the evidence. Needs recognised tokens, else
  ABSTAIN. A present-but-empty hypothesis is decidable (0 repeats -> PASS) and is
  flagged by ``truncation`` instead. One or two immediate repeats can be legitimate
  (geminates, identical vowels across syllables, and repeats the reference itself
  contains): the threshold is a stated heuristic, not a calibrated detector.
* ``duration_drift`` -- ``|frames - reference_frames| / reference_frames >
  --drift-threshold`` (default 0.30) -> FAIL; needs item frames plus reference frames
  from ``--reference-frames`` (JSON object keyed by ``"language|filename"`` or
  filename, a JSON list of ``{language, filename, frames}`` objects, or JSONL rows) or
  a per-item reference field, else ABSTAIN item by item. Frames and reference frames
  must be in the SAME units (codec frames); converting durations is the caller's job.
* ``silent_tail`` / ``spoken_tail`` -- ALWAYS ABSTAIN in this tool: whether a capped
  generation trails into silence or keeps speaking is a waveform question owned by
  STIT's audio measures (``stit.speech_bounds``, ``stit`` ctc_tail / completion
  calibration, ``stit.audio`` level/clip, EOS margin) and the in-repo waveform
  forensics in ``audit_cap_waveforms.py``. This tool never infers tail audibility
  from text fields.

Decidability (recognition.json alone; "decomposition"/"tokens" = optional fields above):

===========================  =======================  ================================
category                     decidable alone?         needs (else ABSTAIN)
===========================  =======================  ================================
cap_hit                      yes                      hit_max_frames boolean
premature_stop_proxy         no (current readouts)    NOT capped + edits decomposition
missing_stop                 no (current readouts)    capped + edits decomposition
budget_truncation_suspect    no (current readouts)    capped + edits decomposition
truncation                   only with tokens/length  recognised tokens or length + ref_len
repetition                   only with tokens         recognised tokens (+ref tokens for excess)
duration_drift               only with references     frames + reference frames
silent_tail / spoken_tail    NEVER here               audio (STIT speech_bounds / ctc_tail)
===========================  =======================  ================================

On readouts the current scorer emits, ``cap_hit`` always decides, ``truncation`` /
``repetition`` decide only where tokens are logged, ``duration_drift`` only with a
reference-frames file, and the three decomposition categories abstain -- that
abstention is the correct reading, not a tool failure.

Aggregation: per language and overall ("ALL"), per category: PASS/FAIL/ABSTAIN counts,
``decided = PASS + FAIL`` and ``share_fail = FAIL / decided`` (``None`` when nothing is
decided -- shares never use all items as the denominator, because abstentions are
informative about the readout, not about the model).

Comparison: ``--compare NAME=A.json:B.json`` (repeatable; the ``paired_recognition.py``
convention) restricts both arms to the common ``(language, filename, seed)`` keys,
reports per-category counts/shares per side on that common sample, and reports the
missing-item counts (and keys) on each side. Common keys are taken from
``paired_recognition.items_of`` imported by file path when available (recorded in the
report as ``pairing_keys_source``), else from identical local key semantics. Inferential
pairing (bootstrap intervals, sign tests over sentences) lives in
``experiments/nc1/paired_recognition.py`` over STIT's ``stit.paired.compare`` and is
deliberately NOT reimplemented here: this tool reports counts on the paired sample.

Output: deterministic JSON (sorted keys, no timestamps, no absolute paths beyond the
inputs as given) to ``--out`` (refuses to overwrite, exit 6) or stdout. Exit codes:
0 ok; 2 usage or unreadable/invalid input; 6 output exists.

CLI:
  ``eos_temporal_stress.py recognition.json [--condition C] [--reference-frames REF.json]
  [--repeat-threshold 2] [--truncation-threshold 0.20] [--drift-threshold 0.30]
  [--out OUT.json]``
  ``eos_temporal_stress.py --compare cand=A.json:base.json [--out OUT.json] [...]``
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "upb-eos-temporal-stress/1"
PASS = "PASS"
FAIL = "FAIL"
ABSTAIN = "ABSTAIN"
CATEGORIES = (
    "cap_hit",
    "premature_stop_proxy",
    "missing_stop",
    "budget_truncation_suspect",
    "truncation",
    "repetition",
    "duration_drift",
    "silent_tail",
    "spoken_tail",
)
DEFAULT_REPEAT_THRESHOLD = 2
DEFAULT_TRUNCATION_THRESHOLD = 0.20
DEFAULT_DRIFT_THRESHOLD = 0.30

_TOKEN_FIELDS = ("hyp", "hyp_tokens", "recognised_tokens", "recognized_tokens",
                 "hypothesis", "recognised", "recognized")
_REF_TOKEN_FIELDS = ("ref", "ref_tokens", "reference_tokens", "reference", "ref_phones")
_RECOGNISED_LEN_FIELDS = ("hyp_len", "recognised_len", "hyp_length", "recognised_length")
_FRAMES_FIELDS = ("frames", "generated_frames", "n_frames")
_REFERENCE_FRAME_FIELDS = ("reference_frames", "ref_frames", "target_frames")
_DECOMP_TRIPLES = (
    ("deletions", "substitutions", "insertions"),
    ("n_deletions", "n_substitutions", "n_insertions"),
)
_TAIL_REASON = ("requires audio measures (STIT speech_bounds / ctc_tail own the tail; "
                "see also audit_cap_waveforms.py); text fields cannot show whether "
                "the tail is silent or spoken")

__all__ = [
    "SCHEMA", "PASS", "FAIL", "ABSTAIN", "CATEGORIES", "StressError",
    "load_recognition", "load_reference_frames", "classify_item", "aggregate",
    "compare_readouts", "build_single", "main",
]


class StressError(ValueError):
    """Invalid readout/reference input (fail closed at file level)."""


# --------------------------------------------------------------------- helpers

def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _verdict(verdict: str, reason: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"verdict": verdict, "reason": reason}
    out.update(extra)
    return out


def item_key(item: Mapping[str, Any]) -> tuple[str, str, str]:
    """(language, filename, seed) key, with items_of's ``str(seed)`` semantics."""
    return (str(item.get("language")), str(item.get("filename")), str(item.get("seed")))


# ---------------------------------------------------------------------- loader

def _paired_recognition_path() -> Path | None:
    here = Path(__file__).resolve()
    for cand in (here.parents[2] / "experiments" / "nc1" / "paired_recognition.py",
                 here.parents[1] / "nc1" / "paired_recognition.py",
                 Path.cwd() / "experiments" / "nc1" / "paired_recognition.py"):
        if cand.is_file():
            return cand
    return None


def _load_paired_items_of(path: Path):
    target = _paired_recognition_path()
    if target is None:
        raise StressError("paired_recognition.py not found next to this tool")
    spec = importlib.util.spec_from_file_location("upb_paired_recognition_eos_stress", str(target))
    if spec is None or spec.loader is None:
        raise StressError(f"cannot build an import spec for {target}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "items_of", None)
    if not callable(fn):
        raise StressError(f"{target}: paired_recognition module has no callable items_of()")
    return fn


def load_recognition(path: str | Path, *, condition: str | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a recognition.json mirroring items_of validation (per-item abstention aside).

    Returns (items, meta). Raises StressError on file-level problems: unreadable JSON,
    an INVALID* status, several conditions without ``--condition``, missing
    language/filename, or a duplicate (language, filename, seed) key.
    """
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StressError(f"{path}: unreadable recognition JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise StressError(f"{path}: recognition JSON root is not an object")
    status = data.get("status")
    uncalibrated: list[str] = []
    if status == "PARTIAL" and isinstance(data.get("valid_languages"), dict) and data["valid_languages"]:
        uncalibrated = sorted(lang for lang, ok in data["valid_languages"].items() if not ok)
    elif status is not None and status != "COMPLETE":
        raise StressError(f"{path}: status {status!r} (expected COMPLETE or PARTIAL)")
    raw_items = data.get("items")
    if not isinstance(raw_items, list):
        raise StressError(f"{path}: 'items' is not a list")
    conds = sorted({str(i.get("condition")) for i in raw_items if isinstance(i, dict)})
    if condition is None and len(conds) > 1:
        raise StressError(
            f"{path}: several conditions {conds}: name one with --condition "
            "(they must not be pooled into one sentence unit)")
    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for i, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            raise StressError(f"{path}: item {i} is not an object")
        if condition is not None and str(raw.get("condition")) != condition:
            continue
        if "language" not in raw or "filename" not in raw:
            raise StressError(f"{path}: item {i} lacks language/filename (cannot key it)")
        key = item_key(raw)
        if key in seen:
            raise StressError(f"{path}: item {key} twice")
        seen.add(key)
        items.append(raw)
    if not items:
        raise StressError(f"{path}: no item" + (f" of condition {condition!r}" if condition else ""))
    meta = {
        "path": str(path),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "status": status,
        "condition": condition,
        "conditions_present": conds,
        "uncalibrated_languages": uncalibrated,
        "items": len(items),
    }
    return items, meta


def load_reference_frames(path: str | Path) -> tuple[dict[tuple[str, str], float], dict[str, float], dict[str, Any]]:
    """Reference frame counts by (language, filename) and by filename.

    Accepts a JSON object (``"lang|filename"`` or filename keys, optionally under a
    ``references``/``items`` key), a JSON list of ``{language, filename, frames}``
    objects (``frames``/``reference_frames``/``ref_frames`` spellings), or JSONL rows of
    the same shape. Non-positive or non-numeric values are skipped and counted.
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    by_key: dict[tuple[str, str], float] = {}
    by_filename: dict[str, float] = {}
    skipped = 0

    def put(language: str | None, filename: str, value: Any) -> None:
        nonlocal skipped
        if not _is_number(value) or float(value) <= 0:
            skipped += 1
            return
        frames = float(value)
        if language:
            by_key[(str(language), str(filename))] = frames
        by_filename[str(filename)] = frames

    def put_from_obj(obj: Mapping[str, Any]) -> None:
        filename = obj.get("filename") or obj.get("file") or obj.get("name")
        value = None
        for key in ("frames", "reference_frames", "ref_frames", "reference_frame_count"):
            if key in obj:
                value = obj[key]
                break
        if isinstance(filename, str) and filename:
            put(obj.get("language") if isinstance(obj.get("language"), str) else None, filename, value)
        elif value is not None:
            nonlocal_skipped_inc()

    def nonlocal_skipped_inc() -> None:
        nonlocal skipped
        skipped += 1

    stripped = text.strip()
    if stripped.startswith("{") and '"items"' not in stripped[:200] and "\n{" not in stripped[:200]:
        # could be a single object mapping OR one JSONL row; decide by parse shape
        try:
            data = json.loads(stripped)
        except ValueError:
            data = None
        if isinstance(data, dict) and ("references" in data or "items" in data):
            mapping = data.get("references") or data.get("items")
            if isinstance(mapping, dict):
                for key, value in mapping.items():
                    if "|" in str(key):
                        lang, fn = str(key).split("|", 1)
                        put(lang, fn, value)
                    else:
                        put(None, str(key), value)
            elif isinstance(mapping, list):
                for obj in mapping:
                    if isinstance(obj, Mapping):
                        put_from_obj(obj)
                    else:
                        nonlocal_skipped_inc()
            else:
                raise StressError(f"{path}: 'references'/'items' must be an object or list")
        elif isinstance(data, dict) and any(k in data for k in ("filename", "file", "name")):
            put_from_obj(data)
        elif isinstance(data, dict):
            for key, value in data.items():
                if "|" in str(key):
                    lang, fn = str(key).split("|", 1)
                    put(lang, fn, value)
                elif isinstance(value, Mapping):
                    put_from_obj(value)
                else:
                    put(None, str(key), value)
        else:
            raise StressError(f"{path}: unrecognised reference-frames JSON shape")
    elif stripped.startswith("["):
        data = json.loads(stripped)
        if not isinstance(data, list):
            raise StressError(f"{path}: reference-frames JSON list expected")
        for obj in data:
            if isinstance(obj, Mapping):
                put_from_obj(obj)
            else:
                nonlocal_skipped_inc()
    else:  # JSONL rows
        for line in stripped.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                nonlocal_skipped_inc()
                continue
            if isinstance(obj, Mapping):
                put_from_obj(obj)
            else:
                nonlocal_skipped_inc()
    meta = {"path": str(path), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "by_key": len(by_key), "by_filename": len(by_filename), "skipped": skipped}
    return by_key, by_filename, meta


# ---------------------------------------------------------- field resolution

def _resolve_token_sequence(item: Mapping[str, Any], fields: Sequence[str]) -> tuple[list[str] | None, str | None]:
    for key in fields:
        if key in item and item[key] is not None:
            value = item[key]
            if isinstance(value, list):
                return [str(t) for t in value], key
            if isinstance(value, str):
                return (value.split() if any(c.isspace() for c in value) else list(value)), key
            return None, key
    return None, None


def resolve_tokens(item: Mapping[str, Any]) -> tuple[list[str] | None, str | None]:
    """Recognised token sequence if a token field is present (list, or string split).

    A string containing whitespace is split on whitespace; a spaceless string is taken
    character by character (documented approximation: multi-character phones in a
    spaceless string cannot be recovered).
    """
    return _resolve_token_sequence(item, _TOKEN_FIELDS)


def resolve_ref_tokens(item: Mapping[str, Any]) -> tuple[list[str] | None, str | None]:
    """Reference token sequence if a ref field is present (same string rules as hyp)."""
    return _resolve_token_sequence(item, _REF_TOKEN_FIELDS)


def _immediate_repeats(tokens: Sequence[str]) -> int:
    return sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)


def resolve_recognised_len(item: Mapping[str, Any], tokens: list[str] | None) -> tuple[float | None, str | None]:
    if tokens is not None:
        return float(len(tokens)), "tokens"
    for key in _RECOGNISED_LEN_FIELDS:
        if key in item and item[key] is not None:
            if _is_number(item[key]) and float(item[key]) >= 0:
                return float(item[key]), key
            return None, key
    return None, None


def resolve_decomposition(item: Mapping[str, Any]) -> tuple[tuple[int, int, int] | None, str]:
    """(deletions, substitutions, insertions) if a coherent decomposition is present."""
    edits = item.get("edits")
    if isinstance(edits, Mapping):
        vals = [edits.get(k) for k in ("deletions", "substitutions", "insertions")]
        if all(_is_int(v) and v >= 0 for v in vals):
            total = edits.get("total", edits.get("edits"))
            if _is_number(total) and int(total) != sum(vals):  # type: ignore[arg-type]
                return None, "edits-object decomposition does not sum to its total"
            return tuple(vals), "edits-object"  # type: ignore[return-value]
        return None, "edits object without a complete decomposition"
    for triple in _DECOMP_TRIPLES:
        if all(k in item for k in triple):
            vals = [item[k] for k in triple]
            if not all(_is_int(v) and v >= 0 for v in vals):
                return None, f"decomposition fields {triple} are not non-negative integers"
            if _is_number(edits) and int(edits) != sum(vals):  # type: ignore[arg-type]
                return None, "decomposition does not sum to edits"
            return tuple(vals), "+".join(triple)  # type: ignore[return-value]
    return None, "no edit decomposition fields in item"


def resolve_frames(item: Mapping[str, Any]) -> float | None:
    for key in _FRAMES_FIELDS:
        if key in item and item[key] is not None:
            if _is_number(item[key]) and float(item[key]) >= 0:
                return float(item[key])
            return None
    return None


def resolve_reference(item: Mapping[str, Any],
                      by_key: Mapping[tuple[str, str], float] | None,
                      by_filename: Mapping[str, float] | None) -> float | None:
    for key in _REFERENCE_FRAME_FIELDS:
        if key in item and item[key] is not None:
            if _is_number(item[key]) and float(item[key]) > 0:
                return float(item[key])
            return None
    filename = str(item.get("filename"))
    language = str(item.get("language"))
    if by_key and (language, filename) in by_key:
        return float(by_key[(language, filename)])
    if by_filename and filename in by_filename:
        return float(by_filename[filename])
    return None


def _consumed_fields(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Which optional fields the given items actually carry (reported, never assumed)."""
    present = {
        "tokens": sorted({k for i in items for k in _TOKEN_FIELDS if k in i and i[k] is not None}),
        "ref_tokens": sorted({k for i in items for k in _REF_TOKEN_FIELDS if k in i and i[k] is not None}),
        "recognised_len": sorted({k for i in items for k in _RECOGNISED_LEN_FIELDS if k in i and i[k] is not None}),
        "decomposition": sorted({k for i in items for k in
                                 ("deletions", "substitutions", "insertions",
                                  "n_deletions", "n_substitutions", "n_insertions") if k in i}),
        "edits_object": any(isinstance(i.get("edits"), Mapping) for i in items),
        "frames": sorted({k for i in items for k in _FRAMES_FIELDS if k in i and i[k] is not None}),
        "per_item_reference_frames": sorted({k for i in items for k in _REFERENCE_FRAME_FIELDS
                                             if k in i and i[k] is not None}),
    }
    return present


# ---------------------------------------------------------------- classification

def classify_item(item: Mapping[str, Any], *, by_key: Mapping[tuple[str, str], float] | None = None,
                  by_filename: Mapping[str, float] | None = None,
                  repeat_threshold: int = DEFAULT_REPEAT_THRESHOLD,
                  truncation_threshold: float = DEFAULT_TRUNCATION_THRESHOLD,
                  drift_threshold: float = DEFAULT_DRIFT_THRESHOLD,
                  ) -> dict[str, Any]:
    """All eight categories for one item: {category: {verdict, reason, ...evidence}}."""
    if repeat_threshold < 0:
        raise StressError("repeat_threshold must be >= 0")
    if not 0.0 <= truncation_threshold <= 1.0:
        raise StressError("truncation_threshold must lie in [0, 1]")
    if drift_threshold < 0:
        raise StressError("drift_threshold must be >= 0")

    out: dict[str, Any] = {}

    # cap_hit
    cap = item.get("hit_max_frames")
    if isinstance(cap, bool):
        out["cap_hit"] = _verdict(FAIL if cap else PASS,
                                  "hit_max_frames is true" if cap else "stopped before the frame cap",
                                  hit_max_frames=cap)
        at_cap: bool | None = cap
    else:
        out["cap_hit"] = _verdict(ABSTAIN, "hit_max_frames missing or not a boolean")
        at_cap = None

    # premature_stop_proxy (NOT cap-based) / missing_stop / budget_truncation_suspect
    # (all three need an edits decomposition; see the docstring truth table)
    decomp, decomp_how = resolve_decomposition(item)
    if at_cap is None:
        cap_reason = "cap status undecidable (see cap_hit)"
        out["premature_stop_proxy"] = _verdict(ABSTAIN, cap_reason)
        out["missing_stop"] = _verdict(ABSTAIN, cap_reason)
        out["budget_truncation_suspect"] = _verdict(ABSTAIN, cap_reason)
    elif decomp is None:
        no_decomp = f"decomposition undecidable: {decomp_how}"
        if at_cap:
            # ran to the budget: premature stop is excluded by definition, but the
            # clean-cap vs budget-truncation split needs the decomposition
            out["premature_stop_proxy"] = _verdict(
                PASS, "at the frame cap: premature stop excluded by definition")
            out["missing_stop"] = _verdict(ABSTAIN, f"at cap but {no_decomp}")
            out["budget_truncation_suspect"] = _verdict(ABSTAIN, f"at cap but {no_decomp}")
        else:
            out["premature_stop_proxy"] = _verdict(ABSTAIN, f"not at cap but {no_decomp}")
            out["missing_stop"] = _verdict(PASS, "not at the frame cap (vacuously not flagged)")
            out["budget_truncation_suspect"] = _verdict(PASS, "not at the frame cap (vacuously not flagged)")
    else:
        deletions, substitutions, insertions = decomp
        dominates = deletions > substitutions + insertions
        evidence = {"deletions": deletions, "substitutions": substitutions,
                    "insertions": insertions, "decomposition_source": decomp_how,
                    "deletions_dominate": bool(dominates)}
        if not at_cap:
            out["premature_stop_proxy"] = _verdict(
                FAIL if dominates else PASS,
                "stopped before the cap with deletions dominating (premature-stop pattern)"
                if dominates else
                "stopped before the cap without deletions dominating", **evidence)
            out["missing_stop"] = _verdict(PASS, "not at the frame cap (vacuously not flagged)", **evidence)
            out["budget_truncation_suspect"] = _verdict(PASS, "not at the frame cap (vacuously not flagged)", **evidence)
        elif dominates:
            out["premature_stop_proxy"] = _verdict(
                PASS, "at the frame cap: premature stop excluded by definition", **evidence)
            out["missing_stop"] = _verdict(
                PASS, "deletions dominate at the cap (high-deletion cap, not a clean missing stop)",
                **evidence)
            out["budget_truncation_suspect"] = _verdict(
                FAIL, "capped with deletions dominating (budget-truncation pattern)", **evidence)
        else:
            out["premature_stop_proxy"] = _verdict(
                PASS, "at the frame cap: premature stop excluded by definition", **evidence)
            out["missing_stop"] = _verdict(
                FAIL, "capped without a tail-deletion pattern (clean-cap / missing-stop pattern)",
                **evidence)
            out["budget_truncation_suspect"] = _verdict(
                PASS, "deletions do not dominate at the cap (not a budget-truncation pattern)",
                **evidence)

    # truncation + repetition (token/length-dependent)
    tokens, token_field = resolve_tokens(item)
    recognised_len, rec_len_how = resolve_recognised_len(item, tokens)
    ref_len = item.get("ref_len")
    if recognised_len is None:
        out["truncation"] = _verdict(ABSTAIN, "no recognised tokens or recognised length in item")
    elif not (_is_number(ref_len) and float(ref_len) > 0):
        out["truncation"] = _verdict(ABSTAIN, "ref_len missing or not positive", recognised_len=recognised_len)
    else:
        deficit_share = (float(ref_len) - recognised_len) / float(ref_len)
        out["truncation"] = _verdict(
            FAIL if deficit_share >= truncation_threshold else PASS,
            f"length deficit share {deficit_share:.4f} "
            + (f">= threshold {truncation_threshold}" if deficit_share >= truncation_threshold
               else f"< threshold {truncation_threshold}"),
            ref_len=float(ref_len), recognised_len=recognised_len,
            deficit_share=round(deficit_share, 6), recognised_len_source=rec_len_how)

    if tokens is None:
        out["repetition"] = _verdict(ABSTAIN, "no recognised token sequence in item")
    else:
        hyp_repeats = _immediate_repeats(tokens)
        ref_tokens, ref_field = resolve_ref_tokens(item)
        if ref_tokens is not None:
            ref_repeats = _immediate_repeats(ref_tokens)
            excess = hyp_repeats - ref_repeats
            scored, mode = excess, "excess_over_ref"
            evidence = {"mode": mode, "hyp_repeats": hyp_repeats, "ref_repeats": ref_repeats,
                        "excess_repeats": excess, "immediate_repeats": hyp_repeats,
                        "token_field": token_field, "ref_field": ref_field}
            reason = (f"excess repeats {excess} (hyp {hyp_repeats} - ref {ref_repeats}) "
                      + (f"> threshold {repeat_threshold}" if excess > repeat_threshold
                         else f"<= threshold {repeat_threshold}"))
        else:
            scored, mode = hyp_repeats, "absolute_ref_unavailable"
            evidence = {"mode": mode, "hyp_repeats": hyp_repeats,
                        "immediate_repeats": hyp_repeats, "token_field": token_field}
            reason = (f"{hyp_repeats} immediate-repeat position(s), absolute fallback "
                      f"(no ref tokens) "
                      + (f"> threshold {repeat_threshold}" if hyp_repeats > repeat_threshold
                         else f"<= threshold {repeat_threshold}"))
        out["repetition"] = _verdict(FAIL if scored > repeat_threshold else PASS, reason, **evidence)

    # duration_drift (reference-frames-dependent)
    frames = resolve_frames(item)
    reference = resolve_reference(item, by_key, by_filename)
    if reference is None:
        out["duration_drift"] = _verdict(
            ABSTAIN, "no reference frame count for this item "
                     "(per-item field absent and no --reference-frames match)")
    elif frames is None:
        out["duration_drift"] = _verdict(ABSTAIN, "no generated frames count in item", reference_frames=reference)
    else:
        drift_share = (frames - reference) / reference
        out["duration_drift"] = _verdict(
            FAIL if abs(drift_share) > drift_threshold else PASS,
            f"|drift| share {abs(drift_share):.4f} "
            + (f"> threshold {drift_threshold}" if abs(drift_share) > drift_threshold
               else f"<= threshold {drift_threshold}"),
            frames=frames, reference_frames=reference, drift_share=round(drift_share, 6))

    out["silent_tail"] = _verdict(ABSTAIN, _TAIL_REASON)
    out["spoken_tail"] = _verdict(ABSTAIN, _TAIL_REASON)
    return out


def classify_items(items: Sequence[Mapping[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
    """Per-item records {language, filename, seed, condition, verdicts, evidence}."""
    records = []
    for item in items:
        verdicts = classify_item(item, **kwargs)
        tokens, _tf = resolve_tokens(item)
        recognised_len, _rl = resolve_recognised_len(item, tokens)
        decomp, _dh = resolve_decomposition(item)
        evidence: dict[str, Any] = {}
        for key in ("hit_max_frames", "edits", "ref_len", "frames", "condition"):
            if key in item:
                evidence[key] = item[key]
        if recognised_len is not None:
            evidence["recognised_len"] = recognised_len
        if decomp is not None:
            evidence["deletions"], evidence["substitutions"], evidence["insertions"] = decomp
        records.append({
            "language": str(item.get("language")),
            "filename": str(item.get("filename")),
            "seed": item.get("seed"),
            "condition": item.get("condition"),
            "verdicts": verdicts,
            "evidence": evidence,
        })
    records.sort(key=lambda r: (r["language"], r["filename"], str(r["seed"])))
    return records


# ------------------------------------------------------------------ aggregation

def aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-language + ALL counts/shares; shares use decided (PASS+FAIL) denominators."""

    def summarise(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        cats: dict[str, Any] = {}
        for category in CATEGORIES:
            counts: Counter = Counter()
            for r in subset:
                v = (r.get("verdicts") or {}).get(category, {}).get("verdict", ABSTAIN)
                counts[v if v in (PASS, FAIL, ABSTAIN) else ABSTAIN] += 1
            decided = counts[PASS] + counts[FAIL]
            cats[category] = {
                "pass": int(counts[PASS]),
                "fail": int(counts[FAIL]),
                "abstain": int(counts[ABSTAIN]),
                "decided": int(decided),
                "share_fail": (counts[FAIL] / decided) if decided else None,
            }
        return {"items": len(subset), "categories": cats}

    by_language: dict[str, Any] = {}
    for lang in sorted({str(r.get("language")) for r in records}):
        by_language[lang] = summarise([r for r in records if str(r.get("language")) == lang])
    return {"by_language": by_language, "ALL": summarise(list(records))}


# ------------------------------------------------------------------- comparison

def _paired_keys(path: str | Path, condition: str | None) -> tuple[set[tuple[str, str, str]], str]:
    """Common-sample keys via paired_recognition.items_of by path when importable."""
    try:
        items_of = _load_paired_items_of(Path(path))
        got = items_of(str(path), condition)
        return set(got), "paired_recognition.items_of (imported by file path)"
    except SystemExit as exc:  # items_of fails closed with SystemExit; fall back locally
        return _local_keys(path, condition), f"local key semantics (paired_recognition.items_of refused: {exc})"
    except Exception as exc:
        return _local_keys(path, condition), f"local key semantics (paired_recognition unavailable: {exc})"


def _local_keys(path: str | Path, condition: str | None) -> set[tuple[str, str, str]]:
    items, _meta = load_recognition(path, condition=condition)
    return {item_key(i) for i in items}


def compare_readouts(spec_a: tuple[str, str | Path], spec_b: tuple[str, str | Path], *,
                     condition: str | None = None, **classify_kwargs: Any) -> dict[str, Any]:
    """Common-sample category counts for two arms + missing keys on each side."""
    keys_a, source_a = _paired_keys(spec_a[1], condition)
    keys_b, source_b = _paired_keys(spec_b[1], condition)
    common = keys_a & keys_b
    items_a, meta_a = load_recognition(spec_a[1], condition=condition)
    items_b, meta_b = load_recognition(spec_b[1], condition=condition)
    recs_a = classify_items([i for i in items_a if item_key(i) in common], **classify_kwargs)
    recs_b = classify_items([i for i in items_b if item_key(i) in common], **classify_kwargs)
    agg_a, agg_b = aggregate(recs_a), aggregate(recs_b)

    def missing(keys: set[tuple[str, str, str]], other: set[tuple[str, str, str]]) -> dict[str, Any]:
        only = sorted(keys - other)
        per_lang: Counter = Counter(k[0] for k in only)
        return {"count": len(only), "keys": [list(k) for k in only],
                "by_language": {lang: int(per_lang[lang]) for lang in sorted(per_lang)}}

    langs = sorted({k[0] for k in common} |
                   {lang for lang in agg_a["by_language"]} |
                   {lang for lang in agg_b["by_language"]})
    return {
        "a": {"name": spec_a[0], **meta_a},
        "b": {"name": spec_b[0], **meta_b},
        "pairing_keys_source": {"a": source_a, "b": source_b},
        "common_items": len(common),
        "missing": {"only_a": missing(keys_a, keys_b), "only_b": missing(keys_b, keys_a)},
        "fields_present": {"a": _consumed_fields(items_a), "b": _consumed_fields(items_b)},
        "common_sample": {
            "languages": langs,
            "a": agg_a,
            "b": agg_b,
        },
    }


# ------------------------------------------------------------------------- build

def _thresholds(repeat_threshold: int, truncation_threshold: float, drift_threshold: float) -> dict[str, Any]:
    return {"repeat_threshold": repeat_threshold,
            "truncation_threshold": truncation_threshold,
            "drift_threshold": drift_threshold}


def build_single(path: str | Path, *, condition: str | None = None,
                 reference_frames: str | Path | None = None,
                 repeat_threshold: int = DEFAULT_REPEAT_THRESHOLD,
                 truncation_threshold: float = DEFAULT_TRUNCATION_THRESHOLD,
                 drift_threshold: float = DEFAULT_DRIFT_THRESHOLD) -> dict[str, Any]:
    items, meta = load_recognition(path, condition=condition)
    by_key = by_filename = None
    ref_meta = None
    if reference_frames is not None:
        by_key, by_filename, ref_meta = load_reference_frames(reference_frames)
    records = classify_items(items, by_key=by_key, by_filename=by_filename,
                             repeat_threshold=repeat_threshold,
                             truncation_threshold=truncation_threshold,
                             drift_threshold=drift_threshold)
    return {
        "schema": SCHEMA,
        "mode": "single",
        "thresholds": _thresholds(repeat_threshold, truncation_threshold, drift_threshold),
        "input": meta,
        "reference_frames_file": ref_meta,
        "fields_present": _consumed_fields(items),
        "categories": list(CATEGORIES),
        "aggregate": aggregate(records),
        "items": records,
        "notes": [
            "shares use decided (PASS+FAIL) denominators; abstentions are reported, not dropped",
            "silent_tail/spoken_tail always abstain here (audio measures required)",
            "inferential pairing lives in experiments/nc1/paired_recognition.py (STIT paired)",
        ],
    }


def _parse_compare(spec: str) -> tuple[str, str | Path, str | Path]:
    """NAME=A.json:B.json (paired_recognition convention), or A.json:B.json auto-named."""
    if "=" in spec:
        name, files = spec.split("=", 1)
        if not name:
            raise StressError(f"--compare name empty in {spec!r}")
    else:
        files = spec
        name = "compare"
    if ":" not in files:
        raise StressError(f"--compare must look like NAME=A.json:B.json: {spec!r}")
    a, b = files.split(":", 1)
    if not a or not b:
        raise StressError(f"--compare needs two files: {spec!r}")
    return name, a, b


def _write_out(path: Path, payload: Mapping[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(body)
    import os
    os.replace(tmp, path)


# -------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recognition", nargs="?", type=Path,
                        help="recognition.json (single-arm mode)")
    parser.add_argument("--compare", action="append", default=[], metavar="NAME=A.json:B.json",
                        help="paired common-sample comparison (repeatable)")
    parser.add_argument("--condition", default=None,
                        help="single recognition condition (required for multi-condition readouts)")
    parser.add_argument("--reference-frames", type=Path, default=None,
                        help="per-item reference frame counts (JSON object/list or JSONL)")
    parser.add_argument("--repeat-threshold", type=int, default=DEFAULT_REPEAT_THRESHOLD,
                        help=f"excess immediate repeats (hyp - ref where ref tokens exist, else absolute) strictly above this fail repetition (default: {DEFAULT_REPEAT_THRESHOLD})")
    parser.add_argument("--truncation-threshold", type=float, default=DEFAULT_TRUNCATION_THRESHOLD,
                        help=f"length-deficit share at/above this fails truncation (default: {DEFAULT_TRUNCATION_THRESHOLD})")
    parser.add_argument("--drift-threshold", type=float, default=DEFAULT_DRIFT_THRESHOLD,
                        help=f"|frame drift| share strictly above this fails duration_drift (default: {DEFAULT_DRIFT_THRESHOLD})")
    parser.add_argument("--out", type=Path, default=None, help="output JSON (stdout if omitted; refuses overwrite)")
    args = parser.parse_args(argv)

    if args.compare and args.recognition is not None:
        parser.error("give either a recognition file or --compare, not both")
    if not args.compare and args.recognition is None:
        parser.error("give a recognition.json or --compare NAME=A.json:B.json")
    if args.out is not None and args.out.exists():
        print(f"{args.out} exists", file=sys.stderr)
        return 6

    try:
        by_key = by_filename = None
        ref_meta = None
        if args.reference_frames is not None:
            by_key, by_filename, ref_meta = load_reference_frames(args.reference_frames)
        classify_kwargs = dict(by_key=by_key, by_filename=by_filename,
                               repeat_threshold=args.repeat_threshold,
                               truncation_threshold=args.truncation_threshold,
                               drift_threshold=args.drift_threshold)
        if args.compare:
            comparisons: dict[str, Any] = {}
            for spec in args.compare:
                name, a, b = _parse_compare(spec)
                if name in comparisons:
                    raise StressError(f"compare name {name!r} given twice")
                comparisons[name] = compare_readouts((name + "_a", a), (name + "_b", b),
                                                     condition=args.condition, **classify_kwargs)
            result: dict[str, Any] = {
                "schema": SCHEMA,
                "mode": "compare",
                "thresholds": _thresholds(args.repeat_threshold, args.truncation_threshold,
                                          args.drift_threshold),
                "reference_frames_file": ref_meta,
                "categories": list(CATEGORIES),
                "comparisons": comparisons,
                "notes": [
                    "counts/shares are on the common (language, filename, seed) sample only",
                    "inferential pairing (intervals, sign tests) lives in "
                    "experiments/nc1/paired_recognition.py over STIT paired; not recomputed here",
                    "silent_tail/spoken_tail always abstain here (audio measures required)",
                ],
            }
            # pre-flight classify to surface threshold validation errors before writing
            classify_item({"language": "x", "filename": "y", "seed": 0, "hit_max_frames": False},
                          **classify_kwargs)
        else:
            result = build_single(args.recognition, condition=args.condition,
                                  reference_frames=args.reference_frames,
                                  repeat_threshold=args.repeat_threshold,
                                  truncation_threshold=args.truncation_threshold,
                                  drift_threshold=args.drift_threshold)
    except StressError as exc:
        print(f"eos_temporal_stress: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"eos_temporal_stress: {exc}", file=sys.stderr)
        return 2

    if args.out is not None:
        _write_out(args.out, result)
    else:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

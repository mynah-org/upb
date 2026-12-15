#!/usr/bin/env python3
"""Per-pool reproducible phonetic dataset card (JSON + CSV + Markdown).

Pure-Python CPU tool (stdlib only, plus the sibling ``phonetic_coverage``
tool imported by file path via importlib; that tool in turn uses
``upbn.phonetics_v2`` / ``upbn.schema_v3`` -- no torch at import).

Given one pool manifest JSONL (rows with ``ipa`` and ``language``; optional
``speaker``, ``duration``, ``text``/``transcript``, ``filename``/``audio`` --
the latter two are not interpreted) and optionally a base pool manifest, it
emits a deterministic dataset card:

* provenance (CLI strings recorded verbatim, never invented; missing fields
  are ``null`` and listed under ``missing``);
* size/quality: rows used/skipped (coverage-tool conventions), duration
  total/mean/median when valid durations exist, speaker counts/shares and
  effective speaker counts, text repetition, duplicate-IPA ratio;
* phonetic inventory: segments / modifier hosts / combos reused from
  ``phonetic_coverage.analyze_pool``, plus biphone/triphone segment-context
  counts (stress-stripped, within-word), the modifier host table, single-host
  traits (a modifier on exactly one host) and traits absent vs a base pool;
* gap vs base: new segments, new (base, modifier) combos, new modifier
  hosts, lost segments (in base, absent here) -- sorted lists with counts;
* an *expected-exposure estimate* (only when steps/batch/donor-share are all
  supplied): ``steps * batch_size * donor_share * (token_count/total_tokens)``.

Coverage layers (kept apart in the schema under ``coverage_layers`` and in
the Markdown prose):

1. ``theoretical`` -- segments/modifiers the segmenter front-end can
   represent in principle (its vocabulary tables). This is NOT a
   per-language phonological inventory (no PHOIBLE-style inventory is
   supplied to this tool) and says nothing about any particular pool.
2. ``annotated`` -- labelled dataset coverage: what is actually annotated
   on the used rows of this pool. This is the layer measured from the
   manifest.
3. ``expected_exposure`` -- EXPECTED exposure under uniform token sampling
   for a hypothetical run with the given steps/batch/donor-share (see
   ``expected_exposure`` caveats). Distinct from annotated coverage:
   a segment can be annotated yet receive ~zero expected exposure, and
   vice versa this estimate asserts nothing was actually sampled.
4. ``demonstrated_competence`` -- NOT measured by this tool (``null``
   counts). Competence requires calibrated acoustic/generation evaluation
   of a trained model; presence in a dataset card never implies it.

Definitions reused from ``phonetic_coverage``: stress-stripped segment keys,
base segments (tie-joined multi-base tokens are one base), modifier names
from spacing/combining markers (stress/tone excluded), duration read only
as a non-bool finite >= 0 number under ``duration``, speaker as a non-empty
string (ints stringified), blank lines ignored, bad rows skipped with
reason codes, and a row usable only if some token parses to a base or an
unknown symbol.

Definitions added here:

* Biphones/triphones: adjacent stress-stripped segment keys WITHIN a word
  (never across a word boundary). The sequence per word keeps tokens whose
  segment key is non-empty and that parse to a base or an unknown symbol
  (pure punctuation tokens are excluded from context sequences, though
  they remain in the coverage segment inventory).
* Speaker shares: a speaker's share of segmented tokens on used rows that
  carry a speaker (the primary ``effective_speaker_count`` =
  exp(Shannon entropy over speaker token shares)); the row-based analogue
  is emitted alongside (``effective_speaker_count_by_rows``). Rows without
  a speaker are excluded from the shares and counted separately.
* Text repetition: over used rows, first usable string among ``text`` then
  ``transcript``, normalized by case-folding and collapsing whitespace.
* Duplicate IPA: exact raw ``ipa`` strings over used rows (stress variants
  are distinct strings here, unlike the stress-stripped segment inventory).

CLI:
  ``dataset_profile.py POOL [--base BASE] [provenance flags]
  [--exposure-steps N --batch-size B --donor-share S]
  [--out-json F] [--out-csv F] [--out-md F]``
With no ``--out-json`` the JSON card is printed to stdout. All output is
deterministic (sorted keys/lists, fixed orderings).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

SCHEMA = "upb-dataset-profile/1"
TOP_NGRAM_N = 20
TOP_LIST_N = 5
EXPECTED_EXPOSURE_LABEL = "EXPECTED exposure under uniform sampling"
EXPECTED_EXPOSURE_CAVEAT = (
    "EXPECTED exposure under uniform sampling only "
    "(steps * batch_size * donor_share * token_count/total_tokens). "
    "The real sampler may sample rows rather than tokens and may apply "
    "caching, cropping, replay mixing, prompt choices or length weighting, "
    "so realized exposures can differ substantially. This estimate is a "
    "distinct layer from annotated coverage in the manifest and is not "
    "demonstrated competence."
)
PROVENANCE_FIELDS = ("source_name", "url", "revision", "licence", "split", "g2p", "transforms")
EXPOSURE_PARAMETER_FIELDS = ("steps", "batch_size", "donor_share")
CSV_FIELDNAMES = ["kind", "name", "pool_count", "base_count", "new"]


def _load_phonetic_coverage():
    """Import the sibling phonetic_coverage.py by file path via importlib."""
    path = Path(__file__).resolve().parent / "phonetic_coverage.py"
    if not path.is_file():
        raise RuntimeError(f"phonetic_coverage.py not found at {path}")
    spec = importlib.util.spec_from_file_location(
        "upb_phonetic_coverage_for_dataset_profile", str(path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot build an import spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


pc = _load_phonetic_coverage()


def _round6(value: float) -> float:
    return round(float(value), 6)


# --------------------------------------------------------------------- provenance

def provenance_block(provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the provenance block from optional verbatim strings.

    Known fields are ``PROVENANCE_FIELDS`` (hyphenated keys accepted).
    A field absent or ``None`` is emitted as ``null`` and listed, sorted,
    under ``missing``. Present string values are recorded verbatim (no
    stripping, no invention). Unknown keys or non-string values raise.
    """
    data: dict[str, Any] = {}
    if provenance is not None:
        if not isinstance(provenance, Mapping):
            raise TypeError("provenance must be a mapping or None")
        for key, value in provenance.items():
            field = str(key).replace("-", "_")
            if field not in PROVENANCE_FIELDS:
                raise ValueError(
                    f"unknown provenance field {key!r}; expected one of {list(PROVENANCE_FIELDS)}"
                )
            data[field] = value
    out: dict[str, Any] = {}
    missing: list[str] = []
    for field in PROVENANCE_FIELDS:
        value = data.get(field)
        if value is None:
            out[field] = None
            missing.append(field)
        elif isinstance(value, str):
            out[field] = value
        else:
            raise ValueError(f"provenance field {field!r} must be a string or None")
    out["missing"] = sorted(missing)
    return out


# --------------------------------------------------------------------- text / speakers (pure)

def normalize_text(value: Any) -> str:
    """Normalize a text/transcript value: case-fold, collapse whitespace.

    Non-strings and empty results normalize to ``""`` (no usable text).
    """
    if not isinstance(value, str):
        return ""
    return " ".join(value.casefold().split())


def shannon_entropy(counts: Mapping[str, int]) -> float | None:
    """Shannon entropy (natural log) of the shares of ``counts``.

    Zero counts are ignored. Returns ``None`` when the total is 0.
    """
    total = 0
    for value in counts.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("counts must be numeric")
        if value < 0 or not math.isfinite(value):
            raise ValueError("counts must be finite and >= 0")
        total += value
    if total <= 0:
        return None
    entropy = 0.0
    for value in counts.values():
        if value > 0:
            share = value / total
            entropy -= share * math.log(share)
    return entropy


def effective_count(counts: Mapping[str, int]) -> float | None:
    """Effective number = exp(Shannon entropy over the shares of ``counts``)."""
    entropy = shannon_entropy(counts)
    return None if entropy is None else math.exp(entropy)


# Discoverable alias: the speaker use of effective_count.
effective_speaker_count = effective_count
speaker_entropy = shannon_entropy


def _top5_share(counts: Mapping[str, int]) -> float | None:
    total = sum(counts.values())
    if total <= 0:
        return None
    top = sorted(counts.values(), reverse=True)[:5]
    return _round6(sum(top) / total)


def _top_speakers(counts: Mapping[str, int], value_name: str, share_name: str) -> list[dict[str, Any]]:
    total = sum(counts.values())
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_LIST_N]
    return [
        {
            "speaker": name,
            value_name: int(count),
            share_name: (_round6(count / total) if total > 0 else None),
        }
        for name, count in ordered
    ]


def _speaker_metrics(
    row_counts: Counter,
    token_counts: Counter,
    rows_without_speaker: int,
) -> dict[str, Any]:
    rows_sorted = {k: int(row_counts[k]) for k in sorted(row_counts)}
    tokens_sorted = {k: int(token_counts[k]) for k in sorted(token_counts)}
    entropy_tokens = shannon_entropy(tokens_sorted)
    entropy_rows = shannon_entropy(rows_sorted)
    return {
        "speaker_count": len(tokens_sorted),
        "rows_with_speaker": int(sum(rows_sorted.values())),
        "rows_without_speaker": int(rows_without_speaker),
        "speaker_row_counts": rows_sorted,
        "speaker_token_counts": tokens_sorted,
        "shannon_entropy": (_round6(entropy_tokens) if entropy_tokens is not None else None),
        "shannon_entropy_by_tokens": (
            _round6(entropy_tokens) if entropy_tokens is not None else None
        ),
        "shannon_entropy_by_rows": (_round6(entropy_rows) if entropy_rows is not None else None),
        "effective_speaker_count": (
            _round6(math.exp(entropy_tokens)) if entropy_tokens is not None else None
        ),
        "effective_speaker_count_by_tokens": (
            _round6(math.exp(entropy_tokens)) if entropy_tokens is not None else None
        ),
        "effective_speaker_count_by_rows": (
            _round6(math.exp(entropy_rows)) if entropy_rows is not None else None
        ),
        "top5_speaker_share": _top5_share(tokens_sorted),
        "top5_speaker_token_share": _top5_share(tokens_sorted),
        "top5_speaker_row_share": _top5_share(rows_sorted),
        "top_speakers_by_tokens": _top_speakers(tokens_sorted, "token_count", "token_share"),
        "top_speakers_by_rows": _top_speakers(rows_sorted, "row_count", "row_share"),
    }


# --------------------------------------------------------------------- segment context (pure)

def _sequences_from_tokens(tokens: Iterable[Any]) -> list[list[str]]:
    sequences: list[list[str]] = []
    current: list[str] = []
    for tok in tokens:
        if tok.word_initial and current:
            sequences.append(current)
            current = []
        part = pc.decompose_segment(tok.text)
        if part.segment_key and (part.base_key is not None or part.unknown):
            current.append(part.segment_key)
    if current:
        sequences.append(current)
    return [seq for seq in sequences if seq]


def _segment_sequences_and_token_count(ipa: str) -> tuple[list[list[str]], int]:
    tokens = pc.v2.segment_utterance(ipa, pc.SEGMENTER_CONFIG)
    return _sequences_from_tokens(tokens), len(tokens)


def segment_sequences_for_ipa(ipa: str) -> list[list[str]]:
    """Per-word stress-stripped segment sequences for one IPA string.

    One sequence per word; adjacent segments form biphones/triphones only
    within a word. Pure punctuation tokens are excluded (see module doc).
    """
    if not isinstance(ipa, str):
        raise TypeError("ipa must be a string")
    sequences, _count = _segment_sequences_and_token_count(ipa)
    return sequences


def ngram_counts(sequences: Iterable[Iterable[str]], n: int) -> Counter:
    """Count adjacent n-grams (tuples) within each sequence."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive int")
    counter: Counter = Counter()
    for seq in sequences:
        items = list(seq)
        for i in range(len(items) - n + 1):
            counter[tuple(items[i : i + n])] += 1
    return counter


def biphone_counts(sequences: Iterable[Iterable[str]]) -> Counter:
    return ngram_counts(sequences, 2)


def triphone_counts(sequences: Iterable[Iterable[str]]) -> Counter:
    return ngram_counts(sequences, 3)


def _ngram_display(ngram: tuple[str, ...]) -> str:
    # Segments never contain whitespace (tokens come from a whitespace split),
    # so a space-join is an unambiguous display/key form.
    return " ".join(ngram)


def summarize_ngrams(counter: Mapping[tuple[str, ...], int], top_n: int = TOP_NGRAM_N) -> dict[str, Any]:
    """Deterministic summary: distinct/total counts, counts map, top list."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise ValueError("top_n must be a non-negative int")
    ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "distinct_count": len(counter),
        "total_count": int(sum(counter.values())),
        "counts": {_ngram_display(k): int(counter[k]) for k in sorted(counter)},
        "top": [
            {"segments": list(ngram), "ngram": _ngram_display(ngram), "count": int(count)}
            for ngram, count in ordered[:top_n]
        ],
    }


# --------------------------------------------------------------------- exposure (pure)

def _validate_exposure_numbers(steps: Any, batch_size: Any, donor_share: Any) -> None:
    for name, value in (("steps", steps), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an int")
        if value < 0:
            raise ValueError(f"{name} must be >= 0")
    if isinstance(donor_share, bool) or not isinstance(donor_share, (int, float)):
        raise ValueError("donor_share must be a number in [0, 1]")
    if not math.isfinite(float(donor_share)) or not (0.0 <= float(donor_share) <= 1.0):
        raise ValueError("donor_share must be a number in [0, 1]")


def expected_exposure(
    token_count: float,
    total_tokens: float,
    *,
    steps: int,
    batch_size: int,
    donor_share: float,
) -> float:
    """EXPECTED token exposures for one item under uniform sampling.

    ``steps * batch_size * donor_share * (token_count / total_tokens)``.

    Caveats: this is an estimate layer, distinct from annotated coverage.
    It assumes uniform sampling proportional to token counts; the real
    sampler may sample rows (length-weighting exposures), and caching,
    cropping, replay mixing, prompt choices or filtering can change
    realized exposures. It is not demonstrated competence.
    """
    _validate_exposure_numbers(steps, batch_size, donor_share)
    if isinstance(token_count, bool) or not isinstance(token_count, (int, float)):
        raise ValueError("token_count must be a number >= 0")
    if isinstance(total_tokens, bool) or not isinstance(total_tokens, (int, float)):
        raise ValueError("total_tokens must be a number > 0")
    if not math.isfinite(float(token_count)) or token_count < 0:
        raise ValueError("token_count must be finite and >= 0")
    if not math.isfinite(float(total_tokens)) or total_tokens <= 0:
        raise ValueError("total_tokens must be finite and > 0")
    return float(steps) * float(batch_size) * float(donor_share) * (float(token_count) / float(total_tokens))


def expected_exposures(
    token_counts: Mapping[str, float],
    total_tokens: float | None = None,
    *,
    steps: int,
    batch_size: int,
    donor_share: float,
) -> dict[str, float]:
    """EXPECTED exposures per item; keys sorted. Total defaults to the sum."""
    _validate_exposure_numbers(steps, batch_size, donor_share)
    total = sum(token_counts.values()) if total_tokens is None else total_tokens
    return {
        name: expected_exposure(token_counts[name], total, steps=steps, batch_size=batch_size, donor_share=donor_share)
        for name in sorted(token_counts)
    }


compute_expected_exposure = expected_exposure
compute_expected_exposures = expected_exposures


def _resolve_exposure_params(
    exposure: Mapping[str, Any] | None = None,
    *,
    steps: int | None = None,
    batch_size: int | None = None,
    donor_share: float | None = None,
) -> dict[str, Any] | None:
    if exposure is not None:
        if steps is not None or batch_size is not None or donor_share is not None:
            raise ValueError("pass exposure parameters either as a mapping or as keywords, not both")
        if not isinstance(exposure, Mapping):
            raise TypeError("exposure must be a mapping or None")
        normalized: dict[str, Any] = {}
        for key, value in exposure.items():
            field = str(key).replace("-", "_")
            if field not in EXPOSURE_PARAMETER_FIELDS:
                raise ValueError(
                    f"unknown exposure parameter {key!r}; expected one of {list(EXPOSURE_PARAMETER_FIELDS)}"
                )
            normalized[field] = value
        steps = normalized.get("steps")
        batch_size = normalized.get("batch_size")
        donor_share = normalized.get("donor_share")
    given = {
        "steps": steps,
        "batch_size": batch_size,
        "donor_share": donor_share,
    }
    present = [k for k, v in given.items() if v is not None]
    if not present:
        return None
    missing = sorted(set(EXPOSURE_PARAMETER_FIELDS) - set(present))
    if missing:
        raise ValueError(
            "exposure parameters must be given together "
            f"(steps, batch_size, donor_share); missing: {missing}"
        )
    _validate_exposure_numbers(steps, batch_size, donor_share)
    return {"steps": int(steps), "batch_size": int(batch_size), "donor_share": float(donor_share)}


def _exposure_block(pool_analysis: Any, params: dict[str, Any] | None) -> dict[str, Any]:
    if params is None:
        return {
            "status": "not_computed",
            "label": EXPECTED_EXPOSURE_LABEL,
            "caveat": EXPECTED_EXPOSURE_CAVEAT,
            "parameters": None,
            "missing_parameters": sorted(EXPOSURE_PARAMETER_FIELDS),
            "denominators": {"segments": None, "base_segments": None, "combos": None},
            "segments": {},
            "base_segments": {},
            "combos": [],
        }
    pooled = pool_analysis.pooled
    seg_counts: Counter = pooled.segment_counts
    base_counts: Counter = pooled.base_segment_counts
    seg_total = int(sum(seg_counts.values()))
    base_total = int(sum(base_counts.values()))
    draws = float(params["steps"] * params["batch_size"]) * float(params["donor_share"])
    segments = (
        {
            name: _round6(expected_exposure(seg_counts[name], seg_total, **params))
            for name in sorted(seg_counts)
        }
        if seg_total > 0
        else {}
    )
    base_segments = (
        {
            name: _round6(expected_exposure(base_counts[name], base_total, **params))
            for name in sorted(base_counts)
        }
        if base_total > 0
        else {}
    )
    combos = [
        {
            "base": base,
            "modifier": modifier,
            "pool_count": int(count),
            "expected_exposure": _round6(expected_exposure(count, base_total, **params)),
        }
        for (base, modifier), count in sorted(pooled.combo_counts.items())
    ] if base_total > 0 else []
    return {
        "status": "computed",
        "label": EXPECTED_EXPOSURE_LABEL,
        "caveat": EXPECTED_EXPOSURE_CAVEAT,
        "parameters": {
            "steps": params["steps"],
            "batch_size": params["batch_size"],
            "donor_share": params["donor_share"],
            "total_expected_token_draws": _round6(draws),
        },
        "missing_parameters": [],
        "denominators": {
            "segments": seg_total,
            "base_segments": base_total,
            "combos": base_total,
        },
        "segments": segments,
        "base_segments": base_segments,
        "combos": combos,
    }


# --------------------------------------------------------------------- extra per-row pass

def _row_text(row: dict[str, Any]) -> tuple[str, str | None]:
    for field in ("text", "transcript"):
        normalized = normalize_text(row.get(field))
        if normalized:
            return normalized, field
    return "", None


def _extra_pool_pass(pool_path: Path) -> dict[str, Any]:
    """Per-row metrics the coverage summary does not retain.

    Re-walks the manifest applying the same used-row criteria as
    ``phonetic_coverage.analyze_pool`` (via its segmenter/decomposer):
    a row counts only if it parses, has string non-empty ``ipa`` and
    ``language``, segments cleanly, and has a phonetic/unknown token.
    Row accounting in the emitted card comes from ``analyze_pool``.
    """
    speaker_row_counts: Counter = Counter()
    speaker_token_counts: Counter = Counter()
    rows_without_speaker = 0
    text_counts: Counter = Counter()
    text_field_counts: Counter = Counter()
    ipa_counts: Counter = Counter()
    biphones_by_language: dict[str, Counter] = {}
    triphones_by_language: dict[str, Counter] = {}
    biphones_pooled: Counter = Counter()
    triphones_pooled: Counter = Counter()
    with pool_path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            ipa = row.get("ipa")
            if not isinstance(ipa, str) or not ipa.strip():
                continue
            language = row.get("language")
            if not isinstance(language, str) or not language.strip():
                continue
            language = language.strip()
            try:
                tokens = pc.v2.segment_utterance(ipa, pc.SEGMENTER_CONFIG)
                parts = [pc.decompose_segment(tok.text) for tok in tokens]
                sequences = _sequences_from_tokens(tokens)
                segmented_tokens = len(tokens)
            except Exception:
                continue
            if not any(p.base_key is not None or p.unknown for p in parts):
                continue
            speaker = pc._speaker_value(row)
            if speaker is not None:
                speaker_row_counts[speaker] += 1
                speaker_token_counts[speaker] += segmented_tokens
            else:
                rows_without_speaker += 1
            text, field = _row_text(row)
            if text and field is not None:
                text_counts[text] += 1
                text_field_counts[field] += 1
            ipa_counts[ipa] += 1
            lang_bi = biphones_by_language.setdefault(language, Counter())
            lang_tri = triphones_by_language.setdefault(language, Counter())
            row_bi = biphone_counts(sequences)
            row_tri = triphone_counts(sequences)
            lang_bi.update(row_bi)
            lang_tri.update(row_tri)
            biphones_pooled.update(row_bi)
            triphones_pooled.update(row_tri)
    return {
        "speaker_row_counts": speaker_row_counts,
        "speaker_token_counts": speaker_token_counts,
        "rows_without_speaker": rows_without_speaker,
        "text_counts": text_counts,
        "text_field_counts": text_field_counts,
        "ipa_counts": ipa_counts,
        "biphones_by_language": biphones_by_language,
        "triphones_by_language": triphones_by_language,
        "biphones_pooled": biphones_pooled,
        "triphones_pooled": triphones_pooled,
    }


def _text_repetition(extra: dict[str, Any]) -> dict[str, Any]:
    text_counts: Counter = extra["text_counts"]
    field_counts: Counter = extra["text_field_counts"]
    rows_with_text = int(sum(text_counts.values()))
    unique = len(text_counts)
    ordered = sorted(text_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "rows_with_text": rows_with_text,
        "rows_by_text_field": {k: int(field_counts.get(k, 0)) for k in ("text", "transcript")},
        "unique_texts": unique,
        "unique_ratio": (_round6(unique / rows_with_text) if rows_with_text > 0 else None),
        "duplicate_text_rows": rows_with_text - unique,
        "repetition_ratio": (
            _round6(1.0 - unique / rows_with_text) if rows_with_text > 0 else None
        ),
        "most_duplicated_count": int(ordered[0][1]) if ordered else 0,
        "most_duplicated_texts": [
            {"text": text, "count": int(count)} for text, count in ordered[:TOP_LIST_N]
        ],
    }


def _duplicate_ipa(extra: dict[str, Any], rows_used: int) -> dict[str, Any]:
    ipa_counts: Counter = extra["ipa_counts"]
    unique = len(ipa_counts)
    ordered = sorted(ipa_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "rows_used": int(rows_used),
        "unique_ipa_strings": unique,
        "unique_ratio": (_round6(unique / rows_used) if rows_used > 0 else None),
        "duplicate_ipa_ratio": (
            _round6(1.0 - unique / rows_used) if rows_used > 0 else None
        ),
        "duplicate_ipa_rows": int(rows_used - unique),
        "most_duplicated_ipa_count": int(ordered[0][1]) if ordered else 0,
        "most_duplicated_ipas": [
            {"ipa": ipa, "count": int(count)} for ipa, count in ordered[:TOP_LIST_N]
        ],
    }


# --------------------------------------------------------------------- summaries / gap

def _combo_key(base: str, modifier: str) -> str:
    return f"{base}|{modifier}"


def _augmented_pooled(analysis: Any) -> dict[str, Any]:
    """Coverage pooled summary plus combo/host pair counts (for CSV/exposure)."""
    pooled = dict(analysis.pooled.finalize())
    combo_counts: Counter = analysis.pooled.combo_counts
    pooled["base_modifier_combo_counts"] = {
        _combo_key(base, modifier): int(combo_counts[(base, modifier)])
        for base, modifier in sorted(combo_counts)
    }
    pair_counts = {
        f"{modifier}|{base}": int(combo_counts[(base, modifier)])
        for base, modifier in combo_counts
    }
    pooled["modifier_host_pair_counts"] = {k: pair_counts[k] for k in sorted(pair_counts)}
    return pooled


def _single_host_traits(modifier_hosts: Mapping[str, Any]) -> list[str]:
    return sorted(
        name for name, info in modifier_hosts.items() if int(info["host_count"]) == 1
    )


def _representable_modifiers() -> list[str]:
    names = set(pc.v2.SPACING_MODIFIERS.values())
    for candidate in pc.v2.COMBINING.values():
        if candidate not in pc.v3.TONE_MARKS:
            names.add(candidate)
    names.update({"click_nasal", "prenasalized", "voiced_diacritic"})
    names.difference_update({"stress_primary", "stress_secondary"})
    return sorted(names)


def _gap_vs_base(
    pool_analysis: Any,
    base_analysis: Any,
    base_path: Path,
    pool_pooled: dict[str, Any],
    base_pooled: dict[str, Any],
) -> dict[str, Any]:
    pool_bases = set(pool_analysis.pooled.base_segment_counts)
    base_bases = set(base_analysis.pooled.base_segment_counts)
    pool_combos = set(pool_analysis.pooled.combo_counts)
    base_combos = set(base_analysis.pooled.combo_counts)
    new_combos = sorted(pool_combos - base_combos)
    pool_traits = set(pool_analysis.pooled.modifier_hosts)
    base_traits = set(base_analysis.pooled.modifier_hosts)
    new_segments = sorted(pool_bases - base_bases)
    lost_segments = sorted(base_bases - pool_bases)
    traits_absent = sorted(base_traits - pool_traits)
    new_traits = sorted(pool_traits - base_traits)
    return {
        "base_pool_path": str(base_path),
        "base_pooled": base_pooled,
        "new_segments": new_segments,
        "new_base_segments": list(new_segments),
        "new_segment_count": len(new_segments),
        "new_combos": [[b, m] for b, m in new_combos],
        "new_base_modifier_combos": [[b, m] for b, m in new_combos],
        "new_combo_count": len(new_combos),
        "new_modifier_hosts": [[m, b] for b, m in sorted(new_combos, key=lambda bm: (bm[1], bm[0]))],
        "new_modifier_host_count": len(new_combos),
        "lost_segments": lost_segments,
        "lost_base_segments": list(lost_segments),
        "lost_segment_count": len(lost_segments),
        "traits_absent_vs_base_pool": traits_absent,
        "lost_traits": list(traits_absent),
        "traits_absent_count": len(traits_absent),
        "new_traits": new_traits,
        "new_trait_count": len(new_traits),
    }


def _coverage_layers(pool_summary: dict[str, Any], exposure: dict[str, Any]) -> dict[str, Any]:
    pooled = pool_summary["pooled"]
    representable_bases = sorted(pc.v2.BASES_V2)
    representable_modifiers = _representable_modifiers()
    positive = 0
    if exposure["status"] == "computed":
        positive = sum(1 for v in exposure["base_segments"].values() if v > 0)
    return {
        "theoretical": {
            "description": (
                "Theoretically representable: base segments and modifiers in the "
                "segmenter front-end vocabulary (upbn.phonetics_v2 tables). Not a "
                "per-language phonological inventory and not evidence about this pool."
            ),
            "status": "segmenter_representable_only",
            "representable_base_segment_count": len(representable_bases),
            "representable_base_segments": representable_bases,
            "representable_modifier_count": len(representable_modifiers),
            "representable_modifiers": representable_modifiers,
            "per_language_theoretical_inventory": None,
            "note": (
                "No per-language theoretical inventory was supplied to this tool; "
                "per-language theoretical coverage is therefore not measured."
            ),
        },
        "annotated": {
            "description": (
                "Annotated in this pool: labelled coverage on the used rows of "
                "this manifest (the layer measured from the IPA annotations)."
            ),
            "status": "measured_from_manifest",
            "rows_used": int(pool_summary["rows_used"]),
            "token_count": int(pooled["token_count"]),
            "segment_inventory_size": int(pooled["segment_inventory_size"]),
            "base_segment_count": int(pooled["base_segment_count"]),
            "base_modifier_combo_count": int(pooled["base_modifier_combo_count"]),
            "modifier_count": len(pooled["modifier_hosts"]),
            "languages": sorted(pool_summary["languages"]),
        },
        "expected_exposure": {
            "description": (
                "Actually-exposed estimate layer: EXPECTED exposure under uniform "
                "sampling if a run used the given steps/batch/donor-share. Distinct "
                "from annotated coverage; asserts nothing about realized sampling."
            ),
            "status": exposure["status"],
            "label": EXPECTED_EXPOSURE_LABEL,
            "total_expected_token_draws": (
                exposure["parameters"]["total_expected_token_draws"]
                if exposure["parameters"] is not None
                else None
            ),
            "base_segment_count_with_positive_expected_exposure": (
                positive if exposure["status"] == "computed" else None
            ),
            "caveat": EXPECTED_EXPOSURE_CAVEAT,
        },
        "demonstrated_competence": {
            "description": (
                "Demonstrated acoustic competence of a trained model. This dataset "
                "profiling tool does not measure it; it requires calibrated "
                "acoustic/generation evaluation."
            ),
            "status": "not_measured_by_this_tool",
            "base_segment_count": None,
            "base_modifier_combo_count": None,
        },
    }


# --------------------------------------------------------------------- profile builder

def build_profile(
    pool_path: str | Path,
    base_path: str | Path | None = None,
    *,
    provenance: Mapping[str, Any] | None = None,
    exposure: Mapping[str, Any] | None = None,
    exposure_steps: int | None = None,
    batch_size: int | None = None,
    donor_share: float | None = None,
    top_n: int = TOP_NGRAM_N,
) -> dict[str, Any]:
    """Build the full dataset-card profile dict for one pool (+ optional base).

    ``provenance`` is a mapping over ``PROVENANCE_FIELDS`` (see
    ``provenance_block``). Exposure parameters may be passed as an
    ``exposure`` mapping (``steps``/``batch_size``/``donor_share``) or as the
    three keyword arguments; all three or none. Raises ``OSError`` for a
    missing/unreadable manifest and ``ValueError`` for invalid parameters.
    """
    pool_path = Path(pool_path)
    params = _resolve_exposure_params(
        exposure, steps=exposure_steps, batch_size=batch_size, donor_share=donor_share
    )
    prov = provenance_block(provenance)
    pool_analysis = pc.analyze_pool(pool_path)
    pool_summary = pool_analysis.summary()
    base_analysis = pc.analyze_pool(Path(base_path)) if base_path is not None else None
    extra = _extra_pool_pass(pool_path)

    pool_pooled = _augmented_pooled(pool_analysis)
    languages: dict[str, Any] = {}
    for lang in sorted(pool_summary["languages"]):
        lang_summary = dict(pool_summary["languages"][lang])
        lang_summary["biphones"] = summarize_ngrams(
            extra["biphones_by_language"].get(lang, Counter()), top_n=top_n
        )
        lang_summary["triphones"] = summarize_ngrams(
            extra["triphones_by_language"].get(lang, Counter()), top_n=top_n
        )
        lang_summary["single_host_traits"] = _single_host_traits(lang_summary["modifier_hosts"])
        languages[lang] = lang_summary

    rows_by_language = {
        lang: int(pool_summary["languages"][lang]["rows"]) for lang in sorted(pool_summary["languages"])
    }
    duration = pool_summary["pooled"]["duration"]
    speakers = _speaker_metrics(
        extra["speaker_row_counts"],
        extra["speaker_token_counts"],
        int(extra["rows_without_speaker"]),
    )
    # Speaker count must agree with the coverage accumulator on used rows.
    speakers["speaker_count"] = int(pool_summary["pooled"]["speaker_count"])

    gap: dict[str, Any] | None = None
    traits_absent: list[str] | None = None
    if base_analysis is not None:
        base_pooled = _augmented_pooled(base_analysis)
        gap = _gap_vs_base(pool_analysis, base_analysis, Path(base_path), pool_pooled, base_pooled)
        traits_absent = gap["traits_absent_vs_base_pool"]

    exposure_block = _exposure_block(pool_analysis, params)

    modifier_host_table = [
        {
            "modifier": name,
            "hosts": list(info["hosts"]),
            "host_count": int(info["host_count"]),
            "tokens": int(info["tokens"]),
            "characters": list(info["characters"]),
        }
        for name, info in sorted(pool_pooled["modifier_hosts"].items())
    ]

    profile: dict[str, Any] = {
        "schema": SCHEMA,
        "pool_path": str(pool_path),
        "base_pool_path": (str(Path(base_path)) if base_path is not None else None),
        "segmenter": pc.SEGMENTER_CONFIG.to_json(),
        "provenance": prov,
        "coverage_layers": _coverage_layers(pool_summary, exposure_block),
        "size_quality": {
            "rows_total": int(pool_summary["rows_total"]),
            "rows_used": int(pool_summary["rows_used"]),
            "rows_skipped": int(pool_summary["rows_skipped"]),
            "blank_lines": int(pool_summary["blank_lines"]),
            "skipped_reasons": dict(pool_summary["skipped_reasons"]),
            "skipped_examples": list(pool_summary["skipped_examples"]),
            "languages": sorted(pool_summary["languages"]),
            "rows_by_language": rows_by_language,
            "duration": duration,
            "duration_count": int(duration["count"]) if duration is not None else 0,
            "total_duration": (duration["total"] if duration is not None else None),
            "mean_duration": (duration["mean"] if duration is not None else None),
            "median_duration": (duration["p50"] if duration is not None else None),
            "invalid_duration_rows": int(pool_summary["pooled"]["invalid_duration_rows"]),
            "speakers": speakers,
            "text_repetition": {
                **_text_repetition(extra),
                "rows_without_text": int(pool_summary["rows_used"])
                - int(sum(extra["text_counts"].values())),
            },
            "duplicate_ipa": _duplicate_ipa(extra, int(pool_summary["rows_used"])),
        },
        "phonetic_inventory": {
            "pooled": pool_pooled,
            "languages": languages,
            "biphones": summarize_ngrams(extra["biphones_pooled"], top_n=top_n),
            "triphones": summarize_ngrams(extra["triphones_pooled"], top_n=top_n),
            "modifier_host_table": modifier_host_table,
            "modifier_hosts": pool_pooled["modifier_hosts"],
            "single_host_traits": _single_host_traits(pool_pooled["modifier_hosts"]),
            "traits_present": sorted(pool_pooled["modifier_hosts"]),
            "traits_absent_vs_base_pool": traits_absent,
        },
        "gap_vs_base": gap,
        "exposure": exposure_block,
    }
    return profile


profile_pool = build_profile
profile_dataset = build_profile


# --------------------------------------------------------------------- CSV

def _count_map(pooled: dict[str, Any], kind: str) -> dict[str, int]:
    if kind == "segment":
        return {k: int(v) for k, v in pooled["segment_counts"].items()}
    if kind == "base_segment":
        return {k: int(v) for k, v in pooled["base_segment_counts"].items()}
    if kind == "combo":
        return {k: int(v) for k, v in pooled["base_modifier_combo_counts"].items()}
    if kind == "modifier":
        return {k: int(v["tokens"]) for k, v in pooled["modifier_hosts"].items()}
    if kind == "modifier_host":
        return {k: int(v) for k, v in pooled["modifier_host_pair_counts"].items()}
    raise ValueError(f"unknown kind {kind!r}")


def csv_rows(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Flat rows: kind,name,pool_count,base_count,new.

    kinds (in order): segment, base_segment, combo (``base|modifier``),
    modifier, modifier_host (``modifier|host``). Names sorted within a
    kind. With a base pool, rows cover the union of pool and base names
    (lost items appear with ``pool_count`` 0); ``new`` is ``true`` iff the
    item is present here and absent in base. Without a base pool,
    ``base_count`` and ``new`` are empty (not assessed).
    """
    pool_pooled = profile["phonetic_inventory"]["pooled"]
    gap = profile.get("gap_vs_base")
    base_pooled = gap["base_pooled"] if gap is not None else None
    rows: list[dict[str, Any]] = []
    for kind in ("segment", "base_segment", "combo", "modifier", "modifier_host"):
        pool_map = _count_map(pool_pooled, kind)
        base_map = _count_map(base_pooled, kind) if base_pooled is not None else None
        names = sorted(set(pool_map) | set(base_map)) if base_map is not None else sorted(pool_map)
        for name in names:
            pool_count = int(pool_map.get(name, 0))
            if base_map is None:
                rows.append(
                    {"kind": kind, "name": name, "pool_count": pool_count, "base_count": "", "new": ""}
                )
            else:
                base_count = int(base_map.get(name, 0))
                rows.append(
                    {
                        "kind": kind,
                        "name": name,
                        "pool_count": pool_count,
                        "base_count": base_count,
                        "new": "true" if (pool_count > 0 and base_count == 0) else "false",
                    }
                )
    return rows


def write_csv(profile: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows(profile))
    return out_path


def write_json(profile: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.write_text(
        json.dumps(profile, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


# --------------------------------------------------------------------- Markdown

def _md_cell(value: Any) -> str:
    return str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(v) for v in row) + " |")
    return lines


def _md_list_or_none(items: list[str]) -> list[str]:
    if not items:
        return ["None."]
    return [f"- `{item}`" for item in items]


def render_markdown(profile: dict[str, Any]) -> str:
    prov = profile["provenance"]
    title_source = prov.get("source_name") or Path(profile["pool_path"]).name
    sq = profile["size_quality"]
    inventory = profile["phonetic_inventory"]
    pooled = inventory["pooled"]
    exposure = profile["exposure"]
    lines: list[str] = []
    lines.append(f"# Dataset profile: {_md_cell(title_source)}")
    lines.append("")
    lines.append(
        "Phonetic dataset card for one pool manifest. Counts below separate four "
        "coverage layers (next section): what the segmenter can represent in "
        "principle, what is annotated in this pool, what a hypothetical run "
        "would be EXPECTED to expose under uniform sampling, and demonstrated "
        "competence (not measured here)."
    )
    lines.append("")

    lines.append("## Provenance")
    lines.append("")
    prov_rows = []
    for field in PROVENANCE_FIELDS:
        value = prov[field]
        prov_rows.append([field, "`null` (not provided)" if value is None else value])
    lines.extend(_md_table(["Field", "Value"], prov_rows))
    lines.append("")
    missing = prov["missing"]
    lines.append(
        "Missing provenance fields: "
        + (", ".join(f"`{f}`" for f in missing) if missing else "none")
        + "."
    )
    lines.append("")

    lines.append("## Coverage layers")
    lines.append("")
    layers = profile["coverage_layers"]
    theo = layers["theoretical"]
    lines.append("### 1. Theoretically representable")
    lines.append("")
    lines.append(
        f"The segmenter front-end can represent {theo['representable_base_segment_count']} "
        f"base segments and {theo['representable_modifier_count']} modifiers "
        "(its vocabulary tables). This is *not* a per-language phonological "
        "inventory: no per-language theoretical inventory was supplied to this "
        "tool, so per-language theoretical coverage is not measured, and "
        "representability here is no evidence that any pool or language has a segment."
    )
    lines.append("")
    ann = layers["annotated"]
    lines.append("### 2. Annotated in this pool")
    lines.append("")
    lines.append(
        f"Labelled dataset coverage measured from the manifest on "
        f"{ann['rows_used']} used rows: {ann['token_count']} segmented tokens, "
        f"{ann['segment_inventory_size']} segment types, "
        f"{ann['base_segment_count']} base segments and "
        f"{ann['base_modifier_combo_count']} (base, modifier) combos across "
        f"languages: {', '.join(ann['languages']) if ann['languages'] else 'none'}. "
        "This layer says what is annotated here, not what a run would sample "
        "or what a model would learn."
    )
    lines.append("")
    lines.append("### 3. Expected exposure (actually-exposed estimate)")
    lines.append("")
    if exposure["status"] == "computed":
        params = exposure["parameters"]
        lines.append(
            f"EXPECTED exposure under uniform sampling for steps={params['steps']}, "
            f"batch_size={params['batch_size']}, donor_share={params['donor_share']} "
            f"(total expected token draws {params['total_expected_token_draws']}): "
            f"{layers['expected_exposure']['base_segment_count_with_positive_expected_exposure']} "
            "base segments have positive expected exposure. "
            + exposure["caveat"]
        )
    else:
        lines.append(
            "Not computed: no complete exposure parameter set was supplied "
            f"(missing parameters: {', '.join(exposure['missing_parameters'])}). "
            "Annotated coverage above must not be read as exposure. "
            + exposure["caveat"]
        )
    lines.append("")
    lines.append("### 4. Demonstrated competence")
    lines.append("")
    lines.append(
        "Not measured by this tool. Demonstrated acoustic competence requires "
        "calibrated evaluation of a trained model on real/generated speech; "
        "nothing in this card (theoretical, annotated, or expected-exposure "
        "layers) implies demonstrated competence."
    )
    lines.append("")

    lines.append("## Size and quality")
    lines.append("")
    size_rows = [
        ["Rows total", sq["rows_total"]],
        ["Rows used", sq["rows_used"]],
        ["Rows skipped", sq["rows_skipped"]],
        ["Blank lines", sq["blank_lines"]],
        ["Languages", ", ".join(sq["languages"]) if sq["languages"] else "none"],
        ["Rows by language", ", ".join(f"{k}: {v}" for k, v in sorted(sq["rows_by_language"].items())) or "none"],
        ["Invalid duration rows", sq["invalid_duration_rows"]],
    ]
    lines.extend(_md_table(["Measure", "Value"], size_rows))
    lines.append("")
    if sq["duration"] is None:
        lines.append("Duration: no valid durations on used rows (total/mean/median not available).")
    else:
        dur = sq["duration"]
        lines.append("Duration (valid values only):")
        lines.append("")
        lines.extend(
            _md_table(
                ["Measure", "Value"],
                [
                    ["Duration count", dur["count"]],
                    ["Total duration", dur["total"]],
                    ["Mean duration", dur["mean"]],
                    ["Median duration (p50)", dur["p50"]],
                    ["Min", dur["min"]],
                    ["Max", dur["max"]],
                ],
            )
        )
    lines.append("")
    if sq["skipped_reasons"]:
        lines.append("Skipped-row reasons:")
        lines.append("")
        lines.extend(
            _md_table(
                ["Reason", "Rows"],
                [[k, v] for k, v in sorted(sq["skipped_reasons"].items())],
            )
        )
        lines.append("")
    else:
        lines.append("No rows skipped.")
        lines.append("")

    lines.append("## Speakers")
    lines.append("")
    sp = sq["speakers"]
    lines.append(
        "Primary effective speaker count uses speaker token shares (segmented "
        "tokens on used rows carrying a speaker); the row-based analogue is "
        "listed alongside. Rows without a speaker are excluded from shares."
    )
    lines.append("")
    lines.extend(
        _md_table(
            ["Measure", "Value"],
            [
                ["Speaker count", sp["speaker_count"]],
                ["Rows with speaker", sp["rows_with_speaker"]],
                ["Rows without speaker", sp["rows_without_speaker"]],
                ["Effective speaker count (by tokens)", _md_cell(sp["effective_speaker_count"])],
                ["Effective speaker count (by rows)", _md_cell(sp["effective_speaker_count_by_rows"])],
                ["Shannon entropy by tokens", _md_cell(sp["shannon_entropy_by_tokens"])],
                ["Shannon entropy by rows", _md_cell(sp["shannon_entropy_by_rows"])],
                ["Top-5 speaker share (by tokens)", _md_cell(sp["top5_speaker_token_share"])],
                ["Top-5 speaker share (by rows)", _md_cell(sp["top5_speaker_row_share"])],
            ],
        )
    )
    lines.append("")
    if sp["top_speakers_by_tokens"]:
        lines.append("Top speakers by tokens:")
        lines.append("")
        row_counts = sp["speaker_row_counts"]
        row_total = sum(row_counts.values()) or 1
        lines.extend(
            _md_table(
                ["Speaker", "Tokens", "Token share", "Rows", "Row share"],
                [
                    [
                        entry["speaker"],
                        entry["token_count"],
                        entry["token_share"],
                        row_counts.get(entry["speaker"], 0),
                        _round6(row_counts.get(entry["speaker"], 0) / row_total)
                        if row_counts
                        else "",
                    ]
                    for entry in sp["top_speakers_by_tokens"]
                ],
            )
        )
        lines.append("")

    lines.append("## Text repetition and duplicate IPA")
    lines.append("")
    tr = sq["text_repetition"]
    dup = sq["duplicate_ipa"]
    lines.extend(
        _md_table(
            ["Measure", "Value"],
            [
                ["Rows with usable text", tr["rows_with_text"]],
                ["Rows without usable text", tr["rows_without_text"]],
                ["Unique normalized texts", tr["unique_texts"]],
                ["Unique-text ratio", _md_cell(tr["unique_ratio"])],
                ["Most-duplicated text count", tr["most_duplicated_count"]],
                ["Unique IPA strings", dup["unique_ipa_strings"]],
                ["Duplicate IPA ratio", _md_cell(dup["duplicate_ipa_ratio"])],
                ["Most-duplicated IPA count", dup["most_duplicated_ipa_count"]],
            ],
        )
    )
    lines.append("")

    lines.append("## Phonetic inventory")
    lines.append("")
    lines.extend(
        _md_table(
            ["Measure", "Value"],
            [
                ["Segmented tokens", pooled["token_count"]],
                ["Segment inventory size", pooled["segment_inventory_size"]],
                ["Base segments", pooled["base_segment_count"]],
                ["(Base, modifier) combos", pooled["base_modifier_combo_count"]],
                ["Modifiers (traits) present", len(pooled["modifier_hosts"])],
                ["Unknown characters", ", ".join(pooled["unknown_characters"]) or "none"],
            ],
        )
    )
    lines.append("")
    top_segments = sorted(
        pooled["segment_counts"].items(), key=lambda kv: (-kv[1], kv[0])
    )[:20]
    if top_segments:
        lines.append("Top segments by token count:")
        lines.append("")
        lines.extend(
            _md_table(["Segment", "Tokens"], [[seg, count] for seg, count in top_segments])
        )
        lines.append("")
    lines.append("Modifier host table:")
    lines.append("")
    if inventory["modifier_host_table"]:
        lines.extend(
            _md_table(
                ["Modifier", "Hosts", "Host count", "Tokens", "Characters"],
                [
                    [
                        row["modifier"],
                        ", ".join(row["hosts"]),
                        row["host_count"],
                        row["tokens"],
                        ", ".join(row["characters"]),
                    ]
                    for row in inventory["modifier_host_table"]
                ],
            )
        )
    else:
        lines.append("No modifiers annotated in this pool.")
    lines.append("")
    lines.append("Single-host traits (modifier on exactly one host):")
    lines.append("")
    lines.extend(_md_list_or_none(inventory["single_host_traits"]))
    lines.append("")
    if inventory["traits_absent_vs_base_pool"] is not None:
        lines.append("Traits absent vs base pool:")
        lines.append("")
        lines.extend(_md_list_or_none(inventory["traits_absent_vs_base_pool"]))
        lines.append("")

    lines.append("## Segment context: biphones and triphones")
    lines.append("")
    lines.append(
        "Adjacent stress-stripped segments within a word (never across a word "
        "boundary), pooled over used rows."
    )
    lines.append("")
    for label, key in (("Biphones", "biphones"), ("Triphones", "triphones")):
        summary = inventory[key]
        lines.append(f"### {label} (pooled)")
        lines.append("")
        lines.append(
            f"Distinct {label.lower()}: {summary['distinct_count']}; "
            f"total occurrences: {summary['total_count']}."
        )
        lines.append("")
        if summary["top"]:
            lines.extend(
                _md_table(
                    ["N-gram", "Count"],
                    [[entry["ngram"], entry["count"]] for entry in summary["top"][:10]],
                )
            )
            lines.append("")
    lang_context_rows = [
        [
            lang,
            inventory["languages"][lang]["biphones"]["distinct_count"],
            inventory["languages"][lang]["triphones"]["distinct_count"],
        ]
        for lang in sorted(inventory["languages"])
    ]
    if lang_context_rows:
        lines.append("Distinct context counts by language:")
        lines.append("")
        lines.extend(
            _md_table(["Language", "Distinct biphones", "Distinct triphones"], lang_context_rows)
        )
        lines.append("")

    lines.append("## Gap vs base pool")
    lines.append("")
    gap = profile.get("gap_vs_base")
    if gap is None:
        lines.append("No base pool supplied; gap analysis not computed.")
        lines.append("")
    else:
        lines.extend(
            _md_table(
                ["Measure", "Count"],
                [
                    ["New segments", gap["new_segment_count"]],
                    ["New (base, modifier) combos", gap["new_combo_count"]],
                    ["New modifier hosts", gap["new_modifier_host_count"]],
                    ["Lost segments", gap["lost_segment_count"]],
                    ["Traits absent vs base pool", gap["traits_absent_count"]],
                    ["New traits", gap["new_trait_count"]],
                ],
            )
        )
        lines.append("")
        lines.append("New segments:")
        lines.append("")
        lines.extend(_md_list_or_none(gap["new_segments"]))
        lines.append("")
        lines.append("Lost segments (present in base, absent here):")
        lines.append("")
        lines.extend(_md_list_or_none(gap["lost_segments"]))
        lines.append("")
        lines.append("New (base, modifier) combos:")
        lines.append("")
        lines.extend(
            _md_list_or_none(
                [f"{b} + {m}" for b, m in gap["new_combos"]]
            )
        )
        lines.append("")
        lines.append("New modifier hosts (modifier on host):")
        lines.append("")
        lines.extend(
            _md_list_or_none(
                [f"{m} on {h}" for m, h in gap["new_modifier_hosts"]]
            )
        )
        lines.append("")
        lines.append("Traits absent vs base pool:")
        lines.append("")
        lines.extend(_md_list_or_none(gap["traits_absent_vs_base_pool"]))
        lines.append("")

    lines.append("## Exposure (expected, uniform sampling)")
    lines.append("")
    if exposure["status"] == "computed":
        params = exposure["parameters"]
        lines.append(
            f"{EXPECTED_EXPOSURE_LABEL}: steps={params['steps']}, "
            f"batch_size={params['batch_size']}, donor_share={params['donor_share']}, "
            f"total expected token draws={params['total_expected_token_draws']}. "
            + exposure["caveat"]
        )
        lines.append("")
        top_exp = sorted(
            exposure["base_segments"].items(), key=lambda kv: (-kv[1], kv[0])
        )[:10]
        if top_exp:
            lines.append("Top base segments by expected exposure:")
            lines.append("")
            lines.extend(
                _md_table(
                    ["Base segment", "Expected exposures"],
                    [[name, value] for name, value in top_exp],
                )
            )
            lines.append("")
    else:
        lines.append(
            "Not computed (no complete steps/batch-size/donor-share set supplied). "
            + exposure["caveat"]
        )
        lines.append("")

    lines.append("## Reproducibility")
    lines.append("")
    lines.append(f"- Schema: `{SCHEMA}`")
    lines.append(f"- Pool: `{_md_cell(profile['pool_path'])}`")
    lines.append(
        "- Base pool: "
        + (f"`{_md_cell(profile['base_pool_path'])}`" if profile["base_pool_path"] else "none supplied")
    )
    lines.append("- Segmenter: `" + _md_cell(json.dumps(profile["segmenter"], sort_keys=True)) + "`")
    lines.append("")
    return "\n".join(lines)


def write_markdown(profile: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.write_text(render_markdown(profile), encoding="utf-8")
    return out_path


# --------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pool", type=Path, help="pool manifest JSONL to profile")
    parser.add_argument(
        "--base", "--base-pool", dest="base_pool", type=Path,
        help="base pool manifest for gap analysis",
    )
    parser.add_argument("--source-name", help="provenance: source dataset name (verbatim)")
    parser.add_argument("--url", help="provenance: source URL (verbatim)")
    parser.add_argument("--revision", help="provenance: source revision/version (verbatim)")
    parser.add_argument("--licence", help="provenance: licence (verbatim)")
    parser.add_argument("--split", help="provenance: split (verbatim)")
    parser.add_argument("--g2p", help="provenance: G2P frontend (verbatim)")
    parser.add_argument("--transforms", help="provenance: transforms applied (verbatim)")
    parser.add_argument("--exposure-steps", type=int, help="expected-exposure estimate: steps")
    parser.add_argument("--batch-size", type=int, help="expected-exposure estimate: batch size")
    parser.add_argument("--donor-share", type=float, help="expected-exposure estimate: donor share in [0, 1]")
    parser.add_argument("--out-json", type=Path, help="write JSON card to this path (default: stdout)")
    parser.add_argument("--out-csv", type=Path, help="write flat CSV rows to this path")
    parser.add_argument("--out-md", type=Path, help="write Markdown card to this path")
    args = parser.parse_args(argv)

    exposure_given = [
        name
        for name, value in (
            ("--exposure-steps", args.exposure_steps),
            ("--batch-size", args.batch_size),
            ("--donor-share", args.donor_share),
        )
        if value is not None
    ]
    if exposure_given and len(exposure_given) != 3:
        parser.error(
            "--exposure-steps, --batch-size and --donor-share must be given together"
        )
    if args.exposure_steps is not None and args.exposure_steps < 0:
        parser.error("--exposure-steps must be >= 0")
    if args.batch_size is not None and args.batch_size < 0:
        parser.error("--batch-size must be >= 0")
    if args.donor_share is not None and not (0.0 <= args.donor_share <= 1.0):
        parser.error("--donor-share must be in [0, 1]")

    provenance = {
        "source_name": args.source_name,
        "url": args.url,
        "revision": args.revision,
        "licence": args.licence,
        "split": args.split,
        "g2p": args.g2p,
        "transforms": args.transforms,
    }
    try:
        profile = build_profile(
            args.pool,
            args.base_pool,
            provenance=provenance,
            exposure_steps=args.exposure_steps,
            batch_size=args.batch_size,
            donor_share=args.donor_share,
        )
        if args.out_csv is not None:
            write_csv(profile, args.out_csv)
        if args.out_md is not None:
            write_markdown(profile, args.out_md)
        if args.out_json is not None:
            write_json(profile, args.out_json)
        else:
            print(json.dumps(profile, ensure_ascii=False, sort_keys=True, indent=2))
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
* cumulative scenarios (``--scenarios BASE POOL1 POOL2 ...`` or the
  ``scenarios=`` argument, pools merged in the GIVEN order after the
  original base -- never greedy-reordered): per stage, cumulative new
  segments/combos/hosts vs the ORIGINAL base plus the incremental gain of
  the pool added at that stage given all previous ones. Merging dedups by
  the ``filename`` field (non-empty string, stripped; first occurrence in
  merged order wins, including repeats within one manifest) and reports
  dropped duplicates -- merged rows are never silently double-counted.
  Rows without a usable ``filename`` cannot be deduped and are kept,
  counted separately. The ordinary per-file gap above is unchanged (it
  does not dedup); only the cumulative scenario merge dedups;
* context coverage: for consonant tokens, the nearest-vowel context on
  each side within the same word (height/backness class from
  ``upbn.phonetics_v2.BASES_V2`` specs, with a documented coarse fallback
  table for bases absent there), a tone-marker inventory (Chao tone
  letters + combining tone marks, per language, from the used rows' IPA),
  and phonotactic position counts (``onset``/``intervocalic``/``coda``/
  ``final``/``other`` for consonant tokens) defined precisely in
  ``CONTEXT_DEFINITIONS`` from the segmenter token sequences;
* why-absent diagnostics (``--diagnose-trait TRAIT``): counts for one
  trait (a character like ``ˤ``/``q``/``y``, a segment, a base, or a
  modifier name) at each layer available from a manifest alone -- raw
  occurrences, after stress-strip, tokens surviving as bases vs unknown,
  per language. This diagnostic is MANIFEST-ONLY: it cannot see G2P,
  tokenizer or filter effects beyond what the manifest itself records
  (see ``diagnose_trait_in_pool``);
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
  ``dataset_profile.py POOL [--base BASE[,POOL1,...]] [provenance flags]
  [--exposure-steps N --batch-size B --donor-share S]
  [--diagnose-trait TRAIT] [--out-json F] [--out-csv F] [--out-md F]``
  ``dataset_profile.py --scenarios BASE POOL1 POOL2 ...
  [--diagnose-trait TRAIT] [flags...]`` (no positional POOL; the main card
  then profiles the last scenario pool against the first/base pool, while
  the ``cumulative_scenarios`` block reports the merged stages).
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
import unicodedata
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


# --------------------------------------------------------------------- context coverage (pure)

# Coarse fallback vowel table, used ONLY for a base absent from
# phonetics_v2 BASES_V2/BASES (not expected for the current tables).
# Values are (height, backness) in the same vocabulary as BASES_V2.
COARSE_VOWEL_FALLBACK: dict[str, tuple[str, str]] = {
    "i": ("close", "front"), "y": ("close", "front"), "ɪ": ("near_close", "front"),
    "ʏ": ("near_close", "front"), "e": ("close_mid", "front"), "ø": ("close_mid", "front"),
    "ɛ": ("open_mid", "front"), "œ": ("open_mid", "front"), "æ": ("near_open", "front"),
    "a": ("open", "front"), "ɶ": ("open", "front"),
    "ɨ": ("close", "central"), "ʉ": ("close", "central"), "ᵻ": ("near_close", "central"),
    "ə": ("mid", "central"), "ɚ": ("mid", "central"), "ɘ": ("close_mid", "central"),
    "ɵ": ("close_mid", "central"), "ɜ": ("open_mid", "central"), "ɝ": ("open_mid", "central"),
    "ɞ": ("open_mid", "central"), "ɐ": ("near_open", "central"),
    "ɯ": ("close", "back"), "u": ("close", "back"), "ʊ": ("near_close", "back"),
    "ɤ": ("close_mid", "back"), "o": ("close_mid", "back"), "ʌ": ("open_mid", "back"),
    "ɔ": ("open_mid", "back"), "ɑ": ("open", "back"), "ɒ": ("open", "back"),
}
VOWEL_CLASS_SOURCE = (
    "upbn.phonetics_v2.BASES_V2 height/backness specs (via phonetic_coverage "
    "pc.v2/pc.v3, pure Python); COARSE_VOWEL_FALLBACK only for a base absent "
    "from BASES_V2/BASES"
)
CONTEXT_DEFINITIONS = {
    "word_sequence": (
        "Segmenter tokens (SEGMENTER_CONFIG) grouped into words by the "
        "word_initial flag, keeping tokens whose stress-stripped segment key "
        "is non-empty and that parse to a base or an unknown symbol (the "
        "_sequences_from_tokens inclusion rule; pure punctuation excluded)."
    ),
    "token_kind": (
        "consonant if every parsed base (schema_v3.parse) has kind consonant "
        "in BASES_V2, vowel if every parsed base is a vowel, mixed if bases "
        "of both kinds occur, unknown if no base but an unknown symbol, "
        "otherwise baseless."
    ),
    "vowel_context": (
        "For a consonant token, the NEAREST vowel token scanning left "
        "(prev) / right (next) within the same word sequence, skipping "
        "non-vowels; 'none' when no vowel token exists on that side of the "
        "word. Class label is '<height>/<backness>' of that vowel's first "
        "base (tied vowel pairs use their first base)."
    ),
    "phonotactic_position": (
        "Consonant tokens only, mutually exclusive, in precedence order: "
        "onset = word-initial and next token is a vowel; intervocalic = "
        "non-initial/non-final with vowel tokens immediately before and "
        "after; final = word-final consonant (a singleton consonant word "
        "is final); coda = non-final consonant immediately after a vowel "
        "and immediately before a consonant; other = any other consonant "
        "(e.g. word-initial pre-consonantal, or a medial cluster member "
        "after a consonant before a vowel). Word-final post-vocalic "
        "consonants are 'final', not 'coda'."
    ),
    "segment_position": (
        "All word-sequence tokens, mutually exclusive: singleton (word of "
        "length 1), word_initial (first of a longer word), word_final "
        "(last of a longer word), medial (otherwise)."
    ),
    "tone_inventory": (
        "Character occurrences in the raw ipa strings of used rows, "
        "counted after NFD normalisation so combining tone marks are "
        "counted as their combining codepoints. Markers are the Chao tone "
        "letters of phonetics_v2.TONE_LEVEL plus the combining marks whose "
        "COMBINING name is a schema_v3 TONE_MARKS tone."
    ),
}

_TONE_MARKER_INFO_CACHE: dict[str, dict[str, Any]] | None = None


def _tone_marker_info_map() -> dict[str, dict[str, Any]]:
    global _TONE_MARKER_INFO_CACHE
    if _TONE_MARKER_INFO_CACHE is None:
        info: dict[str, dict[str, Any]] = {}
        for ch, level in sorted(getattr(pc.v2, "TONE_LEVEL", {}).items()):
            info[ch] = {
                "character": ch, "name": f"tone_level_{level}",
                "kind": "tone_letter", "level": int(level), "levels": [int(level)],
            }
        tone_marks = getattr(pc.v3, "TONE_MARKS", {})
        for ch, name in sorted(getattr(pc.v2, "COMBINING", {}).items()):
            if name in tone_marks:
                info[ch] = {
                    "character": ch, "name": name, "kind": "combining_tone_mark",
                    "level": None, "levels": [int(v) for v in tone_marks[name]],
                }
        _TONE_MARKER_INFO_CACHE = info
    return _TONE_MARKER_INFO_CACHE


def tone_marker_info() -> dict[str, dict[str, Any]]:
    """Known tone markers: character -> {name, kind, level(s)} (a copy)."""
    return {ch: {**info, "levels": list(info["levels"])}
            for ch, info in sorted(_tone_marker_info_map().items())}


def _base_spec(base: str) -> dict[str, Any] | None:
    for table_name in ("BASES_V2", "BASES"):
        table = getattr(pc.v2, table_name, {})
        if base in table:
            return table[base]
    return None


def _base_kind(base: str) -> str | None:
    spec = _base_spec(base)
    if spec is not None:
        return str(spec.get("kind"))
    if base in COARSE_VOWEL_FALLBACK:
        return "vowel"
    return None


def vowel_class_for_base(base: Any) -> dict[str, Any] | None:
    """Height/backness class of one vowel base, or ``None`` if not a vowel.

    Source is the ``BASES_V2`` spec (see ``VOWEL_CLASS_SOURCE``); a
    multi-codepoint/tied input uses its first base. Consonant or unknown
    bases return ``None``.
    """
    if not isinstance(base, str) or not base:
        return None
    single = base[0]
    spec = _base_spec(single)
    if spec is not None and spec.get("kind") == "vowel":
        return {
            "base": single, "height": str(spec["height"]),
            "backness": str(spec["backness"]),
            "label": f"{spec['height']}/{spec['backness']}",
            "source": "BASES_V2",
        }
    if single in COARSE_VOWEL_FALLBACK:
        height, backness = COARSE_VOWEL_FALLBACK[single]
        return {
            "base": single, "height": height, "backness": backness,
            "label": f"{height}/{backness}", "source": "coarse_fallback",
        }
    return None


def _token_info(tok: Any) -> dict[str, Any]:
    text = tok.text
    part = pc.decompose_segment(text)
    try:
        bases = tuple(pc.v3.parse(text).bases)
    except Exception:
        bases = tuple(b for b in (part.base_key or "").split("͡") if b)
    kinds = [_base_kind(b) for b in bases]
    if bases and all(k == "consonant" for k in kinds):
        kind = "consonant"
    elif bases and all(k == "vowel" for k in kinds):
        kind = "vowel"
    elif bases and "vowel" in kinds and "consonant" in kinds:
        kind = "mixed"
    elif bases:
        kind = "unknown"
    elif part.unknown:
        kind = "unknown"
    else:
        kind = "baseless"
    vowel: dict[str, Any] | None = None
    if kind == "vowel" and bases:
        vowel = vowel_class_for_base(bases[0])
    return {
        "token_text": text,
        "segment_key": part.segment_key,
        "base_key": part.base_key,
        "bases": bases,
        "unknown": tuple(part.unknown),
        "modifiers": tuple(part.modifiers),
        "kind": kind,
        "vowel": vowel,
    }


def _word_token_infos(tokens: Iterable[Any]) -> list[list[dict[str, Any]]]:
    words: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for tok in tokens:
        if tok.word_initial and current:
            words.append(current)
            current = []
        info = _token_info(tok)
        if info["segment_key"] and (info["base_key"] is not None or info["unknown"]):
            current.append(info)
    if current:
        words.append(current)
    return [w for w in words if w]


def _public_vowel(info: dict[str, Any] | None) -> dict[str, Any] | None:
    if info is None or info.get("vowel") is None:
        return None
    v = info["vowel"]
    return {
        "segment": info["segment_key"],
        "base": v["base"],
        "height": v["height"],
        "backness": v["backness"],
        "label": v["label"],
    }


def _nearest_vowel(infos: list[dict[str, Any]], index: int, step: int) -> dict[str, Any] | None:
    j = index + step
    while 0 <= j < len(infos):
        if infos[j]["kind"] == "vowel":
            return infos[j]
        j += step
    return None


def _phonotactic_position(infos: list[dict[str, Any]], index: int) -> str | None:
    if infos[index]["kind"] != "consonant":
        return None
    n = len(infos)
    prev_kind = infos[index - 1]["kind"] if index > 0 else None
    next_kind = infos[index + 1]["kind"] if index + 1 < n else None
    if index == 0 and n > 1 and next_kind == "vowel":
        return "onset"
    if 0 < index < n - 1 and prev_kind == "vowel" and next_kind == "vowel":
        return "intervocalic"
    if index == n - 1:
        return "final"
    if prev_kind == "vowel" and next_kind == "consonant":
        return "coda"
    return "other"


def _segment_position(infos: list[dict[str, Any]], index: int) -> str:
    n = len(infos)
    if n == 1:
        return "singleton"
    if index == 0:
        return "word_initial"
    if index == n - 1:
        return "word_final"
    return "medial"


def _vowel_context_entry(infos, word_index, index):
    info = infos[index]
    prev_vowel = _public_vowel(_nearest_vowel(infos, index, -1))
    next_vowel = _public_vowel(_nearest_vowel(infos, index, 1))
    return {
        "segment": info["segment_key"],
        "base": info["base_key"],
        "word_index": int(word_index),
        "position_in_word": int(index),
        "word_length": len(infos),
        "prev_vowel": prev_vowel,
        "next_vowel": next_vowel,
        "prev_vowel_label": prev_vowel["label"] if prev_vowel else "none",
        "next_vowel_label": next_vowel["label"] if next_vowel else "none",
        "phonotactic_position": _phonotactic_position(infos, index),
        "segment_position": _segment_position(infos, index),
    }


def vowel_contexts_for_ipa(ipa: str) -> list[dict[str, Any]]:
    """One entry per consonant token of ``ipa`` (see ``CONTEXT_DEFINITIONS``)."""
    if not isinstance(ipa, str):
        raise TypeError("ipa must be a string")
    tokens = pc.v2.segment_utterance(ipa, pc.SEGMENTER_CONFIG)
    out: list[dict[str, Any]] = []
    for wi, infos in enumerate(_word_token_infos(tokens)):
        for i, info in enumerate(infos):
            if info["kind"] == "consonant":
                out.append(_vowel_context_entry(infos, wi, i))
    return out


def phonotactic_positions_for_ipa(ipa: str) -> list[dict[str, Any]]:
    """One entry per word-sequence token of ``ipa`` with its positions.

    ``phonotactic_position`` is set only for consonant tokens (``None``
    otherwise); ``segment_position`` is set for every token.
    """
    if not isinstance(ipa, str):
        raise TypeError("ipa must be a string")
    tokens = pc.v2.segment_utterance(ipa, pc.SEGMENTER_CONFIG)
    out: list[dict[str, Any]] = []
    for wi, infos in enumerate(_word_token_infos(tokens)):
        for i, info in enumerate(infos):
            out.append({
                "segment": info["segment_key"],
                "base": info["base_key"],
                "kind": info["kind"],
                "word_index": int(wi),
                "position_in_word": int(i),
                "word_length": len(infos),
                "phonotactic_position": _phonotactic_position(infos, i),
                "segment_position": _segment_position(infos, i),
            })
    return out


def _update_tone_counter(counter: Counter, text: str) -> None:
    info = _tone_marker_info_map()
    for ch in unicodedata.normalize("NFD", text):
        if ch in info:
            counter[ch] += 1


def _finalize_tone_inventory(counter: Mapping[str, int]) -> dict[str, Any]:
    info = _tone_marker_info_map()
    counts = {ch: int(counter[ch]) for ch in sorted(counter) if int(counter[ch]) > 0}
    markers = []
    for ch in sorted(counts):
        entry = {**info[ch], "levels": list(info[ch]["levels"]), "count": counts[ch]}
        markers.append(entry)
    return {
        "counts": counts,
        "markers": markers,
        "distinct_marker_count": len(counts),
        "total_marker_count": int(sum(counts.values())),
        "known_marker_count": len(info),
    }


def tone_inventory_counts(texts: Any) -> dict[str, Any]:
    """Tone-marker inventory for one IPA string or an iterable of them."""
    counter: Counter = Counter()
    if isinstance(texts, str):
        _update_tone_counter(counter, texts)
    else:
        for text in texts:
            if isinstance(text, str):
                _update_tone_counter(counter, text)
    return _finalize_tone_inventory(counter)


def _new_context_raw() -> dict[str, Any]:
    return {
        "sequence_token_total": 0,
        "consonant_token_count": 0,
        "vowel_token_count": 0,
        "mixed_token_count": 0,
        "unknown_token_count": 0,
        "baseless_token_count": 0,
        "prev_vowel_context_counts": Counter(),
        "next_vowel_context_counts": Counter(),
        "prev_next_vowel_context_counts": Counter(),
        "prev_vowel_height_counts": Counter(),
        "prev_vowel_backness_counts": Counter(),
        "next_vowel_height_counts": Counter(),
        "next_vowel_backness_counts": Counter(),
        "phonotactic_position_counts": Counter(),
        "segment_position_counts": Counter(),
        "tone_marker_counts": Counter(),
    }


def _update_context_raw(raw: dict[str, Any], words: list[list[dict[str, Any]]]) -> None:
    for infos in words:
        for i, info in enumerate(infos):
            raw["sequence_token_total"] += 1
            raw["segment_position_counts"][_segment_position(infos, i)] += 1
            kind = info["kind"]
            if kind == "consonant":
                raw["consonant_token_count"] += 1
                pos = _phonotactic_position(infos, i)
                if pos is not None:
                    raw["phonotactic_position_counts"][pos] += 1
                entry = _vowel_context_entry(infos, 0, i)
                prev_label, next_label = entry["prev_vowel_label"], entry["next_vowel_label"]
                raw["prev_vowel_context_counts"][prev_label] += 1
                raw["next_vowel_context_counts"][next_label] += 1
                raw["prev_next_vowel_context_counts"][f"{prev_label}|{next_label}"] += 1
                pv, nv = entry["prev_vowel"], entry["next_vowel"]
                raw["prev_vowel_height_counts"][pv["height"] if pv else "none"] += 1
                raw["prev_vowel_backness_counts"][pv["backness"] if pv else "none"] += 1
                raw["next_vowel_height_counts"][nv["height"] if nv else "none"] += 1
                raw["next_vowel_backness_counts"][nv["backness"] if nv else "none"] += 1
            elif kind == "vowel":
                raw["vowel_token_count"] += 1
            elif kind == "mixed":
                raw["mixed_token_count"] += 1
            elif kind == "unknown":
                raw["unknown_token_count"] += 1
            else:
                raw["baseless_token_count"] += 1


def _sorted_counter_map(counter: Mapping[str, int]) -> dict[str, int]:
    return {k: int(counter[k]) for k in sorted(counter)}


def _finalize_context_raw(raw: dict[str, Any]) -> dict[str, Any]:
    phonotactic = raw["phonotactic_position_counts"]
    segment_pos = raw["segment_position_counts"]
    return {
        "sequence_token_total": int(raw["sequence_token_total"]),
        "consonant_token_count": int(raw["consonant_token_count"]),
        "vowel_token_count": int(raw["vowel_token_count"]),
        "mixed_token_count": int(raw["mixed_token_count"]),
        "unknown_token_count": int(raw["unknown_token_count"]),
        "baseless_token_count": int(raw["baseless_token_count"]),
        "prev_vowel_context_counts": _sorted_counter_map(raw["prev_vowel_context_counts"]),
        "next_vowel_context_counts": _sorted_counter_map(raw["next_vowel_context_counts"]),
        "prev_next_vowel_context_counts": _sorted_counter_map(raw["prev_next_vowel_context_counts"]),
        "prev_vowel_height_counts": _sorted_counter_map(raw["prev_vowel_height_counts"]),
        "prev_vowel_backness_counts": _sorted_counter_map(raw["prev_vowel_backness_counts"]),
        "next_vowel_height_counts": _sorted_counter_map(raw["next_vowel_height_counts"]),
        "next_vowel_backness_counts": _sorted_counter_map(raw["next_vowel_backness_counts"]),
        "phonotactic_position_counts": {
            label: int(phonotactic.get(label, 0))
            for label in ("onset", "intervocalic", "coda", "final", "other")
        },
        "segment_position_counts": {
            label: int(segment_pos.get(label, 0))
            for label in ("singleton", "word_initial", "word_final", "medial")
        },
        "tone_inventory": _finalize_tone_inventory(raw["tone_marker_counts"]),
    }


def context_coverage_for_ipa(ipa: str) -> dict[str, Any]:
    """Context-coverage counts (vowel contexts, positions, tones) for one IPA string."""
    if not isinstance(ipa, str):
        raise TypeError("ipa must be a string")
    raw = _new_context_raw()
    tokens = pc.v2.segment_utterance(ipa, pc.SEGMENTER_CONFIG)
    _update_context_raw(raw, _word_token_infos(tokens))
    _update_tone_counter(raw["tone_marker_counts"], ipa)
    return _finalize_context_raw(raw)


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
    context_pooled_raw = _new_context_raw()
    context_by_language_raw: dict[str, dict[str, Any]] = {}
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
            words = _word_token_infos(tokens)
            lang_raw = context_by_language_raw.setdefault(language, _new_context_raw())
            _update_context_raw(lang_raw, words)
            _update_context_raw(context_pooled_raw, words)
            _update_tone_counter(lang_raw["tone_marker_counts"], ipa)
            _update_tone_counter(context_pooled_raw["tone_marker_counts"], ipa)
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
        "context_pooled_raw": context_pooled_raw,
        "context_by_language_raw": context_by_language_raw,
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


# --------------------------------------------------------------------- scenarios (pure-ish, file IO)

def filename_dedup_key(row: Any) -> str | None:
    """Dedup key of a manifest row: its ``filename`` field stripped, if a
    non-empty string, else ``None`` (rows without a usable filename cannot
    be deduped and are always kept, counted separately)."""
    if not isinstance(row, dict):
        return None
    value = row.get("filename")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _read_manifest_entries(path: str | Path) -> tuple[list[Any], dict[str, int]]:
    entries: list[Any] = []
    stats = {"blank_lines": 0, "invalid_json_lines": 0, "nonblank_lines": 0}
    with Path(path).open(encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                stats["blank_lines"] += 1
                continue
            stats["nonblank_lines"] += 1
            try:
                entries.append(json.loads(line))
            except ValueError:
                stats["invalid_json_lines"] += 1
    return entries, stats


def merge_manifest_rows(pool_paths: Any) -> dict[str, Any]:
    """Merge manifests in the given order, deduping by ``filename``.

    First occurrence in merged order wins (including repeats within one
    manifest); dropped duplicates are counted, never silently merged.
    Rows without a usable ``filename`` are kept and counted. Returns the
    kept parsed rows (any JSON values), the ordered paths, cumulative
    dedup stats and per-pool stats. Raises ``OSError`` for a missing file.
    This is the exact merge the cumulative scenarios use.
    """
    if isinstance(pool_paths, (str, Path)):
        paths: list[Any] = [pool_paths]
    else:
        paths = list(pool_paths)
    seen: set[str] = set()
    duplicate_filenames: set[str] = set()
    rows: list[Any] = []
    per_pool: list[dict[str, Any]] = []
    totals = {
        "rows_seen_nonblank": 0, "invalid_json_lines": 0, "non_object_rows": 0,
        "rows_without_usable_filename_kept": 0, "rows_with_filename_kept": 0,
        "duplicate_filename_rows_dropped": 0, "kept_rows": 0,
    }
    for path in paths:
        entries, read_stats = _read_manifest_entries(path)
        stage = {
            "pool_path": str(path),
            "rows_seen_nonblank": int(read_stats["nonblank_lines"]),
            "invalid_json_lines": int(read_stats["invalid_json_lines"]),
            "non_object_rows": 0,
            "rows_without_usable_filename_kept": 0,
            "rows_with_filename_kept": 0,
            "duplicate_filename_rows_dropped": 0,
            "duplicate_filenames": [],
            "kept_rows": 0,
        }
        stage_dupes: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                stage["non_object_rows"] += 1
                rows.append(entry)
                stage["kept_rows"] += 1
                continue
            key = filename_dedup_key(entry)
            if key is None:
                stage["rows_without_usable_filename_kept"] += 1
                rows.append(entry)
                stage["kept_rows"] += 1
            elif key in seen:
                stage["duplicate_filename_rows_dropped"] += 1
                stage_dupes.add(key)
                duplicate_filenames.add(key)
            else:
                seen.add(key)
                stage["rows_with_filename_kept"] += 1
                rows.append(entry)
                stage["kept_rows"] += 1
        stage["duplicate_filenames"] = sorted(stage_dupes)
        per_pool.append(stage)
        for field in totals:
            totals[field] += int(stage[field])
    dedup = {
        "key": "filename (non-empty string field, stripped; first occurrence wins)",
        **totals,
        "duplicate_filenames": sorted(duplicate_filenames),
    }
    return {
        "paths": [str(p) for p in paths],
        "rows": rows,
        "dedup": dedup,
        "per_pool": per_pool,
    }


def _accumulate_row(accumulator: Any, row: Any) -> bool:
    """Feed one parsed row to a coverage accumulator (analyze_pool rules)."""
    if not isinstance(row, dict):
        return False
    ipa = row.get("ipa")
    if not isinstance(ipa, str) or not ipa.strip():
        return False
    language = row.get("language")
    if not isinstance(language, str) or not language.strip():
        return False
    try:
        parts = [
            pc.decompose_segment(tok.text)
            for tok in pc.v2.segment_utterance(ipa, pc.SEGMENTER_CONFIG)
        ]
    except Exception:
        return False
    if not any(p.base_key is not None or p.unknown for p in parts):
        return False
    duration = pc._valid_duration(row)
    accumulator.add_row(
        parts,
        speaker=pc._speaker_value(row),
        duration=duration,
        duration_invalid="duration" in row and duration is None,
    )
    return True


def _coverage_sets_from_accumulator(accumulator: Any):
    bases = set(accumulator.base_segment_counts)
    combos = set(accumulator.combo_counts)
    hosts = {(modifier, base) for base, modifier in combos}
    traits = set(accumulator.modifier_hosts)
    return bases, combos, hosts, traits


def _format_combos(combos: Iterable[tuple[str, str]]) -> list[list[str]]:
    return [[b, m] for b, m in sorted(combos)]


def _format_hosts(hosts: Iterable[tuple[str, str]]) -> list[list[str]]:
    # (modifier, host) pairs, sorted by modifier then host (gap convention).
    return [[m, h] for m, h in sorted(hosts)]


SCENARIO_DESCRIPTION = (
    "Cumulative scenarios in the given input order (deterministic, never "
    "greedy-reordered, never sorted by pool name): stage 0 is the original "
    "base pool, each later stage merges one more pool after all previous "
    "ones. 'segments' are base segments (the gap convention). Cumulative "
    "*_vs_original_base fields compare the merged set with the ORIGINAL "
    "base stage; incremental_* fields are the gain of the pool added at "
    "that stage given the previous stages. Merging dedups by the filename "
    "field (first occurrence in merged order wins, including repeats "
    "within one manifest); dropped duplicates are counted in merge_stage / "
    "merge_cumulative and their rows never enter the cumulative counts. "
    "Rows without a usable filename cannot be deduped, are kept, and are "
    "counted as rows_without_usable_filename_kept."
)


def build_scenario_gaps(base_path: Any, pool_paths: Any = ()) -> dict[str, Any]:
    """Cumulative scenario block for ``base_path`` + added pools in order.

    ``pool_paths`` is an iterable of additional pool paths merged after
    the base (a single path/string is treated as one pool). Raises
    ``OSError`` for a missing manifest.
    """
    if isinstance(pool_paths, (str, Path)):
        added: list[Any] = [pool_paths]
    else:
        added = list(pool_paths)
    ordered: list[Any] = [base_path, *added]
    accumulator = pc.CoverageAccumulator()
    seen: set[str] = set()
    duplicate_filenames: set[str] = set()
    cumulative_stats = {
        "rows_seen_nonblank": 0, "invalid_json_lines": 0, "non_object_rows": 0,
        "rows_without_usable_filename_kept": 0, "rows_with_filename_kept": 0,
        "duplicate_filename_rows_dropped": 0, "kept_rows": 0,
    }
    stages: list[dict[str, Any]] = []
    original_bases: set[str] | None = None
    original_combos: set[tuple[str, str]] | None = None
    original_hosts: set[tuple[str, str]] | None = None
    prev_bases: set[str] = set()
    prev_combos: set[tuple[str, str]] = set()
    prev_hosts: set[tuple[str, str]] = set()
    for stage_index, path in enumerate(ordered):
        entries, read_stats = _read_manifest_entries(path)
        stage_stats = {
            "pool_path": str(path),
            "rows_seen_nonblank": int(read_stats["nonblank_lines"]),
            "invalid_json_lines": int(read_stats["invalid_json_lines"]),
            "non_object_rows": 0,
            "rows_without_usable_filename_kept": 0,
            "rows_with_filename_kept": 0,
            "duplicate_filename_rows_dropped": 0,
            "duplicate_filenames": [],
            "kept_rows": 0,
        }
        stage_dupes: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                stage_stats["non_object_rows"] += 1
                stage_stats["kept_rows"] += 1
                continue
            key = filename_dedup_key(entry)
            if key is None:
                stage_stats["rows_without_usable_filename_kept"] += 1
                stage_stats["kept_rows"] += 1
                _accumulate_row(accumulator, entry)
            elif key in seen:
                stage_stats["duplicate_filename_rows_dropped"] += 1
                stage_dupes.add(key)
                duplicate_filenames.add(key)
            else:
                seen.add(key)
                stage_stats["rows_with_filename_kept"] += 1
                stage_stats["kept_rows"] += 1
                _accumulate_row(accumulator, entry)
        stage_stats["duplicate_filenames"] = sorted(stage_dupes)
        for field in (
            "rows_seen_nonblank", "invalid_json_lines", "non_object_rows",
            "rows_without_usable_filename_kept", "rows_with_filename_kept",
            "duplicate_filename_rows_dropped", "kept_rows",
        ):
            cumulative_stats[field] += int(stage_stats[field])
        bases, combos, hosts, traits = _coverage_sets_from_accumulator(accumulator)
        if stage_index == 0:
            original_bases, original_combos, original_hosts = set(bases), set(combos), set(hosts)
            original_snapshot = {
                "pool_path": str(path),
                "rows_used": int(accumulator.rows),
                "token_count": int(accumulator.token_count),
                "base_segment_count": len(bases),
                "base_modifier_combo_count": len(combos),
                "modifier_host_count": len(hosts),
                "modifier_count": len(traits),
            }
        assert original_bases is not None and original_combos is not None and original_hosts is not None
        new_segments = sorted(bases - original_bases)
        new_combos = _format_combos(combos - original_combos)
        new_hosts = _format_hosts(hosts - original_hosts)
        if stage_index == 0:
            # No pool was added at the original-base stage.
            inc_segments, inc_combos, inc_hosts = [], [], []
        else:
            inc_segments = sorted(bases - prev_bases)
            inc_combos = _format_combos(combos - prev_combos)
            inc_hosts = _format_hosts(hosts - prev_hosts)
        stages.append({
            "stage": int(stage_index),
            "label": str(path),
            "pool_path": str(path),
            "added_pool_path": None if stage_index == 0 else str(path),
            "cumulative_pool_paths": [str(p) for p in ordered[: stage_index + 1]],
            "rows_used_cumulative": int(accumulator.rows),
            "token_count_cumulative": int(accumulator.token_count),
            "base_segment_count_cumulative": len(bases),
            "base_modifier_combo_count_cumulative": len(combos),
            "modifier_host_count_cumulative": len(hosts),
            "modifier_count_cumulative": len(traits),
            "new_segments_vs_original_base": new_segments,
            "new_segment_count_vs_original_base": len(new_segments),
            "cumulative_new_segments": list(new_segments),
            "cumulative_new_segment_count": len(new_segments),
            "new_combos_vs_original_base": new_combos,
            "new_combo_count_vs_original_base": len(new_combos),
            "cumulative_new_combos": [list(c) for c in new_combos],
            "cumulative_new_combo_count": len(new_combos),
            "new_modifier_hosts_vs_original_base": new_hosts,
            "new_modifier_host_count_vs_original_base": len(new_hosts),
            "cumulative_new_modifier_hosts": [list(h) for h in new_hosts],
            "cumulative_new_modifier_host_count": len(new_hosts),
            "incremental_new_segments": inc_segments,
            "incremental_new_segment_count": len(inc_segments),
            "incremental_new_combos": inc_combos,
            "incremental_new_combo_count": len(inc_combos),
            "incremental_new_modifier_hosts": inc_hosts,
            "incremental_new_modifier_host_count": len(inc_hosts),
            "merge_stage": dict(stage_stats),
            "merge_cumulative": {
                "source_paths": [str(p) for p in ordered[: stage_index + 1]],
                **{k: int(v) for k, v in cumulative_stats.items()},
                "duplicate_filenames": sorted(duplicate_filenames),
            },
        })
        prev_bases, prev_combos, prev_hosts = set(bases), set(combos), set(hosts)
    last = stages[-1]
    return {
        "status": "computed",
        "mode": "cumulative",
        "description": SCENARIO_DESCRIPTION,
        "deterministic_order": "input_order",
        "dedup_key": "filename",
        "original_base_path": str(base_path),
        "pool_paths_in_order": [str(p) for p in ordered],
        "original_base": original_snapshot,
        "stages": stages,
        "dedup": last["merge_cumulative"],
        "final_cumulative": {
            "rows_used": last["rows_used_cumulative"],
            "token_count": last["token_count_cumulative"],
            "base_segment_count": last["base_segment_count_cumulative"],
            "base_modifier_combo_count": last["base_modifier_combo_count_cumulative"],
            "modifier_host_count": last["modifier_host_count_cumulative"],
            "new_segment_count_vs_original_base": last["new_segment_count_vs_original_base"],
            "new_combo_count_vs_original_base": last["new_combo_count_vs_original_base"],
            "new_modifier_host_count_vs_original_base": last["new_modifier_host_count_vs_original_base"],
        },
    }


def build_scenarios(paths: Any) -> dict[str, Any]:
    """Cumulative scenarios for a path sequence whose first entry is the base."""
    if isinstance(paths, (str, Path)):
        seq: list[Any] = [paths]
    else:
        seq = list(paths)
    if not seq:
        raise ValueError("scenarios require at least a base pool path")
    return build_scenario_gaps(seq[0], seq[1:])


cumulative_scenario_gaps = build_scenario_gaps
scenario_gaps = build_scenario_gaps


# --------------------------------------------------------------------- why-absent diagnostics

TRAIT_DIAGNOSIS_CAVEAT = (
    "Manifest-only diagnostic: counts are derived solely from the ipa / "
    "language / filename fields recorded in this manifest and from the "
    "segmenter applied to those recorded strings. This layer cannot see "
    "G2P, tokenizer or filter effects beyond what the manifest records: "
    "absent-from-manifest is not proof of absent-from-source-audio, and "
    "present-in-manifest says nothing about upstream transcription."
)
TRAIT_DIAGNOSIS_DEFINITIONS = {
    "scope": "JSON-object rows with a non-empty string ipa and language; raw layers count those rows even if segmentation later fails or the row would not be 'used'.",
    "raw_substring_occurrences": "Exact occurrences of the trait string in the verbatim manifest ipa (str.count), before segmenter NFC/g-canonicalisation.",
    "raw_character_occurrences": "Same count when the trait is a single character; 0 for multi-character traits (use the substring layer).",
    "after_stress_strip_substring_occurrences": "Sum over segmented tokens of trait occurrences in the stress-stripped segment key.",
    "tokens_matching_trait": "Segmented tokens matching the trait by segment-key substring, or modifier name, or modifier character, or base key / parsed base, or unknown character.",
    "tokens_surviving_as_base": "Matching tokens whose parsed base_key is not None (they survive segmentation as a base segment).",
    "tokens_unknown": "Matching tokens with no base but at least one unknown symbol.",
    "tokens_non_base_other": "Matching tokens with no base and no unknown symbol (e.g. a standalone spacing modifier/punctuation token).",
}


def _validate_trait(trait: Any) -> str:
    if not isinstance(trait, str):
        raise TypeError("diagnose trait must be a string")
    if not trait.strip():
        raise ValueError("diagnose trait must be a non-empty string")
    if any(ch.isspace() for ch in trait):
        raise ValueError("diagnose trait must not contain whitespace")
    return trait


def _new_trait_diag() -> dict[str, Any]:
    return {
        "rows_with_ipa_and_language": 0,
        "rows_segmented": 0,
        "rows_used_equivalent": 0,
        "raw_substring_occurrences": 0,
        "raw_character_occurrences": 0,
        "after_stress_strip_substring_occurrences": 0,
        "segmented_tokens_total": 0,
        "tokens_containing_trait_in_segment_key": 0,
        "tokens_matching_trait": 0,
        "tokens_surviving_as_base": 0,
        "tokens_unknown": 0,
        "tokens_non_base_other": 0,
        "modifier_name_tokens": 0,
        "modifier_character_tokens": 0,
        "base_tokens": 0,
        "unknown_character_tokens": 0,
        "_matching_segment_keys": Counter(),
        "_matching_surviving_counts": Counter(),
        "_matching_unknown_counts": Counter(),
    }


def _finalize_trait_diag(diag: dict[str, Any], trait: str) -> dict[str, Any]:
    matching = diag["_matching_segment_keys"]
    surviving = diag["_matching_surviving_counts"]
    unknown = diag["_matching_unknown_counts"]
    out = {
        "rows_with_ipa_and_language": int(diag["rows_with_ipa_and_language"]),
        "rows_segmented": int(diag["rows_segmented"]),
        "rows_used_equivalent": int(diag["rows_used_equivalent"]),
        "raw_substring_occurrences": int(diag["raw_substring_occurrences"]),
        "raw_character_occurrences": int(diag["raw_character_occurrences"]),
        "after_stress_strip_substring_occurrences": int(diag["after_stress_strip_substring_occurrences"]),
        "segmented_tokens_total": int(diag["segmented_tokens_total"]),
        "tokens_containing_trait_in_segment_key": int(diag["tokens_containing_trait_in_segment_key"]),
        "tokens_matching_trait": int(diag["tokens_matching_trait"]),
        "tokens_surviving_as_base": int(diag["tokens_surviving_as_base"]),
        "tokens_unknown": int(diag["tokens_unknown"]),
        "tokens_non_base_other": int(diag["tokens_non_base_other"]),
        "modifier_name_tokens": int(diag["modifier_name_tokens"]),
        "modifier_character_tokens": int(diag["modifier_character_tokens"]),
        "base_tokens": int(diag["base_tokens"]),
        "unknown_character_tokens": int(diag["unknown_character_tokens"]),
        "matching_segment_keys": [
            {
                "segment_key": key,
                "count": int(matching[key]),
                "surviving_as_base_count": int(surviving.get(key, 0)),
                "unknown_count": int(unknown.get(key, 0)),
            }
            for key in sorted(matching)
        ],
        "summary": {
            "trait": trait,
            "present_in_raw_manifest_ipa": int(diag["raw_substring_occurrences"]) > 0,
            "present_in_manifest_layers": int(diag["raw_substring_occurrences"]) > 0
            or int(diag["modifier_name_tokens"]) > 0
            or int(diag["base_tokens"]) > 0
            or int(diag["tokens_matching_trait"]) > 0,
            "survives_as_base": int(diag["tokens_surviving_as_base"]) > 0,
            "appears_only_as_unknown": int(diag["tokens_surviving_as_base"]) == 0
            and int(diag["tokens_unknown"]) > 0,
        },
    }
    return out


def diagnose_trait_in_pool(pool_path: str | Path, trait: str) -> dict[str, Any]:
    """Why-absent diagnostic for one trait, from a manifest alone.

    MANIFEST-ONLY: this function reads only the recorded manifest rows
    (``ipa``/``language``) and applies the segmenter to those recorded
    strings. It cannot see G2P, tokenizer or filter effects beyond what
    the manifest itself records, so a zero here never proves the trait
    was absent upstream of the manifest.

    ``trait`` is a non-empty, whitespace-free string: a character
    (``ˤ``, ``q``, ``y``), a whole segment (``tˤ``), a base, or a modifier
    name (``pharyngealized``). Layers, per language and pooled: raw
    substring occurrences in the verbatim manifest IPA, occurrences after
    stress-strip in segment keys, and segmented tokens surviving as bases
    vs tokens lost as unknown/other. Raises ``OSError`` / ``ValueError``.
    """
    trait = _validate_trait(trait)
    pooled = _new_trait_diag()
    by_language: dict[str, dict[str, Any]] = {}
    file_stats = {
        "blank_lines": 0, "invalid_json_rows": 0, "non_object_rows": 0,
        "rows_missing_ipa_or_language": 0, "segmentation_failed_rows": 0,
    }
    with Path(pool_path).open(encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                file_stats["blank_lines"] += 1
                continue
            try:
                row = json.loads(line)
            except ValueError:
                file_stats["invalid_json_rows"] += 1
                continue
            if not isinstance(row, dict):
                file_stats["non_object_rows"] += 1
                continue
            ipa = row.get("ipa")
            language = row.get("language")
            if not isinstance(ipa, str) or not ipa.strip() or not isinstance(language, str) or not language.strip():
                file_stats["rows_missing_ipa_or_language"] += 1
                continue
            language = language.strip()
            lang_diag = by_language.setdefault(language, _new_trait_diag())
            for diag in (pooled, lang_diag):
                diag["rows_with_ipa_and_language"] += 1
                raw_count = ipa.count(trait)
                diag["raw_substring_occurrences"] += raw_count
                if len(trait) == 1:
                    diag["raw_character_occurrences"] += raw_count
            try:
                tokens = pc.v2.segment_utterance(ipa, pc.SEGMENTER_CONFIG)
                parts = [pc.decompose_segment(tok.text) for tok in tokens]
                parsed_bases = []
                for tok in tokens:
                    try:
                        parsed_bases.append(tuple(pc.v3.parse(tok.text).bases))
                    except Exception:
                        parsed_bases.append(())
            except Exception:
                file_stats["segmentation_failed_rows"] += 1
                continue
            used_equivalent = any(p.base_key is not None or p.unknown for p in parts)
            for diag in (pooled, lang_diag):
                diag["rows_segmented"] += 1
                if used_equivalent:
                    diag["rows_used_equivalent"] += 1
            for part, bases in zip(parts, parsed_bases):
                segment_key = part.segment_key
                in_key = trait in segment_key if segment_key else False
                is_modifier_name = trait in part.modifiers
                is_modifier_char = any(ch == trait for ch, _name in part.modifier_pairs)
                is_base = part.base_key == trait or trait in bases
                is_unknown_char = trait in part.unknown
                matching = in_key or is_modifier_name or is_modifier_char or is_base or is_unknown_char
                for diag in (pooled, lang_diag):
                    diag["segmented_tokens_total"] += 1
                    if segment_key:
                        diag["after_stress_strip_substring_occurrences"] += segment_key.count(trait)
                    if in_key:
                        diag["tokens_containing_trait_in_segment_key"] += 1
                    if is_modifier_name:
                        diag["modifier_name_tokens"] += 1
                    if is_modifier_char:
                        diag["modifier_character_tokens"] += 1
                    if is_base:
                        diag["base_tokens"] += 1
                    if is_unknown_char:
                        diag["unknown_character_tokens"] += 1
                    if matching:
                        diag["tokens_matching_trait"] += 1
                        diag["_matching_segment_keys"][segment_key] += 1
                        if part.base_key is not None:
                            diag["tokens_surviving_as_base"] += 1
                            diag["_matching_surviving_counts"][segment_key] += 1
                        elif part.unknown:
                            diag["tokens_unknown"] += 1
                            diag["_matching_unknown_counts"][segment_key] += 1
                        else:
                            diag["tokens_non_base_other"] += 1
    return {
        "trait": trait,
        "status": "computed",
        "scope": "manifest_only",
        "layer_scope": "manifest_only",
        "description": TRAIT_DIAGNOSIS_CAVEAT,
        "caveat": TRAIT_DIAGNOSIS_CAVEAT,
        "definitions": dict(TRAIT_DIAGNOSIS_DEFINITIONS),
        **file_stats,
        "pooled": _finalize_trait_diag(pooled, trait),
        "by_language": {
            lang: _finalize_trait_diag(by_language[lang], trait) for lang in sorted(by_language)
        },
    }


diagnose_trait = diagnose_trait_in_pool
why_absent_diagnosis = diagnose_trait_in_pool


def _coverage_layers(pool_summary: dict[str, Any], exposure: dict[str, Any], scenarios_block: dict[str, Any] | None = None) -> dict[str, Any]:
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
            "cumulative_scenarios": (
                {
                    "status": "computed",
                    "original_base_path": scenarios_block["original_base_path"],
                    "stage_count": len(scenarios_block["stages"]),
                    "final_new_segment_count_vs_original_base": scenarios_block["final_cumulative"]["new_segment_count_vs_original_base"],
                    "final_new_combo_count_vs_original_base": scenarios_block["final_cumulative"]["new_combo_count_vs_original_base"],
                    "final_new_modifier_host_count_vs_original_base": scenarios_block["final_cumulative"]["new_modifier_host_count_vs_original_base"],
                    "duplicate_filename_rows_dropped": scenarios_block["dedup"]["duplicate_filename_rows_dropped"],
                }
                if scenarios_block is not None
                else {
                    "status": "not_computed",
                    "original_base_path": None,
                    "stage_count": 0,
                    "final_new_segment_count_vs_original_base": None,
                    "final_new_combo_count_vs_original_base": None,
                    "final_new_modifier_host_count_vs_original_base": None,
                    "duplicate_filename_rows_dropped": None,
                }
            ),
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
    scenarios: Any = None,
    scenario_paths: Any = None,
    diagnose_trait: str | None = None,
    top_n: int = TOP_NGRAM_N,
) -> dict[str, Any]:
    """Build the full dataset-card profile dict for one pool (+ optional base).

    ``provenance`` is a mapping over ``PROVENANCE_FIELDS`` (see
    ``provenance_block``). Exposure parameters may be passed as an
    ``exposure`` mapping (``steps``/``batch_size``/``donor_share``) or as the
    three keyword arguments; all three or none. ``scenarios`` (alias
    ``scenario_paths``) is an iterable of additional pool paths merged in
    order AFTER ``base_path`` for the cumulative-scenario block; it
    requires a base. ``diagnose_trait`` adds the manifest-only trait
    diagnosis (see ``diagnose_trait_in_pool``). Raises ``OSError`` for a
    missing/unreadable manifest and ``ValueError`` for invalid parameters.
    """
    if scenarios is not None and scenario_paths is not None:
        raise ValueError("pass scenario pools as scenarios or scenario_paths, not both")
    raw_scenarios = scenarios if scenarios is not None else scenario_paths
    if raw_scenarios is None:
        scenario_added: list[Any] | None = None
    elif isinstance(raw_scenarios, (str, Path)):
        scenario_added = [raw_scenarios]
    else:
        scenario_added = list(raw_scenarios)
    if scenario_added is not None and base_path is None:
        raise ValueError("scenarios require a base pool (base_path)")
    validated_trait = _validate_trait(diagnose_trait) if diagnose_trait is not None else None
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

    pooled_context = _finalize_context_raw(extra["context_pooled_raw"])
    context_by_language = {
        lang: _finalize_context_raw(raw)
        for lang, raw in sorted(extra["context_by_language_raw"].items())
    }
    context_block: dict[str, Any] = {
        "description": (
            "Context coverage on used rows: nearest-vowel contexts for "
            "consonant tokens, phonotactic/segment positions, and the "
            "tone-marker inventory. Definitions are fixed in "
            "CONTEXT_DEFINITIONS."
        ),
        "definitions": dict(CONTEXT_DEFINITIONS),
        "vowel_class_source": VOWEL_CLASS_SOURCE,
        "pooled": pooled_context,
        "by_language": context_by_language,
        "tone_inventory": {
            "description": CONTEXT_DEFINITIONS["tone_inventory"],
            "pooled": pooled_context["tone_inventory"],
            "by_language": {
                lang: context_by_language[lang]["tone_inventory"]
                for lang in sorted(context_by_language)
            },
        },
    }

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
        lang_context = context_by_language.get(lang)
        lang_summary["context_coverage"] = lang_context
        lang_summary["tone_inventory"] = (
            lang_context["tone_inventory"] if lang_context is not None else None
        )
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

    scenarios_block: dict[str, Any] | None = None
    if scenario_added is not None:
        scenarios_block = build_scenario_gaps(base_path, scenario_added)
    trait_block: dict[str, Any] | None = None
    if validated_trait is not None:
        trait_block = diagnose_trait_in_pool(pool_path, validated_trait)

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
        "coverage_layers": _coverage_layers(pool_summary, exposure_block, scenarios_block),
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
            "context_coverage": context_block,
        },
        "gap_vs_base": gap,
        "cumulative_scenarios": scenarios_block,
        "context_coverage": context_block,
        "trait_diagnosis": trait_block,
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
        "Not measured by this tool (`not_measured_by_this_tool`). Demonstrated "
        "acoustic competence requires calibrated evaluation of a trained model "
        "on real/generated speech; nothing in this card (theoretical, "
        "annotated, cumulative-scenario, or expected-exposure layers) implies "
        "demonstrated competence."
    )
    lines.append("")
    lines.append("### Cumulative scenarios across the annotated layer")
    lines.append("")
    scenario_summary = layers.get("annotated", {}).get("cumulative_scenarios") or {}
    scenarios_block = profile.get("cumulative_scenarios")
    if scenarios_block is not None:
        lines.append(
            "The four layers above stay distinct. Within the *annotated* "
            "layer, cumulative scenarios merge pools in the given order "
            "after the original base (deduped by filename, first wins) and "
            "report, per stage, cumulative new segments/combos/hosts vs "
            f"the ORIGINAL base plus each pool's incremental gain: final "
            f"cumulative gains are {scenario_summary.get('final_new_segment_count_vs_original_base')} "
            f"new segments, {scenario_summary.get('final_new_combo_count_vs_original_base')} "
            f"new (base, modifier) combos and "
            f"{scenario_summary.get('final_new_modifier_host_count_vs_original_base')} "
            f"new modifier hosts, with "
            f"{scenario_summary.get('duplicate_filename_rows_dropped')} duplicate-"
            "filename rows dropped during merging (full per-stage table in "
            "'Cumulative scenarios' below). This is still annotated "
            "coverage, not expected exposure and not demonstrated competence."
        )
    else:
        lines.append(
            "No cumulative scenarios were supplied, so the annotated layer "
            "above describes this pool alone. Supply `--scenarios BASE "
            "POOL1 ...` (or `scenarios=` in the API) to see how annotated "
            "coverage accumulates pool by pool against the original base; "
            "theoretical representability, expected exposure and "
            "demonstrated competence (`not_measured_by_this_tool`) remain "
            "separate layers regardless."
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

    lines.append("## Cumulative scenarios")
    lines.append("")
    scenarios_block = profile.get("cumulative_scenarios")
    if scenarios_block is None:
        lines.append(
            "No cumulative scenarios supplied. Supply `--scenarios BASE "
            "POOL1 POOL2 ...` (merging in the given order after the "
            "original base, deduped by filename) or `--base "
            "BASE,POOL1,POOL2 ...` to report per-stage cumulative gains "
            "vs the original base and each pool's incremental gain."
        )
        lines.append("")
    else:
        lines.append(scenarios_block["description"])
        lines.append("")
        stage_rows = []
        for stage in scenarios_block["stages"]:
            added = stage["added_pool_path"]
            stage_rows.append([
                stage["stage"],
                Path(added).name if added else "(original base)",
                stage["rows_used_cumulative"],
                stage["new_segment_count_vs_original_base"],
                stage["incremental_new_segment_count"],
                stage["new_combo_count_vs_original_base"],
                stage["incremental_new_combo_count"],
                stage["new_modifier_host_count_vs_original_base"],
                stage["incremental_new_modifier_host_count"],
                stage["merge_cumulative"]["duplicate_filename_rows_dropped"],
            ])
        lines.extend(
            _md_table(
                [
                    "Stage", "Added pool", "Rows used (cum.)",
                    "New segments vs original base", "Incremental new segments",
                    "New combos vs original base", "Incremental new combos",
                    "New hosts vs original base", "Incremental new hosts",
                    "Duplicate filenames dropped (cum.)",
                ],
                stage_rows,
            )
        )
        lines.append("")
        lines.append(
            "Duplicate-filename rows dropped in total: "
            f"{scenarios_block['dedup']['duplicate_filename_rows_dropped']}"
            + (
                f" ({', '.join(scenarios_block['dedup']['duplicate_filenames'])})"
                if scenarios_block["dedup"]["duplicate_filenames"]
                else ""
            )
            + "."
        )
        lines.append("")

    lines.append("## Context coverage")
    lines.append("")
    context_block = profile.get("context_coverage") or inventory.get("context_coverage")
    if context_block is None:
        lines.append("Context coverage not computed in this profile.")
        lines.append("")
    else:
        lines.append(context_block["description"])
        lines.append("")
        lines.append(
            "Vowel context is the nearest vowel token within the same word "
            "on each side of a consonant token (`none` if there is no vowel "
            "on that side); class labels are `<height>/<backness>`. "
            "Phonotactic positions (consonant tokens only) use the "
            "precedence onset > intervocalic > final > coda > other (see "
            "the JSON `definitions`)."
        )
        lines.append("")
        pooled_ctx = context_block["pooled"]
        lines.append("### Vowel contexts for consonant tokens (pooled)")
        lines.append("")
        lines.extend(
            _md_table(
                ["Measure", "Value"],
                [
                    ["Consonant tokens", pooled_ctx["consonant_token_count"]],
                    ["Vowel tokens", pooled_ctx["vowel_token_count"]],
                    ["Mixed tokens", pooled_ctx["mixed_token_count"]],
                    ["Unknown tokens (in sequences)", pooled_ctx["unknown_token_count"]],
                ],
            )
        )
        lines.append("")
        for label, key in (
            ("Prev-vowel context", "prev_vowel_context_counts"),
            ("Next-vowel context", "next_vowel_context_counts"),
            ("Prev/next vowel context", "prev_next_vowel_context_counts"),
        ):
            lines.append(f"{label} counts (`height/backness` or `none`):")
            lines.append("")
            rows = [[name, count] for name, count in sorted(pooled_ctx[key].items())]
            if rows:
                lines.extend(_md_table(["Vowel context", "Consonant tokens"], rows))
            else:
                lines.append("None.")
            lines.append("")
        lines.append("### Phonotactic positions (consonant tokens, pooled)")
        lines.append("")
        lines.extend(
            _md_table(
                ["Position", "Consonant tokens"],
                [
                    [label, pooled_ctx["phonotactic_position_counts"][label]]
                    for label in ("onset", "intervocalic", "coda", "final", "other")
                ],
            )
        )
        lines.append("")
        lines.append("Segment positions (all word-sequence tokens, pooled):")
        lines.append("")
        lines.extend(
            _md_table(
                ["Segment position", "Tokens"],
                [
                    [label, pooled_ctx["segment_position_counts"][label]]
                    for label in ("singleton", "word_initial", "word_final", "medial")
                ],
            )
        )
        lines.append("")
        lines.append("### Tone inventory")
        lines.append("")
        lines.append(context_block["tone_inventory"]["description"])
        lines.append("")
        tone_pooled = context_block["tone_inventory"]["pooled"]
        if tone_pooled["markers"]:
            lines.extend(
                _md_table(
                    ["Marker", "Name", "Kind", "Count"],
                    [
                        [m["character"], m["name"], m["kind"], m["count"]]
                        for m in tone_pooled["markers"]
                    ],
                )
            )
        else:
            lines.append("No tone markers in this pool.")
        lines.append("")
        tone_lang_rows = []
        for lang in sorted(context_block["tone_inventory"]["by_language"]):
            tone_lang = context_block["tone_inventory"]["by_language"][lang]
            marker_text = ", ".join(
                f"{m['character']}: {m['count']}" for m in tone_lang["markers"]
            ) or "none"
            tone_lang_rows.append(
                [lang, tone_lang["distinct_marker_count"], tone_lang["total_marker_count"], marker_text]
            )
        if tone_lang_rows:
            lines.append("Tone markers by language:")
            lines.append("")
            lines.extend(
                _md_table(
                    ["Language", "Distinct tone markers", "Total tone markers", "Markers"],
                    tone_lang_rows,
                )
            )
            lines.append("")

    lines.append("## Why-absent diagnostics")
    lines.append("")
    trait_block = profile.get("trait_diagnosis")
    if trait_block is None:
        lines.append(
            "No trait diagnosis requested. Supply `--diagnose-trait "
            "TRAIT` (e.g. `ˤ`, `q`, `y`, or a modifier name) to report, "
            "per language, raw occurrences, occurrences after "
            "stress-strip, and tokens surviving as bases vs unknown. "
            "That diagnostic is manifest-only and cannot see G2P, "
            "tokenizer or filter effects beyond what the manifest records."
        )
        lines.append("")
    else:
        lines.append(f"Trait: `{trait_block['trait']}`. {trait_block['caveat']}")
        lines.append("")
        pooled_diag = trait_block["pooled"]
        lines.extend(
            _md_table(
                ["Layer (pooled)", "Count"],
                [
                    ["Rows with ipa and language", pooled_diag["rows_with_ipa_and_language"]],
                    ["Rows segmented", pooled_diag["rows_segmented"]],
                    ["Rows used-equivalent", pooled_diag["rows_used_equivalent"]],
                    ["Raw substring occurrences", pooled_diag["raw_substring_occurrences"]],
                    ["Raw character occurrences", pooled_diag["raw_character_occurrences"]],
                    ["After stress-strip occurrences", pooled_diag["after_stress_strip_substring_occurrences"]],
                    ["Segmented tokens total", pooled_diag["segmented_tokens_total"]],
                    ["Tokens containing trait in segment key", pooled_diag["tokens_containing_trait_in_segment_key"]],
                    ["Tokens matching trait", pooled_diag["tokens_matching_trait"]],
                    ["Tokens surviving as base", pooled_diag["tokens_surviving_as_base"]],
                    ["Tokens unknown", pooled_diag["tokens_unknown"]],
                    ["Tokens non-base other", pooled_diag["tokens_non_base_other"]],
                ],
            )
        )
        lines.append("")
        diag_lang_rows = [
            [
                lang,
                trait_block["by_language"][lang]["raw_substring_occurrences"],
                trait_block["by_language"][lang]["after_stress_strip_substring_occurrences"],
                trait_block["by_language"][lang]["tokens_surviving_as_base"],
                trait_block["by_language"][lang]["tokens_unknown"],
            ]
            for lang in sorted(trait_block["by_language"])
        ]
        if diag_lang_rows:
            lines.append("Per-language layers:")
            lines.append("")
            lines.extend(
                _md_table(
                    ["Language", "Raw", "After stress-strip", "Surviving as base", "Unknown"],
                    diag_lang_rows,
                )
            )
            lines.append("")
        if pooled_diag["matching_segment_keys"]:
            lines.append("Matching segment keys (pooled):")
            lines.append("")
            lines.extend(
                _md_table(
                    ["Segment key", "Count", "Surviving as base", "Unknown"],
                    [
                        [
                            entry["segment_key"] or "(empty)",
                            entry["count"],
                            entry["surviving_as_base_count"],
                            entry["unknown_count"],
                        ]
                        for entry in pooled_diag["matching_segment_keys"]
                    ],
                )
            )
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
    scenarios_block = profile.get("cumulative_scenarios")
    lines.append(
        "- Cumulative scenarios: "
        + (
            f"{len(scenarios_block['stages'])} stage(s) from `{_md_cell(scenarios_block['original_base_path'])}`"
            if scenarios_block is not None
            else "none supplied"
        )
    )
    trait_block = profile.get("trait_diagnosis")
    lines.append(
        "- Trait diagnosis (manifest-only): "
        + (f"`{_md_cell(trait_block['trait'])}`" if trait_block is not None else "none requested")
    )
    lines.append("")
    return "\n".join(lines)


def write_markdown(profile: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.write_text(render_markdown(profile), encoding="utf-8")
    return out_path


# --------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "pool", nargs="?", type=Path,
        help="pool manifest JSONL to profile (omit only with --scenarios)",
    )
    parser.add_argument(
        "--base", "--base-pool", dest="base_pool", type=str,
        help=(
            "base pool manifest for gap analysis; a comma-separated list "
            "BASE,POOL1,POOL2 merges pools in order for cumulative "
            "scenarios (use --scenarios for paths containing commas)"
        ),
    )
    parser.add_argument(
        "--scenarios", nargs="+", type=Path, metavar="PATH",
        help=(
            "cumulative-scenario mode: BASE POOL1 POOL2 ... merged in the "
            "given order after the original base; no positional POOL and "
            "no --base may be given. The main card profiles the last "
            "scenario pool against the base pool."
        ),
    )
    parser.add_argument(
        "--diagnose-trait", dest="diagnose_trait",
        help="why-absent diagnostic for one trait (manifest-only), e.g. ˤ, q, y or a modifier name",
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

    # Resolve pool / base / scenarios into (pool_path, base_path, added pools).
    pool_path: Path | None = args.pool
    base_path: Path | None = None
    scenario_added: list[Path] | None = None
    if args.scenarios is not None and args.base_pool is not None:
        parser.error("--scenarios and --base cannot be given together")
    if args.scenarios is not None:
        if args.pool is not None:
            parser.error(
                "--scenarios includes the base and added pools; "
                "omit the positional POOL with --scenarios"
            )
        if len(args.scenarios) < 2:
            parser.error("--scenarios requires at least BASE and one added pool")
        base_path = args.scenarios[0]
        scenario_added = list(args.scenarios[1:])
        pool_path = args.scenarios[-1]
    elif args.base_pool is not None:
        base_parts = [part.strip() for part in args.base_pool.split(",") if part.strip()]
        if not base_parts:
            parser.error("--base requires at least one pool path")
        base_path = Path(base_parts[0])
        if len(base_parts) > 1:
            scenario_added = [Path(p) for p in base_parts[1:]]
    if pool_path is None:
        parser.error("give POOL, or --scenarios BASE POOL1 ...")
    assert pool_path is not None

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
            pool_path,
            base_path,
            provenance=provenance,
            exposure_steps=args.exposure_steps,
            batch_size=args.batch_size,
            donor_share=args.donor_share,
            scenarios=scenario_added,
            diagnose_trait=args.diagnose_trait,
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

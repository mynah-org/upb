#!/usr/bin/env python3
"""Labelled phonetic challenge panels from manifest(s) -- pure CPU, stdlib + ``upbn`` only.

Problem: evaluation panels for compositionality / EOS / prosody work need rows that are
*labelled by construction* (what contrast they probe, and whether the IPA is real or
constructed), instead of ad-hoc file lists. This tool emits such panels from ordinary
pool manifests (JSONL rows carrying ``ipa`` plus ``language``/``filename``/``speaker``/
``duration``/``text`` when present) under four modes. Every emitted row is tagged with
``stratum`` and ``reliability`` plus a ``challenge`` detail object, a ``length_bucket``
and a ``stress_stratum`` (see Schema below). Nothing is selected by a model output.

Modes (select with repeated ``--mode``):

* ``minimal_pairs`` -- REAL rows only. Two rows whose encoder-segment sequences
  (``upbn.phonetics_v2`` with ``SegmenterConfig(stress="attach", keep_punctuation=True,
  feature_version=2)``, stress-stripped via ``base_segment_key``, pure-punctuation
  tokens excluded) have equal length and differ in exactly one position form a pair; both
  rows are emitted with a shared top-level ``pair_id`` and, per row, the differing flat
  position and segments in ``challenge``. Segments are the encoder's (a tied affricate
  ``t͡ʃ`` is ONE segment; untied ``tʃ`` is two), never substrings -- the same plain-twin
  philosophy as ``experiments/r9/next/build_twin_panel.py``.
* ``unseen_combos`` -- REAL rows containing a ``(base, modifier)`` combo named by
  ``--holdout-combo BASE|MODIFIER`` (repeatable; semantics mirror
  ``dataset_selection.py``: modifier is a *name*, an unambiguous single glyph is
  translated to its name). ``--exclude-manifest`` is required and the tool FAILS CLOSED
  (exit 3, nothing written) if any requested combo occurs in the exclusion manifest:
  an "unseen" combo that the exclusion data contains is not unseen.
* ``synthetic_ipa`` -- CONSTRUCTED IPA strings, reliability
  ``SYNTHETIC_IPA_DIAGNOSTIC_ONLY``. Sub-strata (the ``stratum`` value):
  ``synthetic_minimal_pair`` (one segment of a real row substituted by another base
  segment), ``synthetic_unseen_combo`` (a modifier glyph grafted onto a host that never
  carries that ``(base, modifier)`` combo in the base manifests),
  ``synthetic_ood`` (a substitution that creates a within-word biphone absent from the
  base biphone set), ``synthetic_stress_pause`` (inserted ``ˈ``/``ˌ`` stress or a pause
  punctuation mark -- insertion is allowed ONLY in this mode and is labelled).
  **Status: Experimental.** Synthetic rows are scoreable only where a calibrated
  evaluator exists for the stratum; until such evaluators exist the real-row modes
  (``minimal_pairs``, ``unseen_combos``, ``prompt_pairs``) are the near-term instrument
  (Neon review: defer synthetic scoring). The mode is kept, and the CLI warns on
  stderr whenever it is selected, so an accidental synthetic panel cannot pass quietly.
* ``prompt_pairs`` -- REAL rows: voice-prompt invariance. Each eligible contrast row
  (requires ``filename``/``language``/``audio``/``ipa``/``speaker``, the generation
  manifest convention below) is emitted once per prompt condition
  (``donor`` / ``parent`` / ``unseen_speaker``), with the prompt fields replaced by a
  deterministic donor drawn from the matching ``--prompt-pool`` manifest:
  language-matched for ``donor``/``unseen_speaker``, cross-language for
  ``parent`` (a parent-trained voice used only as a voice prompt); the target
  ``audio``/``ipa`` never change. Stratum ``prompt_pair``,
  reliability ``REAL_ROW``. See "Prompt-pair conventions" below.

Reliability partitioning (documented choice): REAL_ROW rows go to ``--out``;
SYNTHETIC_IPA_DIAGNOSTIC_ONLY rows go to a SEPARATE file (``--synthetic-out``, default
``<out>.synthetic.jsonl``) and are never mixed into the real panel or its counts. The
report counts both files separately. Synthetic rows are minimal by construction
(``filename``/``ipa``/``language`` when known, plus tags and provenance in
``challenge.source``): audio-bearing fields (``audio``, ``file``, ``wav_file``,
``path``, ``prompt_audio``, ``text``) are dropped because a constructed IPA has no
recording and its source text no longer matches.

Prompt-pair conventions (confirmed in code, not invented): generation manifest rows
carry ``filename``, ``audio`` (target), ``prompt_audio``, ``ipa``, ``language``,
``speaker`` and optionally ``prompt_ipa``/``prompt_text``/``self_prompt``/``split``
(``experiments/prosody/build_prompt_variants.py`` ``load_rows``); the evaluator's
``select_prompt`` (``scripts/eval_upb_native.py``) rejects a prompt that is the target
recording, a self-split that overlaps the target, or a ``prompt_ipa`` equal to the
target ``ipa``, and ``assign_prompts`` recomputes ``prompt_policy`` at generation time.
Derived swap rows in ``build_prompt_variants`` set ``prompt_variant``,
``prompt_original_audio``, ``prompt_donor_filename``, ``prompt_donor_speaker`` and
``self_prompt=False``, and drop ``split``/``prompt_ipa``/``prompt_text``/
``prompt_duration``/``prompt_policy``. ``prompt_pairs`` mirrors exactly that: per
(contrast row, condition) the emitted row copies the contrast row verbatim except
``prompt_audio`` (and ``prompt_ipa``/``prompt_text`` when the donor row carries them
and they pass the ``prompt_shares_target_text`` guard), sets the donor fields above
with ``prompt_variant="prompt_pair_<condition>"``, sets ``self_prompt=False``, and
pops ``split``/``prompt_duration``/``prompt_policy``. Donor admissibility mirrors the
swap guards: same ``language``; donor ``prompt_audio`` is not the target ``audio``
path; donor ``prompt_ipa`` (if present) differs from the target ``ipa``. The pick is
deterministic and seeded (``sha256(seed‖prompt_pair‖condition‖row-id)`` modulo the
sorted candidate list, in the spirit of ``assign_prompts``). ``--prompt-pool`` pools
must supply ``prompt_audio``+``speaker``+``language`` per row; the ``unseen`` pool's
speakers must be DISJOINT from every speaker in the contrast manifests (fail closed,
exit 3). A (row, condition) with no admissible donor is skipped and counted in the
report, never silently substituted. LIMIT: unlike ``build_prompt_variants`` this tool
reads no audio, so donor *cleanliness* (leading/trailing silence) is NOT verified --
run the STIT/stage0 audio QC separately before treating a prompt_pair panel as clean.

Strata tags on every emitted row:

* ``length_bucket`` -- segment-count bucket. Default: tertile edges of the base rows'
  sequence lengths; ``--length-buckets 5,10`` overrides with explicit increasing
  edges. Labels are ``le<edge>`` per edge plus ``gt<last-edge>`` (``all`` when the
  base pool is empty).
* ``stress_stratum`` -- ``stress+pause`` / ``stress`` / ``pause`` / ``none`` from marks
  actually present in the row's ``ipa``/``text`` (``ˈ``/``ˌ`` for stress, any
  ``phonetics_v2.PUNCTUATION`` char for pause). ``--stress-stratum`` restricts the REAL
  modes to marked rows only; unmarked rows are never silently submitted as marked.

Caps and determinism: ``--max-per-stratum N`` caps emitted units per stratum (pairs for
``minimal_pairs``, (row, condition) triples for ``prompt_pairs``, rows otherwise).
Sampling is deterministic and model-independent:
candidates are ordered by ``sha256("<seed>\\x00<stratum>\\x00<row-id>")`` (row id =
source path, line number, filename) and the first N are taken; reruns with the same seed
and inputs are byte-identical. Outputs refuse to overwrite (exit 6), are written
atomically via ``<path>.tmp`` + ``os.replace``, with sorted JSON keys and no timestamps.

Schema of emitted panel rows: the original manifest row verbatim (real modes), with
``stratum``, ``reliability``, ``length_bucket``, ``stress_stratum``, ``segment_count``
and ``challenge`` set/overwritten (plus top-level ``pair_id`` for minimal pairs).
``challenge`` always carries ``mode``; minimal pairs add ``diff_position``,
``segment``, ``partner_segment``, ``partner_filename``; unseen combos add
``matched_combos``; prompt pairs add ``prompt_condition`` and a ``donor`` record;
synthetic rows add ``subtype``, ``source`` and subtype details
(``original_segment``/``replacement_segment``, ``grafted_combo``/``glyph``,
``broken_biphone``, ``inserted_marks`` as applicable).

Limits and confounders: minimal-pair detection is over flat utterance segment sequences
(word boundaries are recorded in ``challenge`` details via word index where relevant but
do not block a pair); punctuation tokens are excluded from sequences, so two rows
differing only in punctuation are identical, not a pair. Tertile edges are computed on
the base rows, so small fixtures give coarse buckets. Synthetic strings are diagnostic
probes: they have no audio, no verified phonotactics beyond the stated biphone/combo
absence, and must never be counted as real-speech evidence. Combo identity follows
``phonetic_coverage``/``dataset_selection`` conventions (modifier *names*; tied tokens
have a multi-base key joined with U+0361; stress/tone are suprasegmentals, not combos).

CLI:
  ``challenge_generator.py MANIFEST[... ] --mode minimal_pairs --mode unseen_combos
  --holdout-combo t|pharyngealized --exclude-manifest EXCL.jsonl
  --mode synthetic_ipa --max-per-stratum 50 --seed 0 --out panel.jsonl
  --report report.json [--synthetic-out SYN.jsonl] [--stress-stratum]
  [--length-buckets 5,10]
  --mode prompt_pairs --prompt-pool donor=D.jsonl --prompt-pool parent=P.jsonl
  --prompt-pool unseen=U.jsonl`` (pool values may also be given space-separated in
one quoted ``--prompt-pool 'donor=D parent=P unseen=U'``)

Exit codes: 0 written (possibly empty -- an empty yield is reported, not hidden);
2 usage (argparse); 3 fail-closed refusal (holdout combo present in the exclusion
manifest, or unseen-pool speaker overlapping a contrast-manifest speaker);
6 an output path already exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from upbn import phonetics_v2 as v2  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402

SCHEMA = "upb-challenge-generator/1"
SEGMENTER_CONFIG = v2.SegmenterConfig(stress="attach", keep_punctuation=True, feature_version=2)
MODES = ("minimal_pairs", "unseen_combos", "synthetic_ipa", "prompt_pairs")
PROMPT_CONDITIONS = ("donor", "parent", "unseen_speaker")
REAL_ROW = "REAL_ROW"
SYNTHETIC_IPA = "SYNTHETIC_IPA_DIAGNOSTIC_ONLY"
SYNTHETIC_IPA_DIAGNOSTIC_ONLY = SYNTHETIC_IPA
_TIE = "͡"  # U+0361, canonical joiner for multi-base (tied) tokens, as in phonetic_coverage
_STRESS_CHARS = ("ˈ", "ˌ")
_AUDIO_DROP_KEYS = ("audio", "file", "wav_file", "path", "prompt_audio", "text")

__all__ = [
    "SCHEMA", "SEGMENTER_CONFIG", "MODES", "REAL_ROW", "SYNTHETIC_IPA",
    "SYNTHETIC_IPA_DIAGNOSTIC_ONLY",
    "ChallengeError", "SegmentParts", "decompose_segment", "parse_holdout_combo",
    "normalise_holdout_combos", "load_manifest", "load_pool",
    "minimal_pairs", "select_unseen_combos", "synthetic_ipa_rows",
    "parse_prompt_pool_args", "select_prompt_pairs", "PROMPT_CONDITIONS",
    "build_panel", "main",
]


class ChallengeError(ValueError):
    """Fail-closed refusal (e.g. a holdout combo occurring in the exclusion manifest)."""


# --------------------------------------------------------------- segmentation
# Combo decomposition mirrors experiments/prosody/phonetic_coverage.py exactly
# (single parsed base, or tie-joined multi-base key; modifier *names* from spacing/
# combining markers with tone excluded; U+1D51 context rule), reusing the upbn tables
# rather than copying them. dataset_selection.py computes the same combos on the same
# conventions, so a --holdout-combo here names the same combo there.

@dataclass(frozen=True)
class SegmentParts:
    segment_key: str  # stress-stripped token text
    base_key: str | None  # None for punctuation/stress/unknown-only tokens
    modifiers: tuple[str, ...]  # sorted modifier names on this token
    modifier_pairs: tuple[tuple[str, str], ...]  # sorted (character, name) pairs
    unknown: tuple[str, ...]  # sorted unknown characters


def _modifier_pairs(segment_text: str, parsed: Any) -> set[tuple[str, str]]:
    is_click = any(
        "click" in v2.BASES_V2.get(b, {}).get("manner", []) for b in parsed.bases
    )
    pairs: set[tuple[str, str]] = set()
    for ch in unicodedata.normalize("NFD", segment_text):
        name: str | None = None
        if ch == "ᵑ":
            name = "click_nasal" if is_click else "prenasalized"
        elif ch == "ᶢ":
            name = "voiced_diacritic"
        elif ch in v2.SPACING_MODIFIERS:
            name = v2.SPACING_MODIFIERS[ch]
        elif ch in v2.COMBINING:
            candidate = v2.COMBINING[ch]
            if candidate not in v3.TONE_MARKS:
                name = candidate
        if name is not None:
            pairs.add((ch, name))
    return pairs


def decompose_segment(segment_text: str) -> SegmentParts:
    parsed = v3.parse(segment_text)
    base_key: str | None = None
    if parsed.bases:
        base_key = parsed.bases[0] if len(parsed.bases) == 1 else _TIE.join(parsed.bases)
    pairs: set[tuple[str, str]] = _modifier_pairs(segment_text, parsed) if base_key else set()
    return SegmentParts(
        segment_key=v2.base_segment_key(segment_text),
        base_key=base_key,
        modifiers=tuple(sorted({name for _ch, name in pairs})),
        modifier_pairs=tuple(sorted(pairs)),
        unknown=tuple(sorted(set(parsed.unknown))),
    )


def _modifier_glyph_for_name() -> dict[str, str]:
    """Deterministic name -> glyph map (smallest codepoint wins), for grafting."""
    glyphs: dict[str, str] = {}
    for ch, name in list(v2.SPACING_MODIFIERS.items()) + list(v2.COMBINING.items()):
        if name in v3.TONE_MARKS:
            continue
        if name not in glyphs or ord(ch) < ord(glyphs[name]):
            glyphs[name] = ch
    glyphs.setdefault("click_nasal", "ᵑ")
    glyphs.setdefault("prenasalized", "ᵑ")
    glyphs.setdefault("voiced_diacritic", "ᶢ")
    return glyphs


# ------------------------------------------------------------------- holdouts

def parse_holdout_combo(value: Any) -> tuple[str, str]:
    """Parse ``BASE|MODIFIER`` (or a 2-sequence) into a ``(base, modifier)`` pair."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ChallengeError(f"holdout combo must have base and modifier: {value!r}")
        base, modifier = value
    elif isinstance(value, str):
        text = value.strip()
        if text.count("|") != 1:
            raise ChallengeError(f"holdout combo must look like BASE|MODIFIER: {value!r}")
        base, modifier = text.split("|")
    else:
        raise ChallengeError(f"holdout combo must look like BASE|MODIFIER: {value!r}")
    if not isinstance(base, str) or not isinstance(modifier, str):
        raise ChallengeError(f"holdout combo parts must be strings: {value!r}")
    base, modifier = base.strip(), modifier.strip()
    if not base or not modifier:
        raise ChallengeError(f"holdout combo parts must be non-empty: {value!r}")
    return base, modifier


def _representable_modifier_names() -> set[str]:
    names = set(v2.SPACING_MODIFIERS.values())
    for candidate in v2.COMBINING.values():
        if candidate not in v3.TONE_MARKS:
            names.add(candidate)
    names.update({"click_nasal", "prenasalized", "voiced_diacritic"})
    names.difference_update({"stress_primary", "stress_secondary"})
    return names


def normalise_holdout_combos(holdout_combos: Iterable[Any] | None) -> tuple[tuple[str, str], ...]:
    """Parse holdouts; translate an unambiguous single modifier glyph to its name (as dataset_selection)."""
    if holdout_combos is None:
        return ()
    if isinstance(holdout_combos, str):
        holdout_combos = [holdout_combos]
    elif (
        isinstance(holdout_combos, tuple)
        and len(holdout_combos) == 2
        and all(isinstance(x, str) for x in holdout_combos)
    ):
        holdout_combos = [holdout_combos]  # a single (base, modifier) pair
    known = _representable_modifier_names()
    glyph_to_names: dict[str, set[str]] = {}
    for ch, name in v2.SPACING_MODIFIERS.items():
        glyph_to_names.setdefault(ch, set()).add(name)
    for ch, name in v2.COMBINING.items():
        if name not in v3.TONE_MARKS:
            glyph_to_names.setdefault(ch, set()).add(name)
    glyph_to_names["ᶢ"] = {"voiced_diacritic"}
    out: list[tuple[str, str]] = []
    for value in holdout_combos:  # type: ignore[union-attr]
        base, modifier = parse_holdout_combo(value)
        if modifier not in known and len(modifier) == 1:
            names = glyph_to_names.get(modifier, set())
            if len(names) == 1:
                modifier = next(iter(names))
        out.append((base, modifier))
    return tuple(out)


# ------------------------------------------------------------------------ rows

@dataclass
class PoolRow:
    index: int  # global order among usable rows
    source: str  # manifest path as given
    line_no: int  # 1-based manifest line
    raw: dict[str, Any]
    filename: str
    language: str | None
    speaker: str | None
    ipa: str
    # per word: list of (token_text, SegmentParts) in order
    words: list[list[tuple[str, SegmentParts]]]
    sequence: tuple[str, ...]  # stress-stripped keys, punctuation tokens excluded
    sequence_word: tuple[int, ...]  # word index per sequence position
    combos: frozenset[tuple[str, str]]

    @property
    def row_id(self) -> str:
        return f"{self.source}\x00{self.line_no}\x00{self.filename}"

    @property
    def marked(self) -> bool:
        return _stress_tags(self.raw)[2] != "none"


@dataclass
class LoadedPool:
    rows: list[PoolRow]
    inputs: list[dict[str, Any]]  # per-manifest accounting for the report


def _row_filename(row: Mapping[str, Any], line_no: int) -> str:
    for key in ("filename", "audio", "file", "path", "id"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
    return f"row_{line_no:06d}"


def _speaker_value(row: Mapping[str, Any]) -> str | None:
    value = row.get("speaker")
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def _stress_tags(row: Mapping[str, Any]) -> tuple[bool, bool, str]:
    """(has_stress_mark, has_pause_punctuation, stress_stratum) from ipa/text as given."""
    texts = []
    for key in ("ipa", "text"):
        value = row.get(key)
        if isinstance(value, str):
            texts.append(value)
    joined = "\n".join(texts)
    has_stress = any(ch in joined for ch in _STRESS_CHARS)
    has_pause = any(ch in joined for ch in v2.PUNCTUATION)
    if has_stress and has_pause:
        stratum = "stress+pause"
    elif has_stress:
        stratum = "stress"
    elif has_pause:
        stratum = "pause"
    else:
        stratum = "none"
    return has_stress, has_pause, stratum


def _is_punct_token(parts: SegmentParts) -> bool:
    return bool(parts.segment_key) and all(ch in v2.PUNCTUATION for ch in parts.segment_key)


def load_manifest(path: str | Path, *, index_offset: int = 0) -> tuple[list[PoolRow], dict[str, Any]]:
    """Load one manifest JSONL. Bad rows are skipped with reason codes, never fatal."""
    pool_path = Path(path)
    digest = hashlib.sha256(pool_path.read_bytes()).hexdigest()
    rows: list[PoolRow] = []
    skipped: Counter = Counter()
    rows_total = 0
    with pool_path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rows_total += 1
            try:
                raw = json.loads(line)
            except ValueError:
                skipped["invalid_json"] += 1
                continue
            if not isinstance(raw, dict):
                skipped["row_not_object"] += 1
                continue
            if "ipa" not in raw:
                skipped["missing_ipa"] += 1
                continue
            ipa = raw["ipa"]
            if not isinstance(ipa, str):
                skipped["ipa_not_string"] += 1
                continue
            if not ipa.strip():
                skipped["empty_ipa"] += 1
                continue
            try:
                words: list[list[tuple[str, SegmentParts]]] = []
                for word in v2.normalize_ipa(ipa, SEGMENTER_CONFIG).split():
                    words.append([(tok, decompose_segment(tok)) for tok in v2.segment_word(word, SEGMENTER_CONFIG)])
            except Exception:
                skipped["segmentation_failed"] += 1
                continue
            flat = [part for word in words for part in (p for _t, p in word)]
            if not any(p.base_key is not None or p.unknown for p in flat):
                skipped["no_phonetic_segments"] += 1
                continue
            sequence: list[str] = []
            sequence_word: list[int] = []
            for wi, word in enumerate(words):
                for _tok, part in word:
                    if part.segment_key and not _is_punct_token(part):
                        sequence.append(part.segment_key)
                        sequence_word.append(wi)
            combos = frozenset(
                (p.base_key, modifier)  # type: ignore[arg-type]
                for p in flat if p.base_key is not None
                for modifier in p.modifiers
            )
            language = raw.get("language")
            rows.append(PoolRow(
                index=index_offset + len(rows),
                source=str(path),
                line_no=line_no,
                raw=raw,
                filename=_row_filename(raw, line_no),
                language=language.strip() if isinstance(language, str) and language.strip() else None,
                speaker=_speaker_value(raw),
                ipa=ipa,
                words=words,
                sequence=tuple(sequence),
                sequence_word=tuple(sequence_word),
                combos=combos,
            ))
    meta = {
        "path": str(path),
        "sha256": digest,
        "rows_total": rows_total,
        "rows_used": len(rows),
        "rows_skipped": int(sum(skipped.values())),
        "skipped_reasons": {k: int(skipped[k]) for k in sorted(skipped)},
    }
    return rows, meta


def load_pool(paths: Sequence[str | Path]) -> LoadedPool:
    all_rows: list[PoolRow] = []
    inputs: list[dict[str, Any]] = []
    for path in paths:
        rows, meta = load_manifest(path, index_offset=len(all_rows))
        all_rows.extend(rows)
        inputs.append(meta)
    return LoadedPool(rows=all_rows, inputs=inputs)


def _base_stats(rows: Sequence[PoolRow]) -> dict[str, Any]:
    combos: set[tuple[str, str]] = set()
    biphones: set[tuple[str, str]] = set()
    inventory: set[str] = set()
    for r in rows:
        combos.update(r.combos)
        for word in r.words:
            keys = [p.segment_key for _t, p in word if p.segment_key and not _is_punct_token(p)]
            inventory.update(
                p.segment_key for _t, p in word if p.base_key is not None
            )
            biphones.update(zip(keys, keys[1:]))
    return {"combos": combos, "biphones": biphones, "inventory": sorted(inventory)}


# ------------------------------------------------------------- length buckets

def _length_labels(edges: Sequence[int]) -> list[str]:
    if not edges:
        return ["all"]
    return [f"le{e}" for e in edges] + [f"gt{edges[-1]}"]


def _bucket_edges(lengths: Sequence[int], custom: Sequence[int] | None) -> tuple[tuple[int, ...], str]:
    if custom:
        return tuple(custom), "custom"
    if not lengths:
        return (), "tertiles"
    ordered = sorted(lengths)
    n = len(ordered)
    e1 = ordered[min(n - 1, n // 3)]
    e2 = ordered[min(n - 1, (2 * n) // 3)]
    return (e1, e2), "tertiles"


def _bucket_label(length: int, edges: Sequence[int]) -> str:
    labels = _length_labels(list(edges))
    for edge, label in zip(edges, labels):
        if length <= edge:
            return label
    return labels[-1]


def _parse_length_buckets(text: str | None) -> tuple[int, ...] | None:
    if text is None:
        return None
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        raise ChallengeError("--length-buckets needs at least one edge, e.g. 5,10")
    try:
        edges = tuple(int(p) for p in parts)
    except ValueError:
        raise ChallengeError(f"--length-buckets edges must be integers: {text!r}") from None
    if any(e < 0 for e in edges) or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ChallengeError(f"--length-buckets must be strictly increasing and >= 0: {text!r}")
    return edges


# ------------------------------------------------------------------ sampling

def _sample_key(seed: int, stratum: str, row_id: str) -> str:
    return hashlib.sha256(f"{seed}\x00{stratum}\x00{row_id}".encode("utf-8")).hexdigest()


def _cap(rows: list, stratum: str, seed: int, max_per_stratum: int | None, *, key_fn) -> list:
    if max_per_stratum is None:
        return rows
    ordered = sorted(rows, key=lambda r: (hashlib.sha256(f"{seed}\x00{stratum}\x00{key_fn(r)}".encode("utf-8")).hexdigest(), key_fn(r)))
    return ordered[:max_per_stratum]


# ------------------------------------------------------------------ real modes

def _annotate(row: PoolRow, *, stratum: str, reliability: str, edges: Sequence[int],
              challenge: dict[str, Any], out: dict[str, Any] | None = None,
              sequence_len: int | None = None, stress_raw: Mapping[str, Any] | None = None) -> dict[str, Any]:
    base = dict(row.raw) if out is None else out
    seq_len = len(row.sequence) if sequence_len is None else sequence_len
    _hs, _hp, stress_stratum = _stress_tags(stress_raw if stress_raw is not None else row.raw)
    base["stratum"] = stratum
    base["reliability"] = reliability
    base["length_bucket"] = _bucket_label(seq_len, edges) if edges else "all"
    base["stress_stratum"] = stress_stratum
    base["segment_count"] = seq_len
    base["challenge"] = challenge
    return base


def minimal_pairs(rows: Sequence[PoolRow], *, seed: int, max_per_stratum: int | None,
                  edges: Sequence[int], stress_only: bool = False) -> tuple[list[dict[str, Any]], int]:
    """All one-segment-diff pairs over ``rows``; returns (emitted rows, pairs available)."""
    eligible = [r for r in rows if r.sequence and (not stress_only or r.marked)]
    buckets: dict[tuple[Any, ...], list[PoolRow]] = {}
    for r in eligible:
        seq = r.sequence
        for pos in range(len(seq)):
            key = (len(seq), pos, seq[:pos] + seq[pos + 1:])
            buckets.setdefault(key, []).append(r)
    pairs: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    for (length, pos, context), members in buckets.items():
        by_segment: dict[str, list[PoolRow]] = {}
        for r in members:
            by_segment.setdefault(r.sequence[pos], []).append(r)
        if len(by_segment) < 2:
            continue
        segs = sorted(by_segment)
        for i, seg_a in enumerate(segs):
            for seg_b in segs[i + 1:]:
                for ra in by_segment[seg_a]:
                    for rb in by_segment[seg_b]:
                        ident = (min(ra.index, rb.index), max(ra.index, rb.index), pos)
                        if ident in seen:
                            continue
                        seen.add(ident)
                        pair_rows = sorted([ra, rb], key=lambda r: (r.filename, r.source, r.line_no))
                        digest = hashlib.sha256(json.dumps(
                            [list(context), pos, seg_a, seg_b,
                             [r.filename for r in pair_rows], [r.line_no for r in pair_rows]],
                            ensure_ascii=False).encode("utf-8")).hexdigest()
                        pairs.append({
                            "pair_id": f"mp-{digest[:16]}",
                            "pos": pos,
                            "context": context,
                            "rows": pair_rows,
                            "segs": (pair_rows[0].sequence[pos], pair_rows[1].sequence[pos]),
                        })
    available = len(pairs)
    pairs = _cap(pairs, "minimal_pairs", seed, max_per_stratum,
                 key_fn=lambda p: p["pair_id"])
    out: list[dict[str, Any]] = []
    order = {id(p): n for n, p in enumerate(pairs)}
    pairs.sort(key=lambda p: (hashlib.sha256(f"{seed}\x00minimal_pairs\x00{p['pair_id']}".encode()).hexdigest(), p["pair_id"]))
    for p in pairs:
        a, b = p["rows"]
        for mine, other in ((a, b), (b, a)):
            annotated = _annotate(mine, stratum="minimal_pairs", reliability=REAL_ROW, edges=edges,
                                  challenge={
                                      "mode": "minimal_pairs",
                                      "pair_id": p["pair_id"],
                                      "diff_position": p["pos"],
                                      "diff_word": mine.sequence_word[p["pos"]] if p["pos"] < len(mine.sequence_word) else None,
                                      "segment": mine.sequence[p["pos"]],
                                      "partner_segment": other.sequence[p["pos"]],
                                      "partner_filename": other.filename,
                                      "partner_source": other.source,
                                      "partner_line": other.line_no,
                                  })
            annotated["pair_id"] = p["pair_id"]
            out.append(annotated)
    return out, available


def select_unseen_combos(rows: Sequence[PoolRow], holdouts: Sequence[tuple[str, str]], *,
                         edges: Sequence[int], seed: int, max_per_stratum: int | None,
                         stress_only: bool = False) -> tuple[list[dict[str, Any]], int]:
    wanted = set(holdouts)
    eligible = [r for r in rows
                if r.combos & wanted and (not stress_only or r.marked)]
    available = len(eligible)
    eligible = _cap(eligible, "unseen_combos", seed, max_per_stratum, key_fn=lambda r: r.row_id)
    eligible.sort(key=lambda r: (_sample_key(seed, "unseen_combos", r.row_id), r.row_id))
    out = []
    for r in eligible:
        out.append(_annotate(r, stratum="unseen_combos", reliability=REAL_ROW, edges=edges,
                             challenge={
                                 "mode": "unseen_combos",
                                 "matched_combos": [list(c) for c in sorted(r.combos & wanted)],
                                 "holdout_combos": [list(c) for c in sorted(wanted)],
                             }))
    return out, available


# -------------------------------------------------------------- synthetic IPA

def _rebuild_ipa(row: PoolRow, word_replacements: dict[int, dict[int, str]]) -> str:
    return " ".join(
        "".join(word_replacements.get(wi, {}).get(i, tok) for i, (tok, _p) in enumerate(word))
        for wi, word in enumerate(row.words)
    )


def _stress_prefix(token_text: str) -> str:
    prefix = ""
    for ch in token_text:
        if ch in _STRESS_CHARS:
            prefix += ch
        else:
            break
    return prefix


def _synthetic_row(row: PoolRow, new_ipa: str, *, stratum: str, edges: Sequence[int],
                   challenge: dict[str, Any], counter: int) -> dict[str, Any]:
    new_row = PoolRow(
        index=row.index, source=row.source, line_no=row.line_no, raw={"ipa": new_ipa, "language": row.language},
        filename=f"synthetic::{row.filename}#{counter}", language=row.language, speaker=None,
        ipa=new_ipa, words=[], sequence=(), sequence_word=(), combos=frozenset(),
    )
    # segment count / stress tags come from the constructed IPA itself
    seq_len = 0
    for word in new_ipa.split():
        for tok in v2.segment_word(word, SEGMENTER_CONFIG):
            part = decompose_segment(tok)
            if part.segment_key and not _is_punct_token(part):
                seq_len += 1
    out: dict[str, Any] = {"filename": new_row.filename, "ipa": new_ipa}
    if row.language is not None:
        out["language"] = row.language
    return _annotate(new_row, stratum=stratum, reliability=SYNTHETIC_IPA, edges=edges,
                     challenge=challenge, out=out, sequence_len=seq_len,
                     stress_raw={"ipa": new_ipa})


def synthetic_ipa_rows(rows: Sequence[PoolRow], stats: Mapping[str, Any], *, seed: int,
                       max_per_stratum: int | None, edges: Sequence[int],
                       ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """All four synthetic sub-strata; returns (rows, available-per-stratum)."""
    inventory: list[str] = list(stats["inventory"])
    base_combos: set[tuple[str, str]] = set(stats["combos"])
    biphones: set[tuple[str, str]] = set(stats["biphones"])
    glyph_for = _modifier_glyph_for_name()
    modifier_universe = sorted({m for _b, m in base_combos} & set(glyph_for))
    out: list[dict[str, Any]] = []
    available: Counter = Counter()
    counter = 0

    def take(candidates: list[Any], key_of, stratum: str) -> list[Any]:
        ordered = sorted(candidates, key=lambda c: (
            hashlib.sha256(f"{seed}\x00{stratum}\x00{key_of(c)}".encode("utf-8")).hexdigest(), key_of(c)))
        available[stratum] = len(ordered)
        if max_per_stratum is None:
            return ordered
        return ordered[:max_per_stratum]

    # -- synthetic_minimal_pair: substitute one segment of a real row
    cands: list[tuple[PoolRow, int, int, str]] = []
    for r in rows:
        for wi, word in enumerate(r.words):
            for ti, (_tok, part) in enumerate(word):
                if part.base_key is None or not part.segment_key:
                    continue
                for repl in inventory:
                    if repl != part.segment_key:
                        cands.append((r, wi, ti, repl))
    for (r, wi, ti, repl) in take(cands, lambda c: f"{c[0].row_id}\x00{c[1]}\x00{c[2]}\x00{c[3]}",
                                  "synthetic_minimal_pair"):
        counter += 1
        word = r.words[wi]
        orig_tok, orig_part = word[ti]
        new_tok = _stress_prefix(orig_tok) + repl
        new_ipa = _rebuild_ipa(r, {wi: {ti: new_tok}})
        out.append(_synthetic_row(r, new_ipa, stratum="synthetic_minimal_pair", edges=edges, counter=counter,
                                  challenge={"mode": "synthetic_ipa", "subtype": "minimal_pair_probe",
                                             "source": {"filename": r.filename, "manifest": r.source, "line": r.line_no},
                                             "word": wi, "original_segment": orig_part.segment_key,
                                             "replacement_segment": repl}))

    # -- synthetic_unseen_combo: graft a modifier onto a host that never carries it
    cands2: list[tuple[PoolRow, int, int, str]] = []
    for r in rows:
        for wi, word in enumerate(r.words):
            for ti, (_tok, part) in enumerate(word):
                if part.base_key is None:
                    continue
                for modifier in modifier_universe:
                    if (part.base_key, modifier) not in base_combos and modifier not in part.modifiers:
                        cands2.append((r, wi, ti, modifier))
    for (r, wi, ti, modifier) in take(cands2, lambda c: f"{c[0].row_id}\x00{c[1]}\x00{c[2]}\x00{c[3]}",
                                      "synthetic_unseen_combo"):
        counter += 1
        word = r.words[wi]
        orig_tok, orig_part = word[ti]
        glyph = glyph_for[modifier]
        new_ipa = _rebuild_ipa(r, {wi: {ti: orig_tok + glyph}})
        out.append(_synthetic_row(r, new_ipa, stratum="synthetic_unseen_combo", edges=edges, counter=counter,
                                  challenge={"mode": "synthetic_ipa", "subtype": "unseen_combo_graft",
                                             "source": {"filename": r.filename, "manifest": r.source, "line": r.line_no},
                                             "word": wi, "host_segment": orig_part.segment_key,
                                             "grafted_combo": [orig_part.base_key, modifier], "glyph": glyph}))

    # -- synthetic_ood: substitution creating a biphone absent from the base set
    cands3: list[tuple[PoolRow, int, int, str, tuple[str, str]]] = []
    for r in rows:
        for wi, word in enumerate(r.words):
            keys = [p.segment_key for _t, p in word if p.segment_key and not _is_punct_token(p)]
            seq_positions = [ti for ti, (_t, p) in enumerate(word) if p.segment_key and not _is_punct_token(p)]
            for si, ti in enumerate(seq_positions):
                orig = keys[si]
                if word[ti][1].base_key is None:
                    continue
                for repl in inventory:
                    if repl == orig:
                        continue
                    broken = None
                    if si > 0 and (keys[si - 1], repl) not in biphones:
                        broken = (keys[si - 1], repl)
                    elif si + 1 < len(keys) and (repl, keys[si + 1]) not in biphones:
                        broken = (repl, keys[si + 1])
                    if broken is not None:
                        cands3.append((r, wi, ti, repl, broken))
    for (r, wi, ti, repl, broken) in take(cands3, lambda c: f"{c[0].row_id}\x00{c[1]}\x00{c[2]}\x00{c[3]}",
                                          "synthetic_ood"):
        counter += 1
        orig_tok, orig_part = r.words[wi][ti]
        new_tok = _stress_prefix(orig_tok) + repl
        new_ipa = _rebuild_ipa(r, {wi: {ti: new_tok}})
        out.append(_synthetic_row(r, new_ipa, stratum="synthetic_ood", edges=edges, counter=counter,
                                  challenge={"mode": "synthetic_ipa", "subtype": "phonotactic_ood",
                                             "source": {"filename": r.filename, "manifest": r.source, "line": r.line_no},
                                             "word": wi, "original_segment": orig_part.segment_key,
                                             "replacement_segment": repl, "broken_biphone": list(broken),
                                             "base_biphone_count": len(biphones)}))

    # -- synthetic_stress_pause: inserted stress mark or pause punctuation (labelled)
    cands4: list[tuple[PoolRow, str, int, int]] = []
    for r in rows:
        for wi, word in enumerate(r.words):
            for ti, (tok, part) in enumerate(word):
                if part.base_key is None:
                    continue
                spec = v2.BASES_V2.get(part.base_key.split(_TIE)[0], {})
                if spec.get("kind") == "vowel" and not _stress_prefix(tok):
                    cands4.append((r, "stress", wi, ti))
            if word and not _is_punct_token(word[-1][1]):
                cands4.append((r, "pause", wi, -1))
    for (r, kind, wi, ti) in take(cands4, lambda c: f"{c[0].row_id}\x00{c[1]}\x00{c[2]}\x00{c[3]}",
                                  "synthetic_stress_pause"):
        counter += 1
        if kind == "stress":
            orig_tok, _p = r.words[wi][ti]
            mark = "ˈ"
            new_ipa = _rebuild_ipa(r, {wi: {ti: mark + orig_tok}})
            inserted = [mark]
        else:
            words_text = []
            for wj, word in enumerate(r.words):
                text = "".join(tok for tok, _p in word)
                if wj == wi:
                    text += ","
                words_text.append(text)
            new_ipa = " ".join(words_text)
            inserted = [","]
        out.append(_synthetic_row(r, new_ipa, stratum="synthetic_stress_pause", edges=edges, counter=counter,
                                  challenge={"mode": "synthetic_ipa", "subtype": "stress_pause_insertion",
                                             "source": {"filename": r.filename, "manifest": r.source, "line": r.line_no},
                                             "word": wi, "inserted_marks": inserted, "insertion_kind": kind}))
    return out, dict(available)


# --------------------------------------------------------------- prompt pairs
# Conventions confirmed in experiments/prosody/build_prompt_variants.py (load_rows
# field requirements; derived-row fields prompt_variant / prompt_original_audio /
# prompt_donor_filename / prompt_donor_speaker / self_prompt=False; swap guards) and
# scripts/eval_upb_native.py (select_prompt admissibility, assign_prompts
# deterministic prompt assignment, prompt_policy recomputed by the evaluator).

def parse_prompt_pool_args(values: Iterable[str] | None) -> dict[str, str]:
    """Parse --prompt-pool values into {donor|parent|unseen_speaker: path}.

    Each value is one or more whitespace-separated ``CONDITION=PATH`` tokens, so both
    ``--prompt-pool donor=D --prompt-pool parent=P --prompt-pool unseen=U`` and a
    single quoted ``--prompt-pool 'donor=D parent=P unseen=U'`` are accepted. All
    three conditions are required exactly once. (Paths containing whitespace or a
    leading ``donor=``-style token are not supported -- manifest paths here have none.)
    """
    pools: dict[str, str] = {}
    aliases = {"unseen": "unseen_speaker"}  # CLI spelling per the --prompt-pool contract
    for value in values or []:
        for token in str(value).split():
            if "=" not in token:
                raise ChallengeError(f"--prompt-pool token must look like CONDITION=PATH: {token!r}")
            condition, path = token.split("=", 1)
            condition, path = condition.strip(), path.strip()
            condition = aliases.get(condition, condition)
            if condition not in PROMPT_CONDITIONS:
                raise ChallengeError(
                    f"unknown prompt-pool condition {condition!r}; expected one of {list(PROMPT_CONDITIONS)}")
            if not path:
                raise ChallengeError(f"--prompt-pool {condition!r} has an empty path")
            if condition in pools:
                raise ChallengeError(f"--prompt-pool condition {condition!r} given twice")
            pools[condition] = path
    missing = [c for c in PROMPT_CONDITIONS if c not in pools]
    if missing:
        raise ChallengeError(
            f"--prompt-pool requires donor=, parent= and unseen= (missing {missing})")
    return pools


def _load_prompt_pool(path: str | Path) -> tuple[list[PoolRow], dict[str, Any]]:
    rows, meta = load_manifest(path)
    eligible = [
        r for r in rows
        if isinstance(r.raw.get("prompt_audio"), str) and r.raw["prompt_audio"].strip()
        and r.speaker and r.language
    ]
    return eligible, {**meta, "eligible_rows": len(eligible),
                      "dropped_no_prompt_fields": len(rows) - len(eligible)}


def _prompt_candidate_admissible(donor: PoolRow, contrast: PoolRow,
                                 condition: str = "donor") -> bool:
    """Swap guards from build_prompt_variants / eval_upb_native.select_prompt.

    Language rule per condition: ``donor``/``unseen_speaker`` prompts are
    language-matched to the target; the ``parent`` condition is a
    cross-language parent voice (a prompt recording in a language the parent
    checkpoint was trained on, used only for its voice) and therefore
    requires a DIFFERENT language from the target.
    """
    if condition == "parent":
        if donor.language == contrast.language:
            return False
    elif donor.language != contrast.language:
        return False
    if os.path.realpath(str(donor.raw["prompt_audio"])) == os.path.realpath(str(contrast.raw["audio"])):
        return False  # prompt_is_target_recording
    prompt_ipa = donor.raw.get("prompt_ipa")
    if prompt_ipa is not None and str(prompt_ipa).strip() == contrast.ipa.strip():
        return False  # prompt_shares_target_text
    return True


def select_prompt_pairs(rows: Sequence[PoolRow],
                        pools: Mapping[str, tuple[list[PoolRow], dict[str, Any]]], *,
                        seed: int, max_per_stratum: int | None, edges: Sequence[int],
                        stress_only: bool = False) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """One emitted row per (eligible contrast row, prompt condition) with an admissible donor.

    ``pools`` maps each condition to (eligible pool rows, pool meta) from
    ``_load_prompt_pool``. Fails closed if the unseen pool shares any speaker with the
    contrast manifests. Returns (rows, available triples, detail for the report).
    Donor cleanliness (silence QC) is NOT verified here -- no audio is read.
    """
    contrast_speakers = {r.speaker for r in rows if r.speaker}
    unseen_speakers = {r.speaker for r in pools["unseen_speaker"][0]}
    overlap = sorted(contrast_speakers & unseen_speakers)
    if overlap:
        raise ChallengeError(
            "fail closed: unseen prompt-pool speaker(s) "
            + ", ".join(str(s) for s in overlap)
            + " also occur in the contrast manifest(s); an 'unseen speaker' condition "
              "must be disjoint from the contrast speakers")

    skipped_contrast: Counter = Counter()
    eligible: list[PoolRow] = []
    for r in rows:
        if not r.language:
            skipped_contrast["no_language"] += 1
        elif not r.speaker:
            skipped_contrast["no_speaker"] += 1
        elif not (isinstance(r.raw.get("audio"), str) and r.raw["audio"].strip()):
            skipped_contrast["no_audio"] += 1
        elif stress_only and not r.marked:
            skipped_contrast["unmarked_stress_filter"] += 1
        else:
            eligible.append(r)

    skipped_no_candidate: Counter = Counter()
    triples: list[tuple[str, PoolRow, PoolRow]] = []  # (condition, contrast, donor)
    for r in eligible:
        for condition in PROMPT_CONDITIONS:
            candidates = sorted(
                (p for p in pools[condition][0]
                 if _prompt_candidate_admissible(p, r, condition)),
                key=lambda p: (p.filename, p.source, p.line_no))
            if not candidates:
                skipped_no_candidate[condition] += 1
                continue
            digest = hashlib.sha256(
                f"{seed}\x00prompt_pair\x00{condition}\x00{r.row_id}".encode("utf-8")).hexdigest()
            triples.append((condition, r, candidates[int(digest, 16) % len(candidates)]))

    available = len(triples)
    available_per: Counter = Counter(c for c, _r, _d in triples)
    triples = _cap(triples, "prompt_pair", seed, max_per_stratum,
                   key_fn=lambda t: f"{t[0]}\x00{t[1].row_id}")
    cond_index = {c: i for i, c in enumerate(PROMPT_CONDITIONS)}
    triples.sort(key=lambda t: (cond_index[t[0]],
                                _sample_key(seed, "prompt_pair", f"{t[0]}\x00{t[1].row_id}")))

    emitted_per: Counter = Counter()
    out_rows: list[dict[str, Any]] = []
    for condition, r, donor in triples:
        emitted_per[condition] += 1
        row_out = dict(r.raw)
        # Unique filename per (row, condition): generation manifests key wav
        # paths by filename, so three conditions sharing one filename would
        # overwrite each other's audio. Original recorded in challenge.
        row_out["filename"] = (f"{r.filename}__pp_"
                               + {"donor": "donor", "parent": "parent",
                                  "unseen_speaker": "unseen"}[condition])
        original_prompt = r.raw.get("prompt_audio")
        row_out["prompt_audio"] = donor.raw["prompt_audio"]
        for key in ("prompt_ipa", "prompt_text"):
            if key in donor.raw:
                row_out[key] = donor.raw[key]
            else:
                row_out.pop(key, None)
        for key in ("split", "prompt_duration", "prompt_policy"):
            row_out.pop(key, None)
        row_out["self_prompt"] = False
        row_out["prompt_variant"] = f"prompt_pair_{condition}"
        if original_prompt is not None:
            row_out["prompt_original_audio"] = original_prompt
        else:
            row_out.pop("prompt_original_audio", None)
        row_out["prompt_donor_filename"] = donor.filename
        row_out["prompt_donor_speaker"] = donor.speaker
        out_rows.append(_annotate(
            r, stratum="prompt_pair", reliability=REAL_ROW, edges=edges, out=row_out,
            challenge={"mode": "prompt_pairs", "prompt_condition": condition,
                       "original_filename": r.filename,
                       "original_prompt_audio": original_prompt,
                       "donor": {"filename": donor.filename, "speaker": donor.speaker,
                                 "manifest": donor.source, "line": donor.line_no,
                                 "prompt_audio": donor.raw["prompt_audio"]}}))
    detail = {
        "conditions": list(PROMPT_CONDITIONS),
        "contrast_rows_total": len(rows),
        "contrast_rows_eligible": len(eligible),
        "skipped_contrast_reasons": {k: int(skipped_contrast[k]) for k in sorted(skipped_contrast)},
        "skipped_no_candidate": {c: int(skipped_no_candidate.get(c, 0)) for c in PROMPT_CONDITIONS},
        "available_per_condition": {c: int(available_per.get(c, 0)) for c in PROMPT_CONDITIONS},
        "emitted_per_condition": {c: int(emitted_per.get(c, 0)) for c in PROMPT_CONDITIONS},
        "unseen_speakers": sorted(str(s) for s in unseen_speakers),
        "contrast_speakers": sorted(str(s) for s in contrast_speakers),
        "unseen_disjoint": True,
        "donor_cleanliness_verified": False,
        "note": "donor prompt cleanliness (silence QC) is not verified here (no audio read)",
    }
    return out_rows, available, detail


# ------------------------------------------------------------------- building

def build_panel(manifest_paths: Sequence[str | Path], *, modes: Sequence[str],
                holdout_combos: Iterable[Any] | None = None,
                exclude_manifest: str | Path | None = None,
                prompt_pools: Mapping[str, Any] | None = None,
                max_per_stratum: int | None = None, seed: int = 0,
                length_edges: Sequence[int] | None = None,
                stress_stratum_only: bool = False,
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build (real rows, synthetic rows, report). Raises ChallengeError fail-closed."""
    modes = tuple(modes)
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ChallengeError(f"unknown mode(s) {unknown}; expected subset of {list(MODES)}")
    if not modes:
        raise ChallengeError("at least one --mode is required")
    if len(set(modes)) != len(modes):
        raise ChallengeError(f"duplicate mode(s) in {list(modes)}")
    if max_per_stratum is not None and max_per_stratum < 0:
        raise ChallengeError("max_per_stratum must be >= 0 or None")
    holdouts = normalise_holdout_combos(holdout_combos)
    if "unseen_combos" in modes:
        if not holdouts:
            raise ChallengeError("--mode unseen_combos requires at least one --holdout-combo BASE|MODIFIER")
        if exclude_manifest is None:
            raise ChallengeError("--mode unseen_combos requires --exclude-manifest (absence must be checkable)")
    elif holdouts or exclude_manifest is not None:
        raise ChallengeError("--holdout-combo/--exclude-manifest require --mode unseen_combos")
    pools_spec = (
        parse_prompt_pool_args([f"{k}={v}" for k, v in prompt_pools.items()])
        if prompt_pools else None
    )
    if "prompt_pairs" in modes:
        if pools_spec is None:
            raise ChallengeError(
                "--mode prompt_pairs requires --prompt-pool donor=FILE parent=FILE unseen=FILE")
    elif pools_spec is not None:
        raise ChallengeError("--prompt-pool requires --mode prompt_pairs")

    pool = load_pool(manifest_paths)
    rows = pool.rows
    stats = _base_stats(rows)

    exclude_info: dict[str, Any] | None = None
    if exclude_manifest is not None:
        excl_rows, excl_meta = load_manifest(exclude_manifest)
        excl_combos: set[tuple[str, str]] = set()
        for r in excl_rows:
            excl_combos.update(r.combos)
        present = sorted(set(holdouts) & excl_combos)
        if present:
            raise ChallengeError(
                "fail closed: holdout combo(s) "
                + ", ".join(f"{b}|{m}" for b, m in present)
                + f" occur in the exclusion manifest {exclude_manifest} "
                + "(sha256 " + excl_meta["sha256"][:12] + "...); refusing to emit an 'unseen' panel")
        exclude_info = {
            "path": str(exclude_manifest),
            "sha256": excl_meta["sha256"],
            "rows_used": excl_meta["rows_used"],
            "combo_count": len(excl_combos),
            "combos": [list(c) for c in sorted(excl_combos)],
        }

    prompt_pools_loaded: dict[str, tuple[list[PoolRow], dict[str, Any]]] | None = None
    prompt_pool_meta: dict[str, Any] | None = None
    if pools_spec is not None:
        prompt_pools_loaded = {}
        prompt_pool_meta = {}
        for condition in PROMPT_CONDITIONS:
            pool_rows, pool_meta = _load_prompt_pool(pools_spec[condition])
            prompt_pools_loaded[condition] = (pool_rows, pool_meta)
            prompt_pool_meta[condition] = pool_meta

    edges, edges_kind = _bucket_edges([len(r.sequence) for r in rows],
                                      tuple(length_edges) if length_edges else None)
    real: list[dict[str, Any]] = []
    synthetic: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}

    def record(stratum: str, available: int, emitted: int) -> None:
        counts[stratum] = {"available": int(available), "emitted": int(emitted)}

    if "minimal_pairs" in modes:
        emitted, available = minimal_pairs(rows, seed=seed, max_per_stratum=max_per_stratum,
                                           edges=edges, stress_only=stress_stratum_only)
        real.extend(emitted)
        record("minimal_pairs", available, available if max_per_stratum is None else len(emitted) // 2)
    if "unseen_combos" in modes:
        emitted, available = select_unseen_combos(rows, holdouts, edges=edges, seed=seed,
                                                  max_per_stratum=max_per_stratum,
                                                  stress_only=stress_stratum_only)
        real.extend(emitted)
        record("unseen_combos", available, len(emitted))
    prompt_detail: dict[str, Any] | None = None
    if "prompt_pairs" in modes:
        assert prompt_pools_loaded is not None
        emitted, available, prompt_detail = select_prompt_pairs(
            rows, prompt_pools_loaded, seed=seed, max_per_stratum=max_per_stratum,
            edges=edges, stress_only=stress_stratum_only)
        real.extend(emitted)
        record("prompt_pair", available, len(emitted))
    if "synthetic_ipa" in modes:
        synthetic, available_map = synthetic_ipa_rows(rows, stats, seed=seed,
                                                      max_per_stratum=max_per_stratum, edges=edges)
        emitted_per: Counter = Counter(r["stratum"] for r in synthetic)
        for stratum, available_n in available_map.items():
            record(stratum, available_n, emitted_per.get(stratum, 0))

    reliability_counts: Counter = Counter(r["reliability"] for r in real + synthetic)
    report = {
        "schema": SCHEMA,
        "segmenter": SEGMENTER_CONFIG.to_json(),
        "seed": seed,
        "modes": list(modes),
        "max_per_stratum": max_per_stratum,
        "stress_stratum_only": bool(stress_stratum_only),
        "inputs": pool.inputs,
        "holdout_combos": [list(c) for c in sorted(set(holdouts))],
        "exclude_manifest": exclude_info,
        "prompt_pools": prompt_pool_meta,
        "prompt_pairs": prompt_detail,
        "base": {
            "rows_used": len(rows),
            "segment_inventory_size": len(stats["inventory"]),
            "biphone_count": len(stats["biphones"]),
            "combo_count": len(stats["combos"]),
            "combos": [list(c) for c in sorted(stats["combos"])],
        },
        "length_buckets": {
            "kind": edges_kind,
            "edges": list(edges),
            "labels": _length_labels(list(edges)),
            "base_counts": {label: int(sum(1 for r in rows if _bucket_label(len(r.sequence), edges) == label))
                            for label in _length_labels(list(edges))},
        },
        "counts_by_stratum": {k: counts[k] for k in sorted(counts)},
        "reliability_counts_emitted": {k: int(reliability_counts[k]) for k in sorted(reliability_counts)},
        "emitted": {"real_rows": len(real), "synthetic_rows": len(synthetic)},
    }
    return real, synthetic, report


# ----------------------------------------------------------------------- output

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return _sha256_bytes(body.encode("utf-8"))


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> str:
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return _sha256_bytes(body.encode("utf-8"))


# -------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifests", nargs="+", type=Path, help="base manifest JSONL(s)")
    parser.add_argument("--mode", action="append", required=True, choices=list(MODES),
                        help="panel mode (repeatable): minimal_pairs, unseen_combos, "
                             "synthetic_ipa (Experimental), prompt_pairs")
    parser.add_argument("--holdout-combo", action="append", default=[], metavar="BASE|MODIFIER",
                        help="(base, modifier-name) combo for unseen_combos (repeatable; "
                             "an unambiguous single glyph is translated to its name)")
    parser.add_argument("--exclude-manifest", type=Path, default=None,
                        help="manifest the holdout combos must be ABSENT from (required for unseen_combos)")
    parser.add_argument("--prompt-pool", action="append", default=[], metavar="CONDITION=FILE",
                        help="prompt donor pool for prompt_pairs (repeatable; "
                             "donor=FILE parent=FILE unseen=FILE, all three required)")
    parser.add_argument("--stress-stratum", action="store_true",
                        help="restrict REAL modes to rows carrying stress/pause marks in ipa/text")
    parser.add_argument("--length-buckets", default=None, metavar="E1,E2",
                        help="explicit length-bucket edges, e.g. 5,10 (default: base tertiles)")
    parser.add_argument("--max-per-stratum", type=int, default=None,
                        help="cap emitted units per stratum (pairs for minimal_pairs); seeded sampling")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (default: 0)")
    parser.add_argument("--out", required=True, type=Path, help="REAL_ROW panel JSONL output")
    parser.add_argument("--synthetic-out", type=Path, default=None,
                        help="synthetic panel JSONL output (default: <out>.synthetic.jsonl)")
    parser.add_argument("--report", type=Path, default=None,
                        help="JSON report path (stdout if omitted)")
    args = parser.parse_args(argv)

    if "synthetic_ipa" in args.mode:
        print("warning: synthetic_ipa is Experimental -- synthetic rows are scoreable "
              "only where a calibrated evaluator exists for the stratum; the real-row "
              "modes are the near-term instrument (see module docstring)",
              file=sys.stderr)
    try:
        prompt_pools = parse_prompt_pool_args(args.prompt_pool) if args.prompt_pool else None
    except ChallengeError as exc:
        print(f"challenge_generator: {exc}", file=sys.stderr)
        return 2

    synthetic_out = args.synthetic_out or Path(str(args.out) + ".synthetic.jsonl")
    for path in (args.out, synthetic_out) + ((args.report,) if args.report else ()):
        if path.exists():
            print(f"{path} exists", file=sys.stderr)
            return 6
    try:
        length_edges = _parse_length_buckets(args.length_buckets)
        real, synthetic, report = build_panel(
            args.manifests,
            modes=args.mode,
            holdout_combos=args.holdout_combo or None,
            exclude_manifest=args.exclude_manifest,
            prompt_pools=prompt_pools,
            max_per_stratum=args.max_per_stratum,
            seed=args.seed,
            length_edges=length_edges,
            stress_stratum_only=args.stress_stratum,
        )
    except ChallengeError as exc:
        print(f"challenge_generator: {exc}", file=sys.stderr)
        return 3
    except OSError as exc:
        print(f"challenge_generator: {exc}", file=sys.stderr)
        return 2

    panel_sha = _write_jsonl_atomic(args.out, real)
    report["outputs"] = {
        "panel": {"path": str(args.out), "sha256": panel_sha, "rows": len(real)},
        "synthetic": None,
    }
    if "synthetic_ipa" in args.mode:
        syn_sha = _write_jsonl_atomic(synthetic_out, synthetic)
        report["outputs"]["synthetic"] = {"path": str(synthetic_out), "sha256": syn_sha,
                                          "rows": len(synthetic)}
    if args.report is not None:
        _write_json_atomic(args.report, report)
    else:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

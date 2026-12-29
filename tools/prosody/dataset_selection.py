#!/usr/bin/env python3
"""Contrast-dense micro-pool selection under a minute budget (CPU, no torch).

Given one pool manifest JSONL (rows with ``ipa`` and ``language``; optional
``speaker``, ``duration`` in *seconds*, and ``filename`` -- ``audio``/``file``/
``id`` are accepted as filename fallbacks, else a deterministic
``row_<line>`` id is synthesized for tie-breaking), build a small selected
pool under configurable budgets and report coverage comparable across
strategies. The mission unit is marginal phonetic information per minute of
audio, not hours: every greedy strategy below scores gain *per charged
minute*, where a row's charge is ``duration / 60`` minutes (valid durations
are seconds, as in ``phonetic_coverage`` pools). Rows with a missing or
invalid ``duration`` are charged ``--default-duration`` *seconds*
(default 10 s); they are never free and never fatal.

Segmentation is NOT reimplemented here: this tool imports the sibling
``phonetic_coverage.py`` by file path (the ``dataset_profile.py`` pattern)
and reuses its ``segment_utterance`` / ``decompose_segment`` /
``SEGMENTER_CONFIG`` conventions -- stress-stripped segment keys, tie-joined
multi-base tokens as one base, modifier *names* from spacing/combining
markers (stress/tone excluded), and the same usable-row and skip-reason
rules. Per usable row it precomputes: the stress-stripped segment list,
base segments, plain (unmodified) bases, distinct ``(base, modifier)``
combos, per-occurrence combo/host tokens, modifier hosts, character hosts,
speaker, and charged duration.

Budgets (all configurable, all enforced for every strategy):

* minutes: ``--budget-minutes`` / ``--max-minutes`` (sum of charged
  minutes <= budget);
* rows: ``--max-rows``;
* speaker cap: ``--max-per-speaker`` (rows without a speaker are uncapped).

Strategies (deterministic; ties by filename, then manifest index):

1. ``random_matched`` -- seeded shuffle keyed by
   ``sha256("<seed>\\x00<filename>")``, then take rows in that order until
   the budgets bind (infeasible rows are skipped, so a short row can still
   fill a budget a long row would overflow). This is the matched control.
2. ``coverage_greedy`` -- iteratively pick the feasible row maximising
   marginal coverage *per charged minute*, lexicographically:
   (new base segments, new (base, modifier) combos, new
   (modifier character, host) pairs) / minutes -- the third component is
   the character-level host gain of ``phonetic_coverage`` (a new glyph for
   a known modifier gains here but not at name level). Stops when the best
   remaining gain is zero rather than spending minutes on redundant rows.
3. ``host_balanced`` -- maximin round-robin over modifier hosts: let each
   modifier's coverage be its number of distinct hosts in the selection
   (over the eligible pool's modifier universe). Pick the row that most
   raises the *minimum* host count across modifiers, then the number of
   currently-minimal modifiers for which it adds a new host, then coverage
   gain per minute (as above).
4. ``contrast_dense`` -- minimal-pair potential from combo co-occurrence in
   the eligible pool. A row scores +1 for each distinct combo
   ``(base, modifier)`` whose counterpart exists in the pool (the same base
   plain somewhere, or the same base with a different modifier), and +1
   for each distinct plain base whose modified counterpart exists in the
   pool. Rows are taken greedily by score per charged minute (static
   pool-level scores; zero-score rows are not taken). Simplification vs a
   context-based minimal-pair scorer: "same context differing in one
   segment" pairs are *not* counted -- only base/modifier co-occurrence,
   per the combo definition above.
5. ``mpi_lite`` -- D-optimal-flavoured greedy (see below).

``mpi_lite`` in detail, and simplifications vs the full MPI objective in
``reviews/20261215_research/NEON_MISSION_20261215.md`` (Q2): the full
objective is a weighted sum of (i) a per-modifier D-optimal term
``logdet(I + alpha * X_m^T W_m X_m)`` over host feature design matrices,
(ii) log-saturated feature-pair/minimal-pair counts, (iii) phonotactic and
prosodic/EOS bucket counts, (iv) speaker x feature counts, minus (v) an
anti-Zipfian KL penalty, all over STIT-QC-filtered rows. ``mpi_lite`` keeps
only (i)+(ii) in miniature and drops the rest, explicitly:

* axes are the ``schema_v3`` base-feature axes (``EVENT_NAMES``: place,
  manner, voiced, sibilant, vowel height/backness/rounding; the e1/e2
  events of a tied token are unioned). ``schema_v3`` is verified
  importable here without torch (via the sibling coverage tool); a small
  documented fallback table covers common bases only if a v3 vector ever
  fails for a base, and unknown bases get the zero vector (zero gain);
* per modifier ``m``, ``A_m = I + X_m^T X_m`` where the rows of ``X_m`` are
  the axis vectors of selected modifier-bearing *tokens* (occurrences, not
  distinct hosts; alpha = 1 and W_m = I are folded in -- no per-modifier
  weighting, no feature-pair/triple terms). Adding a token ``x`` multiplies
  ``det(A_m)`` by exactly ``1 + x^T A_m^{-1} x`` (matrix determinant
  lemma), so the logdet gain is exact small-matrix numpy arithmetic;
* the combo term is ``log(1 + (n+1)/tau) - log(1 + n/tau)`` per token with
  ``tau = 1`` and weight 1 (log-saturation on combo counts);
* total gain is the unweighted sum over the row's modifier tokens, divided
  by charged minutes; plain (unmodified) segments contribute no gain, so a
  pool with no modifiers yields an empty ``mpi_lite`` selection;
* there is no STIT QC, phonotactic/prosodic, speaker-diversity, or
  anti-Zipfian term, and no language-set level optimisation. ``mpi_lite``
  is a cheap orthogonal-host *scorer* for fixtures/micro-pools, not the
  MPI objective: its headline property is only that a collinear extra host
  (``{tˤ, dˤ, ðˤ}``-like: same axes already spanned) gains far less than an
  orthogonal one (a sibilant host adds the ``sibilant`` axis), which raw
  host counting cannot see.

Held-out protocol: ``--holdout-combo BASE|MODIFIER`` (repeatable) removes
every row containing that ``(base, modifier)`` combo from eligibility; the
removed rows are evaluation-only (the compositionality split: train on the
eligible pool, probe the held-out combo). ``MODIFIER`` is a modifier
*name* (e.g. ``t|pharyngealized``); an unambiguous single glyph (e.g.
``t|ˤ``) is translated through the coverage tool's tables. All pool-level
statistics (modifier universe, contrast counterparts) are computed on the
eligible pool only.

Output: ``--out selected.jsonl`` writes the selected rows verbatim (parsed
JSON objects, sorted keys, deterministic bytes) in selection order.
``--report report.json`` (or stdout if omitted) is a deterministic JSON
document (sorted keys) with the budget, pool accounting, the selected
coverage (segments/combos/hosts, per-modifier host counts and their
minimum), totals (minutes/rows/speakers) and -- unless
``--no-compare-all`` -- the same compact stats for every strategy under the
identical budget and eligibility, so strategies are compared on equal
footing. Reruns with identical inputs are byte-identical (no timestamps,
no output paths recorded).

CLI:
  ``dataset_selection.py POOL --strategy NAME --budget-minutes M
  [--max-rows N --max-per-speaker K --seed S --default-duration SECONDS]
  [--holdout-combo BASE|MODIFIER ...] --out selected.jsonl --report report.json``
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

SCHEMA = "upb-dataset-selection/1"
STRATEGIES = (
    "random_matched",
    "coverage_greedy",
    "host_balanced",
    "contrast_dense",
    "mpi_lite",
)
DEFAULT_DURATION_SECONDS = 10.0
MPI_TAU = 1.0
MPI_COMBO_WEIGHT = 1.0
_EPS = 1e-9
_SECONDS_PER_MINUTE = 60.0

_STRATEGY_ALIASES = {
    "random": "random_matched",
    "matched": "random_matched",
    "random_matched": "random_matched",
    "coverage": "coverage_greedy",
    "greedy": "coverage_greedy",
    "coverage_greedy": "coverage_greedy",
    "host": "host_balanced",
    "host_balanced": "host_balanced",
    "balanced": "host_balanced",
    "contrast": "contrast_dense",
    "contrast_dense": "contrast_dense",
    "mpi": "mpi_lite",
    "mpi_lite": "mpi_lite",
}

# Fallback base-feature axes, used ONLY if schema_v3 cannot featurize a base
# (schema_v3 is importable here without torch; see module docstring). Axes
# are EVENT_NAMES entries for a handful of common bases.
_FALLBACK_AXES: dict[str, tuple[str, ...]] = {
    "p": ("place_bilabial", "manner_stop"),
    "b": ("place_bilabial", "manner_stop", "voiced"),
    "m": ("place_bilabial", "manner_nasal", "voiced"),
    "t": ("place_alveolar", "manner_stop"),
    "d": ("place_alveolar", "manner_stop", "voiced"),
    "θ": ("place_dental", "manner_fricative"),
    "ð": ("place_dental", "manner_fricative", "voiced"),
    "s": ("place_alveolar", "manner_fricative", "sibilant"),
    "z": ("place_alveolar", "manner_fricative", "voiced", "sibilant"),
    "ʃ": ("place_postalveolar", "manner_fricative", "sibilant"),
    "ʒ": ("place_postalveolar", "manner_fricative", "voiced", "sibilant"),
    "k": ("place_velar", "manner_stop"),
    "ɡ": ("place_velar", "manner_stop", "voiced"),
    "a": ("voiced", "back_front"),
    "i": ("voiced", "back_front", "height_ge_close"),
}


def _load_phonetic_coverage():
    """Import the sibling phonetic_coverage.py by file path via importlib."""
    path = Path(__file__).resolve().parent / "phonetic_coverage.py"
    if not path.is_file():
        raise RuntimeError(f"phonetic_coverage.py not found at {path}")
    spec = importlib.util.spec_from_file_location(
        "upb_phonetic_coverage_for_dataset_selection", str(path)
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


# --------------------------------------------------------------------- rows

@dataclass(eq=False)
class PoolRow:
    """One usable manifest row with precomputed phonetic structure."""

    index: int  # order among usable rows
    line_no: int  # 1-based manifest line
    row: dict[str, Any]  # original parsed JSON object (written back verbatim)
    filename: str
    language: str
    speaker: str | None
    duration_seconds: float | None  # valid duration, or None (missing/invalid)
    duration_invalid: bool
    cost_seconds: float  # charged: valid duration, else the default
    segments: tuple[str, ...]  # stress-stripped segment keys, token order
    bases: tuple[str, ...]  # base key per base-bearing token, token order
    base_segments: frozenset[str]
    plain_bases: frozenset[str]  # bases on tokens with no modifiers
    combos: frozenset[tuple[str, str]]  # distinct (base, modifier name)
    combo_tokens: tuple[tuple[str, str], ...]  # (base, modifier) per occurrence
    modifier_tokens: tuple[tuple[str, str, str], ...]  # (base, char, modifier) per occurrence
    char_hosts: frozenset[tuple[str, str]]  # distinct (modifier character, host)
    modifier_hosts: frozenset[tuple[str, str]]  # distinct (modifier name, host)
    contrast_score: int = 0  # pool-level score, set at load / by compute_contrast_scores

    @property
    def cost_minutes(self) -> float:
        return self.cost_seconds / _SECONDS_PER_MINUTE

    @property
    def scoring_cost_minutes(self) -> float:
        """Cost used only as a gain-per-minute denominator (0-cost rows)."""
        return max(self.cost_minutes, 1e-9)

    @property
    def has_valid_duration(self) -> bool:
        return self.duration_seconds is not None

    @property
    def charged_default_duration(self) -> bool:
        return self.duration_seconds is None


@dataclass
class LoadedPool:
    path: str
    rows: list[PoolRow]  # all usable rows
    eligible_rows: list[PoolRow]  # usable minus held-out rows
    held_out_rows: list[PoolRow]
    rows_total: int = 0
    blank_lines: int = 0
    skipped_reasons: Counter = field(default_factory=Counter)

    @property
    def rows_used(self) -> int:
        return len(self.rows)

    @property
    def rows_skipped(self) -> int:
        return sum(self.skipped_reasons.values())


# ------------------------------------------------------------------- holdout

def parse_holdout_combo(value: Any) -> tuple[str, str]:
    """Parse ``BASE|MODIFIER`` (or a 2-sequence) into a ``(base, modifier)`` pair."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"holdout combo must have base and modifier: {value!r}")
        base, modifier = value
    elif isinstance(value, str):
        text = value.strip()
        if text.count("|") != 1:
            raise ValueError(f"holdout combo must look like BASE|MODIFIER: {value!r}")
        base, modifier = text.split("|")
    else:
        raise ValueError(f"holdout combo must look like BASE|MODIFIER: {value!r}")
    if not isinstance(base, str) or not isinstance(modifier, str):
        raise ValueError(f"holdout combo parts must be strings: {value!r}")
    base, modifier = base.strip(), modifier.strip()
    if not base or not modifier:
        raise ValueError(f"holdout combo parts must be non-empty: {value!r}")
    return base, modifier


def _representable_modifier_names() -> set[str]:
    names = set(pc.v2.SPACING_MODIFIERS.values())
    for candidate in pc.v2.COMBINING.values():
        if candidate not in pc.v3.TONE_MARKS:
            names.add(candidate)
    names.update({"click_nasal", "prenasalized", "voiced_diacritic"})
    names.difference_update({"stress_primary", "stress_secondary"})
    return names


def _normalise_holdout_combos(
    holdout_combos: Iterable[Any] | None,
) -> tuple[tuple[str, str], ...]:
    """Parse holdouts; translate an unambiguous single modifier glyph to its name."""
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
    for ch, name in pc.v2.SPACING_MODIFIERS.items():
        glyph_to_names.setdefault(ch, set()).add(name)
    for ch, name in pc.v2.COMBINING.items():
        if name not in pc.v3.TONE_MARKS:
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


def _row_filename(row: Mapping[str, Any], line_no: int) -> str:
    for key in ("filename", "audio", "file", "path", "id"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
    return f"row_{line_no:06d}"


def _validate_default_duration(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("default duration must be a number of seconds >= 0")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("default duration must be finite and >= 0 seconds")
    return seconds


def compute_contrast_scores(rows: Iterable[PoolRow]) -> dict[int, int]:
    """Pool-level contrast score per row index (see module docstring)."""
    rows = list(rows)
    plain_bases: set[str] = set()
    modifiers_by_base: dict[str, set[str]] = {}
    for r in rows:
        plain_bases.update(r.plain_bases)
        for base, modifier in r.combos:
            modifiers_by_base.setdefault(base, set()).add(modifier)
    scores: dict[int, int] = {}
    for r in rows:
        score = 0
        for base, modifier in sorted(r.combos):
            others = modifiers_by_base.get(base, set()) - {modifier}
            if base in plain_bases or others:
                score += 1
        for base in sorted(r.plain_bases):
            if modifiers_by_base.get(base):
                score += 1
        scores[r.index] = score
    return scores


def load_pool(
    path: str | Path,
    *,
    default_duration_seconds: float = DEFAULT_DURATION_SECONDS,
    holdout_combos: Iterable[Any] | None = None,
) -> LoadedPool:
    """Load a pool manifest, precomputing per-row phonetic structure.

    Uses the ``phonetic_coverage`` usable-row conventions exactly: bad rows
    are skipped with reason codes and counted, never fatal. Held-out rows
    (``holdout_combos``) stay in ``rows`` but leave ``eligible_rows``;
    contrast scores are computed on the eligible pool and recorded on each
    eligible row's ``contrast_score``.
    """
    default_seconds = _validate_default_duration(default_duration_seconds)
    holdouts = set(_normalise_holdout_combos(holdout_combos))
    pool_path = Path(path)
    rows: list[PoolRow] = []
    skipped: Counter = Counter()
    blank_lines = 0
    rows_total_counter = 0

    def skip(reason: str) -> None:
        skipped[reason] += 1

    with pool_path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                blank_lines += 1
                continue
            rows_total_counter += 1
            try:
                row = json.loads(line)
            except ValueError:
                skip("invalid_json")
                continue
            if not isinstance(row, dict):
                skip("row_not_object")
                continue
            if "ipa" not in row:
                skip("missing_ipa")
                continue
            ipa = row["ipa"]
            if not isinstance(ipa, str):
                skip("ipa_not_string")
                continue
            if not ipa.strip():
                skip("empty_ipa")
                continue
            language = row.get("language")
            if not isinstance(language, str) or not language.strip():
                skip("missing_language")
                continue
            language = language.strip()
            try:
                parts = [
                    pc.decompose_segment(tok.text)
                    for tok in pc.v2.segment_utterance(ipa, pc.SEGMENTER_CONFIG)
                ]
            except Exception:
                skip("segmentation_failed")
                continue
            if not any(p.base_key is not None or p.unknown for p in parts):
                skip("no_phonetic_segments")
                continue
            duration = pc._valid_duration(row)
            duration_invalid = "duration" in row and duration is None
            combo_tokens = tuple(
                (p.base_key, modifier)  # type: ignore[arg-type]
                for p in parts
                if p.base_key is not None
                for modifier in p.modifiers
            )
            modifier_tokens = tuple(
                (p.base_key, ch, name)  # type: ignore[arg-type]
                for p in parts
                if p.base_key is not None
                for ch, name in p.modifier_pairs
            )
            rows.append(
                PoolRow(
                    index=len(rows),
                    line_no=line_no,
                    row=row,
                    filename=_row_filename(row, line_no),
                    language=language,
                    speaker=pc._speaker_value(row),
                    duration_seconds=duration,
                    duration_invalid=duration_invalid,
                    cost_seconds=float(duration) if duration is not None else default_seconds,
                    segments=tuple(p.segment_key for p in parts if p.segment_key),
                    bases=tuple(
                        p.base_key for p in parts if p.base_key is not None  # type: ignore[misc]
                    ),
                    base_segments=frozenset(
                        p.base_key for p in parts if p.base_key is not None  # type: ignore[misc]
                    ),
                    plain_bases=frozenset(
                        p.base_key
                        for p in parts
                        if p.base_key is not None and not p.modifiers  # type: ignore[misc]
                    ),
                    combos=frozenset(combo_tokens),
                    combo_tokens=combo_tokens,
                    modifier_tokens=modifier_tokens,
                    char_hosts=frozenset(
                        (ch, p.base_key)  # type: ignore[arg-type]
                        for p in parts
                        if p.base_key is not None
                        for ch, _name in p.modifier_pairs
                    ),
                    modifier_hosts=frozenset(
                        (modifier, base) for base, modifier in combo_tokens
                    ),
                )
            )
    eligible = [r for r in rows if not (r.combos & holdouts)]
    held_out = [r for r in rows if r.combos & holdouts]
    scores = compute_contrast_scores(eligible)
    for r in eligible:
        r.contrast_score = scores.get(r.index, 0)
    return LoadedPool(
        path=str(pool_path),
        rows=rows,
        eligible_rows=eligible,
        held_out_rows=held_out,
        rows_total=rows_total_counter,
        blank_lines=blank_lines,
        skipped_reasons=skipped,
    )


# --------------------------------------------------------------------- budget

def _validate_budget(
    max_minutes: Any, max_rows: Any, max_per_speaker: Any, seed: Any
) -> tuple[float | None, int | None, int | None, int]:
    minutes: float | None = None
    if max_minutes is not None:
        if isinstance(max_minutes, bool) or not isinstance(max_minutes, (int, float)):
            raise ValueError("max_minutes must be a number >= 0 or None")
        minutes = float(max_minutes)
        if not math.isfinite(minutes) or minutes < 0:
            raise ValueError("max_minutes must be finite and >= 0")
    rows_cap: int | None = None
    if max_rows is not None:
        if isinstance(max_rows, bool) or not isinstance(max_rows, int):
            raise ValueError("max_rows must be an int >= 0 or None")
        if max_rows < 0:
            raise ValueError("max_rows must be >= 0")
        rows_cap = max_rows
    speaker_cap: int | None = None
    if max_per_speaker is not None:
        if isinstance(max_per_speaker, bool) or not isinstance(max_per_speaker, int):
            raise ValueError("max_per_speaker must be an int >= 0 or None")
        if max_per_speaker < 0:
            raise ValueError("max_per_speaker must be >= 0")
        speaker_cap = max_per_speaker
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    return minutes, rows_cap, speaker_cap, seed


def _normalise_strategy(strategy: Any) -> str:
    if not isinstance(strategy, str):
        raise ValueError(f"strategy must be a string, one of {list(STRATEGIES)}")
    canonical = _STRATEGY_ALIASES.get(strategy.strip())
    if canonical is None:
        raise ValueError(
            f"unknown strategy {strategy!r}; expected one of {list(STRATEGIES)}"
        )
    return canonical


class _BudgetState:
    def __init__(
        self,
        max_minutes: float | None,
        max_rows: int | None,
        max_per_speaker: int | None,
    ) -> None:
        self.max_minutes = max_minutes
        self.max_rows = max_rows
        self.max_per_speaker = max_per_speaker
        self.total_minutes = 0.0
        self.speaker_counts: Counter = Counter()
        self.count = 0

    def can_add(self, row: PoolRow) -> bool:
        if self.max_rows is not None and self.count + 1 > self.max_rows:
            return False
        if (
            self.max_minutes is not None
            and self.total_minutes + row.cost_minutes > self.max_minutes + _EPS
        ):
            return False
        if (
            self.max_per_speaker is not None
            and row.speaker is not None
            and self.speaker_counts[row.speaker] + 1 > self.max_per_speaker
        ):
            return False
        return True

    def add(self, row: PoolRow) -> None:
        self.count += 1
        self.total_minutes += row.cost_minutes
        if row.speaker is not None:
            self.speaker_counts[row.speaker] += 1


def _coverage_gains(
    row: PoolRow,
    covered_bases: set[str],
    covered_combos: set[tuple[str, str]],
    covered_char_hosts: set[tuple[str, str]],
) -> tuple[int, int, int]:
    return (
        len(row.base_segments - covered_bases),
        len(row.combos - covered_combos),
        len(row.char_hosts - covered_char_hosts),
    )


def _gain_key(gains: tuple[int, int, int], row: PoolRow) -> tuple[float, ...]:
    cost = row.scoring_cost_minutes
    return (-(gains[0] / cost), -(gains[1] / cost), -(gains[2] / cost))


# ------------------------------------------------------------------ strategies

def _select_random_matched(
    rows: list[PoolRow], state: _BudgetState, seed: int
) -> list[PoolRow]:
    def key(r: PoolRow) -> tuple[str, str, int]:
        digest = hashlib.sha256(f"{seed}\x00{r.filename}".encode("utf-8")).hexdigest()
        return digest, r.filename, r.index

    selected: list[PoolRow] = []
    for row in sorted(rows, key=key):
        if state.can_add(row):
            state.add(row)
            selected.append(row)
    return selected


def _select_coverage_greedy(rows: list[PoolRow], state: _BudgetState) -> list[PoolRow]:
    selected: list[PoolRow] = []
    remaining = list(rows)
    covered_bases: set[str] = set()
    covered_combos: set[tuple[str, str]] = set()
    covered_char_hosts: set[tuple[str, str]] = set()
    while remaining:
        best: PoolRow | None = None
        best_gains = (0, 0, 0)
        best_key: tuple[Any, ...] | None = None
        for row in remaining:
            if not state.can_add(row):
                continue
            gains = _coverage_gains(row, covered_bases, covered_combos, covered_char_hosts)
            key = _gain_key(gains, row) + (row.filename, row.index)
            if best_key is None or key < best_key:
                best, best_gains, best_key = row, gains, key
        if best is None or best_gains == (0, 0, 0):
            break
        state.add(best)
        selected.append(best)
        remaining.remove(best)
        covered_bases.update(best.base_segments)
        covered_combos.update(best.combos)
        covered_char_hosts.update(best.char_hosts)
    return selected


def _select_host_balanced(rows: list[PoolRow], state: _BudgetState) -> list[PoolRow]:
    selected: list[PoolRow] = []
    remaining = list(rows)
    universe = sorted({m for r in rows for _b, m in r.combos})
    hosts: dict[str, set[str]] = {m: set() for m in universe}
    covered_bases: set[str] = set()
    covered_combos: set[tuple[str, str]] = set()
    covered_char_hosts: set[tuple[str, str]] = set()
    while remaining:
        counts = {m: len(hosts[m]) for m in universe}
        current_min = min(counts.values()) if counts else 0
        minimal = {m for m, c in counts.items() if c == current_min} if counts else set()
        best: PoolRow | None = None
        best_key: tuple[Any, ...] | None = None
        best_progress: tuple[int, int, tuple[int, int, int]] | None = None
        for row in remaining:
            if not state.can_add(row):
                continue
            after = dict(counts)
            minimal_new = 0
            touched: set[str] = set()
            for modifier, base in row.modifier_hosts:
                if modifier in after and base not in hosts[modifier]:
                    after[modifier] += 1
                    touched.add(modifier)
            if minimal:
                minimal_new = sum(1 for m in minimal if m in touched)
            min_after = min(after.values()) if after else 0
            gains = _coverage_gains(row, covered_bases, covered_combos, covered_char_hosts)
            key = (-min_after, -minimal_new) + _gain_key(gains, row) + (row.filename, row.index)
            if best_key is None or key < best_key:
                best, best_key = row, key
                best_progress = (min_after, minimal_new, gains)
        if best is None or best_progress is None:
            break
        min_after, minimal_new, gains = best_progress
        if min_after <= current_min and minimal_new == 0 and gains == (0, 0, 0):
            break
        state.add(best)
        selected.append(best)
        remaining.remove(best)
        for modifier, base in best.modifier_hosts:
            if modifier in hosts:
                hosts[modifier].add(base)
        covered_bases.update(best.base_segments)
        covered_combos.update(best.combos)
        covered_char_hosts.update(best.char_hosts)
    return selected


def _select_contrast_dense(rows: list[PoolRow], state: _BudgetState) -> list[PoolRow]:
    scores = compute_contrast_scores(rows)
    ordered = sorted(
        rows,
        key=lambda r: (
            -(scores.get(r.index, 0) / r.scoring_cost_minutes),
            r.filename,
            r.index,
        ),
    )
    selected: list[PoolRow] = []
    for row in ordered:
        if scores.get(row.index, 0) <= 0:
            continue
        if state.can_add(row):
            state.add(row)
            selected.append(row)
    return selected


# ------------------------------------------------------------------- mpi_lite

_AXIS_CACHE: dict[str, np.ndarray] = {}


def axis_names() -> tuple[str, ...]:
    """The base-feature axes of the ``mpi_lite`` design (schema_v3 EVENT_NAMES)."""
    return tuple(pc.v3.EVENT_NAMES)


def base_axis_vector(base: str) -> np.ndarray:
    """Axis vector of one base segment over ``axis_names()`` (a copy)."""
    cached = _AXIS_CACHE.get(base)
    if cached is not None:
        return cached.copy()
    vector = np.zeros(len(axis_names()), dtype=float)
    try:
        full = pc.v3.segment_feature_vector(base)
        index = pc.v3.FEATURE_INDEX
        vector = np.array(
            [
                max(full[index[f"e1_{name}"]], full[index[f"e2_{name}"]])
                for name in axis_names()
            ],
            dtype=float,
        )
    except Exception:
        for name in _FALLBACK_AXES.get(base, ()):  # documented fallback table
            if name in axis_names():
                vector[axis_names().index(name)] = 1.0
    _AXIS_CACHE[base] = vector
    return vector.copy()


@dataclass
class MpiLiteState:
    """Per-modifier ``I + X^T X`` grams plus combo counts for ``mpi_lite``."""

    dim: int = field(default_factory=lambda: len(axis_names()))
    grams: dict[str, np.ndarray] = field(default_factory=dict)
    combo_counts: Counter = field(default_factory=Counter)

    def _gram_for(self, modifier: str) -> np.ndarray:
        gram = self.grams.get(modifier)
        if gram is None:
            gram = np.eye(self.dim, dtype=float)
            self.grams[modifier] = gram
        return gram

    def gain_breakdown(self, row: PoolRow) -> dict[str, float]:
        """Exact marginal gain of adding ``row`` (no state mutation)."""
        local: dict[str, np.ndarray] = {}
        counts = Counter(self.combo_counts)
        logdet_gain = 0.0
        combo_gain = 0.0
        for base, modifier in row.combo_tokens:
            gram = local.get(modifier)
            if gram is None:
                gram = self.grams.get(modifier, np.eye(self.dim)).copy()
                local[modifier] = gram
            x = base_axis_vector(base)
            if float(x @ x) > 0.0:
                quad = float(x @ np.linalg.solve(gram, x))
                logdet_gain += math.log1p(max(quad, 0.0))
                gram += np.outer(x, x)
            n = counts[(base, modifier)]
            combo_gain += MPI_COMBO_WEIGHT * (
                math.log1p((n + 1) / MPI_TAU) - math.log1p(n / MPI_TAU)
            )
            counts[(base, modifier)] += 1
        total = logdet_gain + combo_gain
        return {
            "total_gain": float(total),
            "logdet_gain": float(logdet_gain),
            "combo_saturation_gain": float(combo_gain),
            "gain_per_minute": float(total / row.scoring_cost_minutes),
        }

    def total_gain(self, row: PoolRow) -> float:
        return self.gain_breakdown(row)["total_gain"]

    def add_row(self, row: PoolRow) -> None:
        for base, modifier in row.combo_tokens:
            gram = self._gram_for(modifier)
            x = base_axis_vector(base)
            if float(x @ x) > 0.0:
                gram += np.outer(x, x)
            self.combo_counts[(base, modifier)] += 1


def mpi_state_for_rows(selected: Iterable[PoolRow]) -> MpiLiteState:
    state = MpiLiteState()
    for row in selected:
        state.add_row(row)
    return state


def mpi_lite_gain_breakdown(selected: Iterable[PoolRow], candidate: PoolRow) -> dict[str, float]:
    """Gain breakdown of ``candidate`` after ``selected`` (per-minute included)."""
    return mpi_state_for_rows(selected).gain_breakdown(candidate)


def mpi_lite_gain(selected: Iterable[PoolRow], candidate: PoolRow) -> float:
    """Total (not per-minute) ``mpi_lite`` marginal gain of ``candidate``."""
    return mpi_lite_gain_breakdown(selected, candidate)["total_gain"]


def _select_mpi_lite(rows: list[PoolRow], state: _BudgetState) -> list[PoolRow]:
    selected: list[PoolRow] = []
    remaining = list(rows)
    mpi = MpiLiteState()
    while remaining:
        best: PoolRow | None = None
        best_key: tuple[Any, ...] | None = None
        best_gain = 0.0
        for row in remaining:
            if not state.can_add(row):
                continue
            breakdown = mpi.gain_breakdown(row)
            key = (-breakdown["gain_per_minute"], row.filename, row.index)
            if best_key is None or key < best_key:
                best, best_key, best_gain = row, key, breakdown["total_gain"]
        if best is None or best_gain <= 1e-12:
            break
        state.add(best)
        mpi.add_row(best)
        selected.append(best)
        remaining.remove(best)
    return selected


def select_rows(
    rows: Iterable[PoolRow] | LoadedPool,
    strategy: str = "coverage_greedy",
    *,
    max_minutes: float | None = None,
    max_rows: int | None = None,
    max_per_speaker: int | None = None,
    seed: int = 0,
) -> list[PoolRow]:
    """Select rows under the budgets with ``strategy`` (selection order).

    ``rows`` may be a ``LoadedPool`` (its eligible rows are used) or an
    iterable of ``PoolRow`` (assumed already eligibility-filtered).
    """
    canonical = _normalise_strategy(strategy)
    minutes, rows_cap, speaker_cap, seed = _validate_budget(
        max_minutes, max_rows, max_per_speaker, seed
    )
    if isinstance(rows, LoadedPool):
        pool_rows = list(rows.eligible_rows)
    else:
        pool_rows = list(rows)
    state = _BudgetState(minutes, rows_cap, speaker_cap)
    if canonical == "random_matched":
        return _select_random_matched(pool_rows, state, seed)
    if canonical == "coverage_greedy":
        return _select_coverage_greedy(pool_rows, state)
    if canonical == "host_balanced":
        return _select_host_balanced(pool_rows, state)
    if canonical == "contrast_dense":
        return _select_contrast_dense(pool_rows, state)
    if canonical == "mpi_lite":
        return _select_mpi_lite(pool_rows, state)
    raise AssertionError(f"unhandled strategy {canonical}")  # pragma: no cover


# ----------------------------------------------------------------------- stats

def summarize_selection(
    selected: Iterable[PoolRow],
    *,
    pool_rows: Iterable[PoolRow] | None = None,
    strategy: str | None = None,
) -> dict[str, Any]:
    """Coverage/totals summary of a selection (report-ready, deterministic)."""
    selected_rows = list(selected)
    universe = sorted(
        {m for r in (pool_rows if pool_rows is not None else selected_rows) for _b, m in r.combos}
    )
    segment_counts: Counter = Counter()
    base_counts: Counter = Counter()
    combo_counts: Counter = Counter()
    char_hosts: set[tuple[str, str]] = set()
    hosts_by_modifier: dict[str, set[str]] = {}
    chars_by_modifier: dict[str, set[str]] = {}
    speakers: set[str] = set()
    for r in selected_rows:
        segment_counts.update(r.segments)
        base_counts.update(r.bases)
        combo_counts.update(r.combo_tokens)
        char_hosts.update(r.char_hosts)
        if r.speaker is not None:
            speakers.add(r.speaker)
        for base, modifier in r.combo_tokens:
            hosts_by_modifier.setdefault(modifier, set()).add(base)
        for _base, ch, modifier in r.modifier_tokens:
            chars_by_modifier.setdefault(modifier, set()).add(ch)
    modifier_hosts = {
        m: {
            "hosts": sorted(hosts_by_modifier.get(m, set())),
            "host_count": len(hosts_by_modifier.get(m, set())),
            "tokens": int(sum(c for (b, mm), c in combo_counts.items() if mm == m)),
            "characters": sorted(chars_by_modifier.get(m, set())),
        }
        for m in universe
        if m in hosts_by_modifier
    }
    per_modifier_host_count = {
        m: len(hosts_by_modifier.get(m, set())) for m in universe
    }
    present_counts = [len(v) for v in hosts_by_modifier.values()]
    coverage = {
        "segments": sorted(segment_counts),
        "segment_count": len(segment_counts),
        "segment_counts": {k: int(segment_counts[k]) for k in sorted(segment_counts)},
        "base_segments": sorted(base_counts),
        "base_segment_count": len(base_counts),
        "combos": [[b, m] for b, m in sorted(combo_counts)],
        "combo_count": len(combo_counts),
        "combo_counts": {
            f"{b}|{m}": int(combo_counts[(b, m)]) for b, m in sorted(combo_counts)
        },
        "modifier_hosts": modifier_hosts,
        "host_count": int(sum(per_modifier_host_count[m] for m in modifier_hosts)),
        "modifier_character_hosts": [[c, h] for c, h in sorted(char_hosts)],
        "modifier_character_host_count": len(char_hosts),
        "per_modifier_host_count": per_modifier_host_count,
        "min_host_count": (
            min(per_modifier_host_count.values()) if per_modifier_host_count else None
        ),
        "min_host_count_among_present_modifiers": (
            min(present_counts) if present_counts else None
        ),
    }
    stats: dict[str, Any] = {
        "strategy": strategy,
        "row_count": len(selected_rows),
        "rows": len(selected_rows),
        "total_seconds": _round6(sum(r.cost_seconds for r in selected_rows)),
        "total_minutes": _round6(sum(r.cost_minutes for r in selected_rows)),
        "speaker_count": len(speakers),
        "speakers": sorted(speakers),
        "rows_without_speaker": sum(1 for r in selected_rows if r.speaker is None),
        "rows_charged_default_duration": sum(
            1 for r in selected_rows if r.charged_default_duration
        ),
        "rows_with_invalid_duration": sum(1 for r in selected_rows if r.duration_invalid),
        "valid_duration_seconds": _round6(
            sum(r.duration_seconds for r in selected_rows if r.duration_seconds is not None)
        ),
        "token_count": int(sum(len(r.segments) for r in selected_rows)),
        "languages": sorted({r.language for r in selected_rows}),
        "filenames": [r.filename for r in selected_rows],
        # Flattened coverage aliases (the comparable headline numbers).
        "segment_count": coverage["segment_count"],
        "base_segment_count": coverage["base_segment_count"],
        "combo_count": coverage["combo_count"],
        "host_count": coverage["host_count"],
        "modifier_character_host_count": coverage["modifier_character_host_count"],
        "min_host_count": coverage["min_host_count"],
        "coverage": coverage,
    }
    return stats


def _compact_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "strategy",
        "row_count",
        "total_minutes",
        "speaker_count",
        "segment_count",
        "base_segment_count",
        "combo_count",
        "host_count",
        "modifier_character_host_count",
        "min_host_count",
    )
    return {k: stats.get(k) for k in keys}


def build_report(
    loaded: LoadedPool,
    selected: Iterable[PoolRow],
    *,
    strategy: str,
    max_minutes: float | None = None,
    max_rows: int | None = None,
    max_per_speaker: int | None = None,
    seed: int = 0,
    default_duration_seconds: float = DEFAULT_DURATION_SECONDS,
    holdout_combos: Iterable[Any] | None = None,
    compare_all: bool = False,
) -> dict[str, Any]:
    """Build the deterministic report dict for one selection."""
    canonical = _normalise_strategy(strategy)
    minutes, rows_cap, speaker_cap, seed = _validate_budget(
        max_minutes, max_rows, max_per_speaker, seed
    )
    _validate_default_duration(default_duration_seconds)
    stats = summarize_selection(
        selected, pool_rows=loaded.eligible_rows, strategy=canonical
    )
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "strategy": canonical,
        "segmenter": pc.SEGMENTER_CONFIG.to_json(),
        "pool_path": loaded.path,
        "budget": {
            "max_minutes": minutes,
            "budget_minutes": minutes,
            "max_rows": rows_cap,
            "max_per_speaker": speaker_cap,
            "seed": seed,
            "default_duration_seconds": float(default_duration_seconds),
        },
        "holdout_combos": [
            [b, m] for b, m in sorted(_normalise_holdout_combos(holdout_combos))
        ],
        "pool_stats": {
            "rows_total": loaded.rows_total,
            "rows_used": loaded.rows_used,
            "rows_skipped": loaded.rows_skipped,
            "blank_lines": loaded.blank_lines,
            "skipped_reasons": {
                k: int(loaded.skipped_reasons[k]) for k in sorted(loaded.skipped_reasons)
            },
            "eligible_row_count": len(loaded.eligible_rows),
            "held_out_row_count": len(loaded.held_out_rows),
            "held_out_filenames": [r.filename for r in loaded.held_out_rows],
            "rows_charged_default_duration": sum(
                1 for r in loaded.rows if r.charged_default_duration
            ),
            "rows_with_invalid_duration": sum(
                1 for r in loaded.rows if r.duration_invalid
            ),
        },
        "selected": stats,
        "coverage": stats["coverage"],
        "row_count": stats["row_count"],
        "total_minutes": stats["total_minutes"],
        "total_seconds": stats["total_seconds"],
        "speaker_count": stats["speaker_count"],
        "segment_count": stats["segment_count"],
        "combo_count": stats["combo_count"],
        "host_count": stats["host_count"],
        "min_host_count": stats["min_host_count"],
        "stats_by_strategy": None,
    }
    if compare_all:
        comparison: dict[str, Any] = {}
        for name in STRATEGIES:
            other = select_rows(
                loaded.eligible_rows,
                name,
                max_minutes=minutes,
                max_rows=rows_cap,
                max_per_speaker=speaker_cap,
                seed=seed,
            )
            comparison[name] = _compact_stats(
                summarize_selection(other, pool_rows=loaded.eligible_rows, strategy=name)
            )
        report["stats_by_strategy"] = comparison
    return report


def run_selection(
    pool_path: str | Path,
    *,
    strategy: str = "coverage_greedy",
    max_minutes: float | None = None,
    max_rows: int | None = None,
    max_per_speaker: int | None = None,
    seed: int = 0,
    default_duration_seconds: float = DEFAULT_DURATION_SECONDS,
    holdout_combos: Iterable[Any] | None = None,
    compare_all: bool = False,
) -> tuple[list[PoolRow], dict[str, Any]]:
    """Load ``pool_path``, select with ``strategy``, and build the report."""
    loaded = load_pool(
        pool_path,
        default_duration_seconds=default_duration_seconds,
        holdout_combos=holdout_combos,
    )
    selected = select_rows(
        loaded,
        strategy,
        max_minutes=max_minutes,
        max_rows=max_rows,
        max_per_speaker=max_per_speaker,
        seed=seed,
    )
    report = build_report(
        loaded,
        selected,
        strategy=strategy,
        max_minutes=max_minutes,
        max_rows=max_rows,
        max_per_speaker=max_per_speaker,
        seed=seed,
        default_duration_seconds=default_duration_seconds,
        holdout_combos=holdout_combos,
        compare_all=compare_all,
    )
    return selected, report


def compare_strategies(
    rows: Iterable[PoolRow] | LoadedPool,
    *,
    max_minutes: float | None = None,
    max_rows: int | None = None,
    max_per_speaker: int | None = None,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Compact stats for every strategy under identical budgets/eligibility."""
    pool_rows = list(rows.eligible_rows) if isinstance(rows, LoadedPool) else list(rows)
    out: dict[str, dict[str, Any]] = {}
    for name in STRATEGIES:
        selected = select_rows(
            pool_rows,
            name,
            max_minutes=max_minutes,
            max_rows=max_rows,
            max_per_speaker=max_per_speaker,
            seed=seed,
        )
        out[name] = _compact_stats(
            summarize_selection(selected, pool_rows=pool_rows, strategy=name)
        )
    return out


# ----------------------------------------------------------------------- output

def write_selected(selected: Iterable[PoolRow], path: str | Path) -> Path:
    out_path = Path(path)
    lines = [
        json.dumps(r.row, ensure_ascii=False, sort_keys=True) for r in selected
    ]
    out_path.write_text(
        "".join(line + "\n" for line in lines), encoding="utf-8"
    )
    return out_path


def write_report(report: Mapping[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


# -------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pool", nargs="?", type=Path, help="pool manifest JSONL")
    parser.add_argument(
        "--pool", "--pool-file", "--input", dest="pool_file", type=Path,
        help="pool manifest JSONL (alternative to the positional argument)",
    )
    parser.add_argument(
        "--strategy", choices=list(STRATEGIES), default="coverage_greedy",
        help="selection strategy (default: coverage_greedy)",
    )
    parser.add_argument(
        "--budget-minutes", "--max-minutes", dest="max_minutes", type=float,
        default=None,
        help="charged-minutes budget (valid durations are seconds; "
        "missing/invalid durations are charged --default-duration seconds)",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="row budget")
    parser.add_argument(
        "--max-per-speaker", type=int, default=None,
        help="per-speaker row cap (rows without a speaker are uncapped)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for random_matched")
    parser.add_argument(
        "--default-duration", type=float, default=DEFAULT_DURATION_SECONDS,
        help="seconds charged for rows without a valid duration (default: %(default)s)",
    )
    parser.add_argument(
        "--holdout-combo", action="append", default=[], metavar="BASE|MODIFIER",
        help="exclude every row containing this (base, modifier) combo from "
        "eligibility (evaluation-only rows); repeatable",
    )
    parser.add_argument(
        "--out", "--output", dest="out", type=Path, default=None,
        help="write selected rows (JSONL, selection order) to this file",
    )
    parser.add_argument(
        "--report", type=Path, default=None,
        help="write the JSON report to this file (stdout if omitted)",
    )
    parser.add_argument(
        "--compare-all", dest="compare_all", action="store_true", default=True,
        help="include every strategy's compact stats under the same budget "
        "in the report (default)",
    )
    parser.add_argument(
        "--no-compare-all", dest="compare_all", action="store_false",
        help="only report the requested strategy",
    )
    args = parser.parse_args(argv)
    pool_path = args.pool_file or args.pool
    if pool_path is None:
        parser.error("give a pool manifest (positional or --pool)")
    if args.pool is not None and args.pool_file is not None and args.pool != args.pool_file:
        parser.error("give the pool manifest only once (positional and --pool differ)")
    if args.max_minutes is None and args.max_rows is None:
        parser.error("give a budget: --budget-minutes/--max-minutes and/or --max-rows")
    if args.max_minutes is not None and (
        not math.isfinite(args.max_minutes) or args.max_minutes < 0
    ):
        parser.error("--budget-minutes must be finite and >= 0")
    if args.max_rows is not None and args.max_rows < 0:
        parser.error("--max-rows must be >= 0")
    if args.max_per_speaker is not None and args.max_per_speaker < 0:
        parser.error("--max-per-speaker must be >= 0")
    if not math.isfinite(args.default_duration) or args.default_duration < 0:
        parser.error("--default-duration must be finite and >= 0 seconds")
    try:
        holdouts = _normalise_holdout_combos(args.holdout_combo)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        selected, report = run_selection(
            pool_path,
            strategy=args.strategy,
            max_minutes=args.max_minutes,
            max_rows=args.max_rows,
            max_per_speaker=args.max_per_speaker,
            seed=args.seed,
            default_duration_seconds=args.default_duration,
            holdout_combos=holdouts,
            compare_all=args.compare_all,
        )
        if args.out is not None:
            write_selected(selected, args.out)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.report is not None:
        try:
            write_report(report, args.report)
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

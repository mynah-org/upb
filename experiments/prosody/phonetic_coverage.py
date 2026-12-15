#!/usr/bin/env python3
"""Phonetic coverage of pool manifests: what a pool adds, in segments not hours.

Pure-Python CPU tool (stdlib + ``upbn.phonetics_v2`` + ``upbn.schema_v3``; both
verified to import without torch). It answers, for one or more JSONL pool
manifests whose rows carry at least ``ipa`` and ``language`` (optionally
``speaker`` and ``duration``):

* per-pool / per-language segment inventory and token counts, speaker counts
  and duration percentiles;
* modifier host coverage: for each modifier (by name and by character), the
  base segments it occurs on -- the ">= 3 hosts per modifier" basis view;
* distinct base segments and distinct (base, modifier) combos (the
  feature-pair coverage proxy);
* a greedy marginal-gain ranking of candidate pools over an already selected
  base pool: new base segments, then new (base, modifier) combos, then new
  (modifier character, host) pairs, with deterministic tie-breaking.

Segmentation uses the config pattern used elsewhere in ``experiments/prosody``
(e.g. ``build_manifest.py``): ``SegmenterConfig(stress="attach",
keep_punctuation=True, feature_version=2)``.

Definitions (the coverage proxy, stated once so numbers are comparable):

* Segment inventory keys are stress-stripped segment texts
  (``phonetics_v2.base_segment_key``): ``ˈk`` and ``k`` are one segment.
  Punctuation/unknown tokens are counted there because
  ``keep_punctuation=True``; they never become bases.
* A token's *base key* is its single parsed base, or, for a multi-base token
  (tie/ZWJ-joined, e.g. affricate ``t͡ʃ``), the bases joined with U+0361 in
  written order. ``t͡ʃ`` is thus one base segment, distinct from ``t``/``ʃ``.
* *Modifiers* are the secondary/combining markers exposed by
  ``schema_v3.parse`` / ``phonetics_v2`` (``SPACING_MODIFIERS`` + non-tone
  ``COMBINING`` + ``ᶢ``), plus the context-dependent ``ᵑ`` (``click_nasal``
  before a click base, else ``prenasalized``, mirroring schema_v3). Stress
  and tone marks are suprasegmentals, not segment modifiers, and are
  excluded from host/combo coverage.
* Combos are (base key, modifier *name*) pairs. The greedy third criterion
  is (modifier *character*, host) pairs, which can gain when a new glyph for
  a known modifier (``ˁ`` vs ``ˤ``, both pharyngealized) appears on a known
  host; name-level combos cannot, so the two criteria are not identical.
* ``duration`` is read only under that exact key, only when a non-bool,
  finite, >= 0 number; invalid values are counted, never fatal.
  ``speaker`` counts distinct non-empty strings (or ints, stringified).
* Blank lines are ignored (counted separately). Every other bad row is
  skipped with a reason code and counted; a bad row never aborts the pool.
  A row is usable only if some token parses to a base or an unknown symbol
  (the ``build_manifest._has_phonetic_token`` convention); punctuation- or
  stress-only rows are skipped as ``no_phonetic_segments``.

CLI:
  ``phonetic_coverage.py POOL.jsonl[...``          -> JSON summary
  ``phonetic_coverage.py --base B --candidates A B ...`` -> greedy rounds
Output is deterministic JSON (sorted keys, sorted lists).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# Keep the documented ``python3 path/to/phonetic_coverage.py`` invocation
# self-contained when called from outside the checkout root (same pattern as
# build_manifest.py in this directory).
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from upbn import phonetics_v2 as v2  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402

SCHEMA = "upb-phonetic-coverage/1"
SEGMENTER_CONFIG = v2.SegmenterConfig(stress="attach", keep_punctuation=True, feature_version=2)
SKIPPED_EXAMPLE_LIMIT = 10
_TIE = "͡"  # U+0361, canonical joiner for multi-base (tied) tokens
_STRESS_MODIFIERS = frozenset({"stress_primary", "stress_secondary"})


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
        if name is not None and name not in _STRESS_MODIFIERS:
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


def _duration_summary(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)

    def percentile(p: float) -> float:
        if len(ordered) == 1:
            return float(ordered[0])
        rank = (p / 100.0) * (len(ordered) - 1)
        lo = int(math.floor(rank))
        hi = int(math.ceil(rank))
        if lo == hi:
            return float(ordered[lo])
        frac = rank - lo
        return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)

    total = float(sum(ordered))
    return {
        "count": len(ordered),
        "total": round(total, 6),
        "mean": round(total / len(ordered), 6),
        "min": round(float(ordered[0]), 6),
        "max": round(float(ordered[-1]), 6),
        "p25": round(percentile(25), 6),
        "p50": round(percentile(50), 6),
        "p75": round(percentile(75), 6),
        "p95": round(percentile(95), 6),
    }


def _speaker_value(row: dict[str, Any]) -> str | None:
    value = row.get("speaker")
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def _valid_duration(row: dict[str, Any]) -> float | None:
    value = row.get("duration")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


@dataclass
class CoverageAccumulator:
    rows: int = 0
    token_count: int = 0
    segment_counts: Counter = field(default_factory=Counter)
    base_segment_counts: Counter = field(default_factory=Counter)
    combo_counts: Counter = field(default_factory=Counter)  # (base, modifier-name)
    # name -> {"hosts": set, "characters": set, "tokens": int}
    modifier_hosts: dict[str, dict[str, Any]] = field(default_factory=dict)
    # character -> {"modifiers": set, "hosts": set, "tokens": int}
    modifier_hosts_by_character: dict[str, dict[str, Any]] = field(default_factory=dict)
    character_hosts: set[tuple[str, str]] = field(default_factory=set)  # (char, host)
    speakers: set[str] = field(default_factory=set)
    rows_with_speaker: int = 0
    durations: list[float] = field(default_factory=list)
    invalid_duration_rows: int = 0
    unknown_characters: Counter = field(default_factory=Counter)
    unknown_token_count: int = 0

    def add_row(
        self,
        parts: Iterable[SegmentParts],
        *,
        speaker: str | None,
        duration: float | None,
        duration_invalid: bool,
    ) -> None:
        self.rows += 1
        if speaker is not None:
            self.speakers.add(speaker)
            self.rows_with_speaker += 1
        if duration is not None:
            self.durations.append(duration)
        if duration_invalid:
            self.invalid_duration_rows += 1
        for part in parts:
            self.token_count += 1
            if part.segment_key:  # a stress-only token strips to ""; not an inventory segment
                self.segment_counts[part.segment_key] += 1
            if part.unknown:
                self.unknown_token_count += 1
                self.unknown_characters.update(part.unknown)
            if part.base_key is None:
                continue
            self.base_segment_counts[part.base_key] += 1
            for modifier in part.modifiers:
                self.combo_counts[(part.base_key, modifier)] += 1
                info = self.modifier_hosts.setdefault(
                    modifier, {"hosts": set(), "characters": set(), "tokens": 0}
                )
                info["hosts"].add(part.base_key)
                info["characters"].update(
                    ch for ch, name in part.modifier_pairs if name == modifier
                )
                info["tokens"] += 1
            for ch, name in part.modifier_pairs:
                self.character_hosts.add((ch, part.base_key))
                info = self.modifier_hosts_by_character.setdefault(
                    ch, {"modifiers": set(), "hosts": set(), "tokens": 0}
                )
                info["modifiers"].add(name)
                info["hosts"].add(part.base_key)
                info["tokens"] += 1

    def finalize(self, language: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if language is not None:
            out["language"] = language
        out.update(
            {
                "rows": self.rows,
                "token_count": self.token_count,
                "segment_counts": {k: self.segment_counts[k] for k in sorted(self.segment_counts)},
                "segment_inventory": sorted(self.segment_counts),
                "segment_inventory_size": len(self.segment_counts),
                "base_segment_counts": {
                    k: self.base_segment_counts[k] for k in sorted(self.base_segment_counts)
                },
                "base_segments": sorted(self.base_segment_counts),
                "base_segment_count": len(self.base_segment_counts),
                "base_modifier_combos": [[b, m] for b, m in sorted(self.combo_counts)],
                "base_modifier_combo_count": len(self.combo_counts),
                "modifier_hosts": {
                    name: {
                        "characters": sorted(info["characters"]),
                        "hosts": sorted(info["hosts"]),
                        "host_count": len(info["hosts"]),
                        "tokens": info["tokens"],
                    }
                    for name, info in sorted(self.modifier_hosts.items())
                },
                "modifier_hosts_by_character": {
                    ch: {
                        "hosts": sorted(info["hosts"]),
                        "host_count": len(info["hosts"]),
                        "modifier": (
                            next(iter(info["modifiers"])) if len(info["modifiers"]) == 1 else None
                        ),
                        "modifiers": sorted(info["modifiers"]),
                        "tokens": info["tokens"],
                    }
                    for ch, info in sorted(self.modifier_hosts_by_character.items())
                },
                "speaker_count": len(self.speakers),
                "rows_with_speaker": self.rows_with_speaker,
                "rows_without_speaker": self.rows - self.rows_with_speaker,
                "duration": _duration_summary(self.durations),
                "invalid_duration_rows": self.invalid_duration_rows,
                "unknown_characters": sorted(self.unknown_characters),
                "unknown_token_count": self.unknown_token_count,
            }
        )
        return out


@dataclass
class PoolAnalysis:
    pool: str
    rows_total: int = 0
    rows_used: int = 0
    blank_lines: int = 0
    skipped_reasons: Counter = field(default_factory=Counter)
    skipped_examples: list[dict[str, Any]] = field(default_factory=list)
    languages: dict[str, CoverageAccumulator] = field(default_factory=dict)
    pooled: CoverageAccumulator = field(default_factory=CoverageAccumulator)

    @property
    def rows_skipped(self) -> int:
        return sum(self.skipped_reasons.values())

    def _skip(self, line_no: int, reason: str) -> None:
        self.skipped_reasons[reason] += 1
        if len(self.skipped_examples) < SKIPPED_EXAMPLE_LIMIT:
            self.skipped_examples.append({"line": line_no, "reason": reason})

    def summary(self) -> dict[str, Any]:
        return {
            "pool": self.pool,
            "rows_total": self.rows_total,
            "rows_used": self.rows_used,
            "rows_skipped": self.rows_skipped,
            "blank_lines": self.blank_lines,
            "skipped_reasons": {k: self.skipped_reasons[k] for k in sorted(self.skipped_reasons)},
            "skipped_examples": list(self.skipped_examples),
            "languages": {
                lang: self.languages[lang].finalize(language=lang) for lang in sorted(self.languages)
            },
            "pooled": self.pooled.finalize(),
        }


def analyze_pool(path: str | Path, label: str | None = None) -> PoolAnalysis:
    """Analyze one JSONL pool manifest. Missing/unreadable file raises OSError;
    bad rows are skipped with reasons and never abort the pool."""
    pool_path = Path(path)
    analysis = PoolAnalysis(pool=label if label is not None else str(path))
    with pool_path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                analysis.blank_lines += 1
                continue
            analysis.rows_total += 1
            try:
                row = json.loads(line)
            except ValueError:
                analysis._skip(line_no, "invalid_json")
                continue
            if not isinstance(row, dict):
                analysis._skip(line_no, "row_not_object")
                continue
            if "ipa" not in row:
                analysis._skip(line_no, "missing_ipa")
                continue
            ipa = row["ipa"]
            if not isinstance(ipa, str):
                analysis._skip(line_no, "ipa_not_string")
                continue
            if not ipa.strip():
                analysis._skip(line_no, "empty_ipa")
                continue
            language = row.get("language")
            if not isinstance(language, str) or not language.strip():
                analysis._skip(line_no, "missing_language")
                continue
            language = language.strip()
            try:
                parts = [
                    decompose_segment(tok.text)
                    for tok in v2.segment_utterance(ipa, SEGMENTER_CONFIG)
                ]
            except Exception:
                analysis._skip(line_no, "segmentation_failed")
                continue
            if not any(p.base_key is not None or p.unknown for p in parts):
                analysis._skip(line_no, "no_phonetic_segments")
                continue
            analysis.rows_used += 1
            duration = _valid_duration(row)
            duration_invalid = "duration" in row and duration is None
            speaker = _speaker_value(row)
            for accumulator in (analysis.languages.setdefault(language, CoverageAccumulator()), analysis.pooled):
                accumulator.add_row(
                    parts, speaker=speaker, duration=duration, duration_invalid=duration_invalid
                )
    return analysis


def summarize_pools(paths: Iterable[str | Path]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "segmenter": SEGMENTER_CONFIG.to_json(),
        "pools": [analyze_pool(p).summary() for p in paths],
    }


def _coverage_sets(accumulator: CoverageAccumulator) -> tuple[set[str], set[tuple[str, str]], set[tuple[str, str]]]:
    return (
        set(accumulator.base_segment_counts),
        set(accumulator.combo_counts),
        set(accumulator.character_hosts),
    )


def greedy_marginal_gain(
    base_path: str | Path, candidate_paths: Iterable[str | Path]
) -> dict[str, Any]:
    """Greedily order candidate pools by marginal coverage over the base pool.

    Each round scores every remaining candidate against the cumulative sets
    (base pool plus already selected candidates), picks the best by
    (new bases, new name-level combos, new character-level hosts), ties
    broken by pool label then input order, and records the full gain table.
    All candidates are ranked, including zero-gain ones at the end.
    """
    base = analyze_pool(base_path)
    candidates = [analyze_pool(p) for p in candidate_paths]
    current_bases, current_combos, current_char_hosts = _coverage_sets(base.pooled)
    candidate_sets = [_coverage_sets(c.pooled) for c in candidates]

    remaining = list(range(len(candidates)))
    rounds: list[dict[str, Any]] = []
    selected_order: list[str] = []
    while remaining:
        evaluated: list[dict[str, Any]] = []
        for index in remaining:
            bases, combos, char_hosts = candidate_sets[index]
            new_bases = sorted(bases - current_bases)
            new_combos = sorted(combos - current_combos)
            new_char_hosts = sorted(char_hosts - current_char_hosts)
            evaluated.append(
                {
                    "index": index,
                    "pool": candidates[index].pool,
                    "new_bases": new_bases,
                    "new_combos": new_combos,
                    "new_char_hosts": new_char_hosts,
                }
            )
        evaluated.sort(
            key=lambda e: (
                -len(e["new_bases"]),
                -len(e["new_combos"]),
                -len(e["new_char_hosts"]),
                e["pool"],
                e["index"],
            )
        )
        winner = evaluated[0]
        w_bases, w_combos, w_char_hosts = candidate_sets[winner["index"]]
        current_bases |= w_bases
        current_combos |= w_combos
        current_char_hosts |= w_char_hosts
        gain_table = [
            {
                "pool": e["pool"],
                "pool_index": e["index"],
                "rank": rank,
                "selected": e is winner,
                "new_base_segments": len(e["new_bases"]),
                "new_base_modifier_combos": len(e["new_combos"]),
                "new_modifier_character_hosts": len(e["new_char_hosts"]),
            }
            for rank, e in enumerate(evaluated, 1)
        ]
        rounds.append(
            {
                "round": len(rounds) + 1,
                "selected": winner["pool"],
                "selected_pool_index": winner["index"],
                "gain": {
                    "new_base_segments": len(winner["new_bases"]),
                    "new_base_modifier_combos": len(winner["new_combos"]),
                    "new_modifier_character_hosts": len(winner["new_char_hosts"]),
                },
                "new_base_segments": winner["new_bases"],
                "new_base_modifier_combos": [[b, m] for b, m in winner["new_combos"]],
                "new_modifier_character_hosts": [[c, h] for c, h in winner["new_char_hosts"]],
                "cumulative": {
                    "base_segments": len(current_bases),
                    "base_modifier_combos": len(current_combos),
                    "modifier_character_hosts": len(current_char_hosts),
                },
                "gain_table": gain_table,
            }
        )
        selected_order.append(winner["pool"])
        remaining.remove(winner["index"])

    base_bases, base_combos, base_char_hosts = _coverage_sets(base.pooled)
    return {
        "schema": SCHEMA,
        "mode": "greedy",
        "segmenter": SEGMENTER_CONFIG.to_json(),
        "base": {
            "pool": base.pool,
            "rows_used": base.rows_used,
            "rows_skipped": base.rows_skipped,
            "base_segment_count": len(base_bases),
            "base_modifier_combo_count": len(base_combos),
            "modifier_character_host_count": len(base_char_hosts),
            "modifier_count": len(base.pooled.modifier_hosts),
        },
        "rounds": rounds,
        "selected_order": selected_order,
        "final_cumulative": {
            "base_segments": len(current_bases),
            "base_modifier_combos": len(current_combos),
            "modifier_character_hosts": len(current_char_hosts),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pools", nargs="*", type=Path, help="pool manifest(s) to summarize")
    parser.add_argument("--base", type=Path, help="already-selected base pool (greedy mode)")
    parser.add_argument(
        "--candidates", nargs="+", type=Path, help="candidate pools to rank greedily"
    )
    args = parser.parse_args(argv)
    if (args.base is None) != (args.candidates is None):
        parser.error("--base and --candidates must be given together")
    if args.base is not None and args.pools:
        parser.error("positional pools cannot be combined with --base/--candidates")
    if args.base is None and not args.pools:
        parser.error("give at least one pool, or --base with --candidates")
    try:
        if args.base is not None:
            result = greedy_marginal_gain(args.base, args.candidates)
        else:
            result = summarize_pools(args.pools)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

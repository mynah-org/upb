#!/usr/bin/env python3
"""Per-checkpoint capability atlas: symbolic coverage, exposure, acquisition and twin false alarm, kept apart.

Pure-Python CPU tool (stdlib only; no torch, no worker/network access). It
joins, per (checkpoint, segment, modifier, host, language, context), four
evidence layers that must never be conflated, and grades every row
fail-closed:

(a) symbolic coverage -- segments/hosts/combos PRESENT in donor+parent
    pools, from a ``phonetic_coverage.py`` output JSON (``--coverage``)
    and/or a ``dataset_profile.py`` card JSON (``--profile``), joined by
    segment/host/modifier names;
(b) effective exposure -- expected/realised counts from ``--exposure``
    (segment -> count, with a mandatory ``kind`` of ``expected``,
    ``realised`` or ``unknown``; optionally scoped entries). Expected
    exposure is NEVER relabelled realised;
(c) acquisition -- per-cell target recall with a Wilson 95% CI from
    ``target_hit / target_scored``;
(d) twin false alarm -- ``twin_marked / twin_scored`` with a Wilson 95% CI.

Problem
-------
Coverage, exposure and demonstrated competence are different claims:
a segment can be annotated in a pool yet receive ~zero exposure, be
exposed yet not be acquired, or be marked on its twin as often as on
itself. A single table that keeps the four layers in separate columns,
with an evidence grade per row, makes those conflations impossible to
read silently. This tool only joins and grades measurements that
already exist; it trains nothing and measures no audio.

Algorithm / formulas
--------------------
* Wilson score interval (95%, z = 1.959963984540054) for a binomial
  share p = hit/n::

      denom  = 1 + z^2/n
      centre = (p + z^2/(2n)) / denom
      half   = z * sqrt(p(1-p)/n + z^2/(4n^2)) / denom
      CI     = [max(0, centre-half), min(1, centre+half)]

  n = 0 gives a null recall and a null interval, never 0.

  SPEAKER/UTTERANCE CLUSTERING (honesty limit): Wilson intervals assume
  iid tokens. Tokens from one speaker (or one utterance) are clustered,
  so the CIs above UNDERSTATE uncertainty whenever a cell's tokens come
  from few speakers/utterances -- the true interval is wider, by an
  amount this aggregated table cannot compute. A cluster bootstrap over
  speakers is future work and requires token-level rows; it is NOT
  fabricated here. ``--min-speakers`` (default 0 = ungated) is the coarse
  guard available at this aggregation level: a cell whose provided
  ``n_speakers`` is below the floor (or missing while a floor is set)
  is sample-inconclusive even at full token coverage.

  Manski missing-sample bounds (always reported beside observed rates
  when read counts exist): unscored tokens could all be hits or all be
  misses, so with hit H scored of S, read R::

      lower = H / R
      upper = (H + (R - S)) / R

  ``target_recall_bounds`` = [lower, upper] from target counts and
  ``twin_fa_bounds`` analogously from twin counts; null when the read
  count (or hit/scored) is absent. Coverage < 1 leaves this worst-case
  swing wide even when the observed rate looks precise; read the
  bounds, not only the Wilson CI on the scored subset.
* Evidence grade (fail-closed; thresholds are CLI parameters, echoed in
  the summary, never hardwired secrets):

  - ``MEASURED``: a cell is present, ``calibrated`` is exactly ``True``,
    ``target_scored >= --coverage-min-count`` and
    ``twin_scored >= --coverage-min-count``, and -- when
    ``--coverage-min-fraction > 0`` -- ``target_read``/``twin_read`` are
    present and both scored fractions reach the fraction floor
    (mirroring ``experiments/nc1/verdicts.py:twin_gates``, where a
    missing read count is inconclusive, not a pass). Defaults:
    fraction 0.9 (the ``coverage_min`` value in the verdicts plan
    example), count 20 (``identity_calib.MIN_PER_HALF``). Optional
    gates, both default-off: ``--min-speakers > 0`` additionally
    requires a provided ``n_speakers >=`` floor, and
    ``--twin-preserved-min F`` requires ``twin_preserved_hit/twin_read
    >= F`` (mirroring verdicts ``twin_preserved_min``; missing inputs
    while a gate is set are unverifiable, hence inconclusive).
  - ``UNSUPPORTED_INSTRUMENT``: the cell sets ``calibrated`` explicitly
    ``False`` -- the instrument failed its own calibration/control, so
    no sample reading from it counts, however many tokens were scored.
    This takes precedence over sample grades (other failed conditions
    are still listed in ``grade_reasons``). Distinct from:
  - ``INCONCLUSIVE_SAMPLE``: a cell is present, the instrument is not
    refuted, but any MEASURED condition fails or is unverifiable
    (counts, fractions, speaker floor, twin-preserved floor, or
    ``calibrated`` absent -- absent keeps the pre-existing semantics:
    sample-inconclusive, never MEASURED, never UNSUPPORTED);
    ``grade_reasons`` lists every failed condition by code.
  - ``NO_EVIDENCE``: the segment is in the coverage and/or exposure
    universe for that checkpoint but no cell exists. Recall/false
    alarm are null -- never 0, never imputed from coverage.

  Setting ``--coverage-min-fraction 0`` disables the fraction floor
  (the count floor still applies); the chosen values are recorded in
  ``--summary`` so a row's grade is always reproducible. Atlas
  ``MEASURED`` is an EVIDENCE grade (enough calibrated measurement to
  read the cell); capability verdicts (acquired/retained/absent,
  twin ceilings) remain ``verdicts.py`` / ``retention_curves.py``
  territory and are not issued here.
* Symbolic coverage join: from each pooled/language summary of the
  coverage/profile JSONs (``segment_inventory``/``segment_counts``,
  ``base_segments``/``base_segment_counts``,
  ``base_modifier_combos``/``base_modifier_combo_counts``,
  ``modifier_hosts``) build pooled and per-language indexes, then for
  each row report booleans (or null when the needed input/field is
  absent): ``segment_present`` (segment in inventory or bases),
  ``base_present`` (host, else segment, in bases), ``host_present``
  (host in bases, as a combo base, or in some modifier's hosts),
  ``modifier_present``, ``combo_present`` ((host-or-segment,
  modifier) in combos), plus ``*_present_in_language`` variants when
  per-language coverage exists. No phonetic parsing is done here:
  joins are by the recorded names only.
* Exposure join: entries are matched to a row on segment plus any
  scoped fields (checkpoint/language/host/modifier) present in the
  entry; the most specific match wins (explicit ``--exposure`` beats
  profile-derived expected exposure). ``exposure_present`` is null
  only when no exposure join was supplied at all; with a join it is
  True/False. ``exposure_languages``/``exposure_hosts``/
  ``exposure_checkpoints`` are the sorted distinct scoped values for
  that segment (null when the join is segment-only -- the scope is
  then unknown, which downstream tools must treat as undecidable).

I/O schemas
-----------
``--cells FILE`` (primary, generic): JSON (a list, ``{"cells": [...]}``,
a single cell object) or JSONL (one cell object per non-blank line).
Required fields per cell::

    checkpoint (str), segment (str), language (str),
    target_scored (int>=0), target_hit (int>=0, <= target_scored),
    twin_scored (int>=0), twin_marked (int>=0, <= twin_scored)

Optional: ``host``, ``modifier``, ``context`` (alias ``context_class``),
``trait``, ``kind``/``direction`` (free string preserved as
``cell_kind``; ``backward``/``retention`` mark retention-side cells),
``calibrated`` (bool; aliases ``calibration_validated``,
``is_calibrated``), ``target_read``, ``twin_read`` (ints
>= scored), ``twin_preserved_hit`` (int <= ``twin_read`` when both
present; row field ``twin_preserved`` = hit/read, null when either is
absent), ``n_speakers``/``n_utterances`` (optional non-negative ints,
passed through to rows, null when absent), and the pass-through
strings ``prompt_speaker_kind``, ``donor_speaker_kind``,
``donor_language`` (consumed by transfer_matrix's transfer axis).
Aliases accepted for counts: ``n_target_scored``,
``n_target_hit``, ``n_twin_scored``, ``n_twin_marked``,
``marked_and_identity`` -> ``target_hit`` (joint count, recorded as
``target_hit_definition="marked_and_identity_joint"``) and
``judged_positive`` -> ``target_hit`` (identity-rule count, recorded
as such). A marking-only count (``marked``) is NOT accepted as
``target_hit``: marking without identity is not acquisition.
Conflicting aliases, missing/non-integer/negative counts, hit >
scored, scored > read, or a duplicate
(checkpoint, segment, language, host, modifier, context) key abort
the whole run (exit 2, nothing written): a silently skipped cell
could only fabricate a NO_EVIDENCE row elsewhere.

Adapters (auto-detected, lossy by construction, generic stays primary):

* identity_calib apply output (``upb-identity-apply/1``, see
  ``experiments/r9/next/identity_calib.py:apply``):
  ``systems[S][seg].judged_positive`` -> ``target_hit``,
  ``.read`` -> ``target_scored``, ``.tokens`` -> ``target_read``,
  system name -> ``checkpoint``, segment key -> ``segment``;
  ``calibrated`` = (``calibration_status == "validated"``).
  LOSSY: the apply output carries no twin counts and no
  language/host/context, so ``twin_*``/``language`` are null and such
  rows can never be MEASURED. ``probe_scored``/``probe_marked``/
  ``marked_and_judged_positive`` are preserved under
  ``adapter_extra`` and never substituted for the twin.
* joint-table output (``systems[arm][contrast]`` counts as consumed by
  ``experiments/nc1/verdicts.py:counts``): arm -> ``checkpoint``,
  first ``|``-part of contrast -> ``segment``, whole contrast ->
  ``trait``, ``marked_and_identity`` -> ``target_hit`` (absent ->
  null hit, INCONCLUSIVE_SAMPLE; ``marked`` alone is never used),
  ``target_scored``/``twin_scored``/``twin_marked``/
  ``target_read``/``twin_read`` direct. LOSSY: no language, and
  calibration is unknown unless the row carries it.

``--coverage FILE`` (repeatable): ``phonetic_coverage.py`` output
(``{"pools": [{"pooled": {...}, "languages": {lang: {...}}}]}`` or one
pool summary). ``--profile FILE`` (repeatable):
``dataset_profile.py`` card (``{"phonetic_inventory": {"pooled": ...,
"languages": ...}, "exposure": {...}}``). A profile with
``exposure.status == "computed"`` also contributes EXPECTED exposure
(kind ``expected``, from its ``exposure.segments`` block; its
``base_segments`` block is not merged into the segment join).

``--exposure FILE``: JSON with a mandatory top-level ``kind``
(``expected|realised|unknown``; ``realized`` accepted as an alias and
normalised). Forms: ``{"kind": K, "counts": {segment: count}}``;
flat ``{"kind": K, segment: count, ...}``; per-segment objects
``{"kind": K, "counts": {segment: {"count": c, "kind": K2}}}``; or
scoped ``{"kind": K, "entries": [{"segment": s, "count": c,
"checkpoint"?: ..., "language"?: ..., "host"?: ..., "modifier"?: ...}]}``.
Counts are finite numbers >= 0. A missing/invalid kind, or a
``realised`` claim on a block labelled EXPECTED (dataset_profile
exposure-block form), is refused (exit 2). The kind is echoed
verbatim per row; expected is never upgraded to realised.

``--checkpoint LABEL`` (repeatable): restricts cells to these
checkpoints and defines the checkpoint universe for NO_EVIDENCE rows
(union with cell checkpoints and scoped-exposure checkpoints).

Output: JSONL atlas rows (stdout, or ``--out FILE``), one object per
row (schema ``upb-capability-atlas-row/1``) with flat fields
``checkpoint, segment, language, host, modifier, context, trait,
cell_kind, calibrated, target_scored, target_hit, twin_scored,
twin_marked, target_read, twin_read, target_recall,
target_recall_ci95, target_recall_bounds, twin_false_alarm,
twin_false_alarm_ci95, twin_fa_bounds, twin_preserved,
n_speakers, n_utterances, prompt_speaker_kind, donor_speaker_kind,
donor_language,
exposure_count, exposure_kind, exposure_present, exposure_scope,
exposure_languages, exposure_hosts, exposure_checkpoints,
evidence_grade, grade_reasons, target_hit_definition, source_kind``,
nested ``symbolic_coverage`` and ``exposure`` blocks, and
``adapter_extra`` when an adapter produced the row. Rows are sorted
by (checkpoint, segment, language, host, modifier, context, trait)
with nulls first; JSON keys sorted; output byte-identical on rerun.
``--summary FILE`` writes per-checkpoint grade counts, thresholds and
source list (schema ``upb-capability-atlas-summary/1``). NO_EVIDENCE
rows are generated at segment level (host/modifier/context null) for
each universe (segment, language) -- pooled coverage/exposure gives
language null, per-language coverage gives that language -- with no
matching cell for the checkpoint.

Interpretation limits / confounders
-----------------------------------
* Presence in coverage is symbolic/annotated presence in a pool
  manifest, not exposure and not competence (the dataset_profile
  four-layer distinction). A MEASURED row says the probe measured
  this checkpoint on this cell; it asserts nothing about other
  hosts/languages/contexts.
* ``target_hit`` semantics depend on ``target_hit_definition``:
  a joint (marked AND identity) count and an identity-rule
  ``judged_positive`` count are different measurements and must not
  be pooled as if identical.
* Expected exposure assumes uniform sampling proportional to counts
  (see dataset_profile.EXPECTED_EXPOSURE_CAVEAT); realised exposure
  depends on the actual sampler, caching, cropping and replay
  mixing. This tool records the kind it was given; it cannot verify it.
* Grades are only as good as the cell's own coverage: MEASURED here
  means the scored-count/fraction floors and the calibrated flag
  passed -- it carries no recall threshold and no twin ceiling (those
  verdict rules live in ``verdicts.py``). High recall with a high
  twin false alarm is still MEASURED here and must be read with its
  ``twin_false_alarm`` beside it. ``UNSUPPORTED_INSTRUMENT`` means
  the cell's own ``calibrated: false`` refutes its instrument; its
  numbers (including Manski bounds) are arithmetic on unusable input
  and support no conclusion.
* Wilson CIs assume iid tokens and understate uncertainty under
  speaker/utterance clustering (see Algorithm); ``n_speakers`` is
  pass-through metadata -- without token-level rows no cluster-robust
  interval is computed here.
* Manski bounds are worst-case over unscored reads only; they do not
  cover recogniser error, alignment loss upstream of ``read``, or
  clustering. A narrow Manski interval at low coverage is impossible
  by construction -- that is the point of reporting it beside the rate.
* NO_EVIDENCE is absence of a measurement for this atlas build, not
  evidence of absence of the capability.

CLI:
  ``capability_atlas.py --cells CELLS.jsonl [--checkpoint L ...]
  [--coverage COV.json] [--profile CARD.json] [--exposure EXP.json]
  [--coverage-min-fraction 0.9] [--coverage-min-count 20]
  [--min-speakers 0] [--twin-preserved-min F]
  [--out ATLAS.jsonl] [--summary SUMMARY.json]``
Exit codes: 0 = atlas written; 2 = usage/input error (nothing written).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA_ROW = "upb-capability-atlas-row/1"
SCHEMA_SUMMARY = "upb-capability-atlas-summary/1"
Z95 = 1.959963984540054
DEFAULT_COVERAGE_MIN_FRACTION = 0.9
DEFAULT_COVERAGE_MIN_COUNT = 20
EXPOSURE_KINDS = ("expected", "realised", "unknown")
_KIND_ALIASES = {"expected": "expected", "realised": "realised",
                 "realized": "realised", "unknown": "unknown"}


def _round6(value: float) -> float:
    out = round(float(value), 6)
    return 0.0 if out == 0 else out


# --------------------------------------------------------------------- Wilson

def wilson_interval(hit: int, n: int) -> tuple[float | None, float | None]:
    """Wilson 95% CI for hit/n as (lo, hi); (None, None) when n == 0."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("wilson_interval: n must be a non-negative int")
    if isinstance(hit, bool) or not isinstance(hit, int) or hit < 0 or hit > n:
        raise ValueError("wilson_interval: hit must be an int with 0 <= hit <= n")
    if n == 0:
        return (None, None)
    p = hit / n
    z2 = Z95 * Z95
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = Z95 * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return (_round6(max(0.0, centre - half)), _round6(min(1.0, centre + half)))


def _share(hit: int | None, n: int | None) -> float | None:
    if hit is None or not n:
        return None
    return _round6(hit / n)


def manski_bounds(hit: int | None, scored: int | None, read: int | None) -> list[float] | None:
    """Worst-case [hit/read, (hit + (read-scored))/read]; None without reads."""
    if hit is None or scored is None or read is None or read == 0:
        return None
    if not (0 <= hit <= scored <= read):
        raise ValueError("manski_bounds: require 0 <= hit <= scored <= read")
    return [_round6(hit / read), _round6((hit + (read - scored)) / read)]


# --------------------------------------------------------------------- validation helpers

def validate_thresholds(coverage_min_fraction: Any, coverage_min_count: Any) -> tuple[float, int]:
    if (isinstance(coverage_min_fraction, bool)
            or not isinstance(coverage_min_fraction, (int, float))
            or not math.isfinite(float(coverage_min_fraction))
            or not (0.0 <= float(coverage_min_fraction) <= 1.0)):
        raise ValueError("coverage_min_fraction must be a finite number in [0, 1]")
    if (isinstance(coverage_min_count, bool) or not isinstance(coverage_min_count, int)
            or coverage_min_count < 1):
        raise ValueError("coverage_min_count must be an int >= 1")
    return float(coverage_min_fraction), int(coverage_min_count)


def validate_optional_gates(min_speakers: Any, twin_preserved_min: Any) -> tuple[int, float | None]:
    if (isinstance(min_speakers, bool) or not isinstance(min_speakers, int)
            or min_speakers < 0):
        raise ValueError("min_speakers must be an int >= 0 (0 = ungated)")
    if twin_preserved_min is not None:
        if (isinstance(twin_preserved_min, bool)
                or not isinstance(twin_preserved_min, (int, float))
                or not math.isfinite(float(twin_preserved_min))
                or not (0.0 <= float(twin_preserved_min) <= 1.0)):
            raise ValueError("twin_preserved_min must be a finite number in [0, 1] or None")
        twin_preserved_min = float(twin_preserved_min)
    return int(min_speakers), twin_preserved_min


def _ctx(where: str, field: str) -> str:
    return f"{where}: field {field!r}"


def _as_count(value: Any, field: str, where: str, *, required: bool) -> int | None:
    if value is None:
        if required:
            raise ValueError(f"{_ctx(where, field)} is missing or null (required count)")
        return None
    if isinstance(value, bool):
        raise ValueError(f"{_ctx(where, field)} must be an integer count, got boolean")
    if isinstance(value, int):
        out = value
    elif isinstance(value, float) and math.isfinite(value) and value == int(value):
        out = int(value)
    else:
        raise ValueError(f"{_ctx(where, field)} must be an integer count, got {value!r}")
    if out < 0:
        raise ValueError(f"{_ctx(where, field)} must be >= 0, got {out}")
    return out


def _as_opt_str(value: Any, field: str, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{_ctx(where, field)} must be a string or null, got {value!r}")
    value = value.strip()
    return value or None


def _as_req_str(value: Any, field: str, where: str) -> str:
    out = _as_opt_str(value, field, where)
    if out is None:
        raise ValueError(f"{_ctx(where, field)} is missing or empty (required)")
    return out


def _pick(raw: dict[str, Any], names: tuple[str, ...], where: str) -> tuple[Any, str | None]:
    """First present alias; conflicting duplicate aliases are an error."""
    found: list[tuple[str, Any]] = [(n, raw[n]) for n in names if n in raw and raw[n] is not None]
    if not found:
        return None, None
    first_name, first_val = found[0]
    for name, val in found[1:]:
        if val != first_val:
            raise ValueError(
                f"{where}: conflicting aliases {first_name!r}={first_val!r} and {name!r}={val!r}")
    return first_val, first_name


def _as_calibrated(raw: dict[str, Any], where: str) -> bool | None:
    value, _name = _pick(raw, ("calibrated", "calibration_validated",
                               "is_calibrated", "calibrated_flag"), where)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{_ctx(where, 'calibrated')} must be a boolean, got {value!r}")
    return value


# --------------------------------------------------------------------- cell normalisation

_HIT_DEFINITIONS = frozenset({
    "marked_and_identity_joint", "generic_schema_joint",
    "judged_positive_identity_rule", "target_hit_as_supplied"})


def normalize_cell(raw: Any, where: str, *, source_kind: str = "generic",
                   adapter: bool = False) -> dict[str, Any]:
    """Validate one generic/adapter cell into a canonical internal dict."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: cell is not a JSON object")
    checkpoint = _as_req_str(raw.get("checkpoint"), "checkpoint", where)
    segment_raw, _ = _pick(raw, ("segment", "segment_key"), where)
    segment = _as_req_str(segment_raw, "segment", where)
    language_raw, _ = _pick(raw, ("language", "lang"), where)
    language = (_as_opt_str(language_raw, "language", where) if adapter
                else _as_req_str(language_raw, "language", where))

    hit_raw, hit_name = _pick(
        raw, ("target_hit", "n_target_hit", "marked_and_identity", "judged_positive"), where)
    explicit_def = raw.get("target_hit_definition")
    if explicit_def is not None:
        if explicit_def not in _HIT_DEFINITIONS:
            raise ValueError(f"{_ctx(where, 'target_hit_definition')}: unknown "
                             f"definition {explicit_def!r}; known: {sorted(_HIT_DEFINITIONS)}")
        if hit_name == "judged_positive" and explicit_def != "judged_positive_identity_rule":
            raise ValueError(f"{_ctx(where, 'target_hit_definition')}: contradicts "
                             "the judged_positive hit field")
        hit_definition = explicit_def
    elif hit_name == "marked_and_identity":
        hit_definition = "marked_and_identity_joint"
    elif hit_name == "judged_positive":
        hit_definition = "judged_positive_identity_rule"
    else:
        # Generic schema contract: target_hit IS the joint count. An explicit
        # target_hit_definition="target_hit_as_supplied" declares an opaque
        # definition instead and cannot reach MEASURED (grade_cell).
        hit_definition = "generic_schema_joint"
    target_scored_raw, _ = _pick(raw, ("target_scored", "n_target_scored"), where)
    twin_scored_raw, _ = _pick(raw, ("twin_scored", "n_twin_scored"), where)
    twin_marked_raw, _ = _pick(raw, ("twin_marked", "n_twin_marked"), where)

    if adapter:
        target_hit = _as_count(hit_raw, "target_hit", where, required=False)
        target_scored = _as_count(target_scored_raw, "target_scored", where, required=False)
        twin_scored = _as_count(twin_scored_raw, "twin_scored", where, required=False)
        twin_marked = _as_count(twin_marked_raw, "twin_marked", where, required=False)
    else:
        target_hit = _as_count(hit_raw, "target_hit", where, required=True)
        target_scored = _as_count(target_scored_raw, "target_scored", where, required=True)
        twin_scored = _as_count(twin_scored_raw, "twin_scored", where, required=True)
        twin_marked = _as_count(twin_marked_raw, "twin_marked", where, required=True)

    target_read_raw, _ = _pick(raw, ("target_read",), where)
    twin_read_raw, _ = _pick(raw, ("twin_read",), where)
    target_read = _as_count(target_read_raw, "target_read", where, required=False)
    twin_read = _as_count(twin_read_raw, "twin_read", where, required=False)
    twin_preserved_hit = _as_count(raw.get("twin_preserved_hit"), "twin_preserved_hit",
                                   where, required=False)
    n_speakers = _as_count(raw.get("n_speakers"), "n_speakers", where, required=False)
    n_utterances = _as_count(raw.get("n_utterances"), "n_utterances", where, required=False)

    for hit, scored, read, label in (
            (target_hit, target_scored, target_read, "target"),
            (twin_marked, twin_scored, twin_read, "twin")):
        if hit is not None and scored is not None and hit > scored:
            raise ValueError(f"{where}: {label}_hit {hit} exceeds {label}_scored {scored}")
        if scored is not None and read is not None and scored > read:
            raise ValueError(f"{where}: {label}_scored {scored} exceeds {label}_read {read}")
    if (twin_preserved_hit is not None and twin_read is not None
            and twin_preserved_hit > twin_read):
        raise ValueError(f"{where}: twin_preserved_hit {twin_preserved_hit} "
                         f"exceeds twin_read {twin_read}")

    context_raw, _ = _pick(raw, ("context", "context_class"), where)
    kind_raw, _ = _pick(raw, ("kind", "direction", "cell_kind"), where)
    calibrated = _as_calibrated(raw, where)
    if adapter and "calibrated" in raw and isinstance(raw["calibrated"], bool):
        calibrated = raw["calibrated"]
    extra = raw.get("adapter_extra") if isinstance(raw.get("adapter_extra"), dict) else {}
    return {
        "checkpoint": checkpoint,
        "segment": segment,
        "language": language,
        "host": _as_opt_str(raw.get("host"), "host", where),
        "modifier": _as_opt_str(raw.get("modifier"), "modifier", where),
        "context": _as_opt_str(context_raw, "context", where),
        "trait": _as_opt_str(raw.get("trait"), "trait", where),
        "cell_kind": _as_opt_str(kind_raw, "kind", where),
        "calibrated": calibrated,
        "target_scored": target_scored,
        "target_hit": target_hit,
        "twin_scored": twin_scored,
        "twin_marked": twin_marked,
        "target_read": target_read,
        "twin_read": twin_read,
        "twin_preserved_hit": twin_preserved_hit,
        "n_speakers": n_speakers,
        "n_utterances": n_utterances,
        "prompt_speaker_kind": _as_opt_str(raw.get("prompt_speaker_kind"),
                                           "prompt_speaker_kind", where),
        "donor_speaker_kind": _as_opt_str(raw.get("donor_speaker_kind"),
                                          "donor_speaker_kind", where),
        "donor_language": _as_opt_str(raw.get("donor_language"), "donor_language", where),
        "hit_definition": hit_definition,
        "source_kind": source_kind,
        "adapter_extra": dict(extra),
    }


def _identity_adapter_cells(data: dict[str, Any], where: str) -> list[dict[str, Any]]:
    cal_status = data.get("calibration_status")
    systems = data.get("systems")
    if not isinstance(systems, dict):
        raise ValueError(f"{where}: identity-apply JSON has no 'systems' object")
    cells = []
    for system in sorted(systems, key=str):
        per_seg = systems[system]
        if not isinstance(per_seg, dict):
            raise ValueError(f"{where}: systems[{system!r}] is not an object")
        for seg in sorted(per_seg, key=str):
            row = per_seg[seg]
            if not isinstance(row, dict):
                raise ValueError(f"{where}: systems[{system!r}][{seg!r}] is not an object")
            extra = {k: row.get(k) for k in
                     ("probe_scored", "probe_marked", "marked_and_judged_positive", "share")
                     if row.get(k) is not None}
            cells.append(normalize_cell({
                "checkpoint": str(system), "segment": str(seg), "language": None,
                "target_scored": row.get("read"), "target_hit": row.get("judged_positive"),
                "target_read": row.get("tokens"), "twin_scored": None, "twin_marked": None,
                "calibrated": True if cal_status == "validated" else False,
                "adapter_extra": extra,
            }, f"{where}: systems[{system!r}][{seg!r}]",
                source_kind="identity_calib_apply", adapter=True))
    return cells


def _joint_adapter_cells(data: dict[str, Any], where: str) -> list[dict[str, Any]]:
    systems = data.get("systems")
    if not isinstance(systems, dict):
        raise ValueError(f"{where}: joint-table JSON has no 'systems' object")
    cells = []
    for arm in sorted(systems, key=str):
        per_contrast = systems[arm]
        if not isinstance(per_contrast, dict):
            raise ValueError(f"{where}: systems[{arm!r}] is not an object")
        for contrast in sorted(per_contrast, key=str):
            row = per_contrast[contrast]
            if not isinstance(row, dict):
                raise ValueError(f"{where}: systems[{arm!r}][{contrast!r}] is not an object")
            segment = str(contrast).split("|")[0].strip()
            if not segment:
                raise ValueError(f"{where}: contrast {contrast!r} has no segment part")
            raw: dict[str, Any] = {
                "checkpoint": str(arm), "segment": segment, "language": None,
                "target_scored": row.get("target_scored"),
                "marked_and_identity": row.get("marked_and_identity"),
                "twin_scored": row.get("twin_scored"), "twin_marked": row.get("twin_marked"),
                "target_read": row.get("target_read"), "twin_read": row.get("twin_read"),
                "twin_preserved_hit": row.get("twin_decoded_twin"),
                "trait": str(contrast),
                "adapter_extra": {k: row.get(k) for k in ("marked", "decoded_identity")
                                  if row.get(k) is not None},
            }
            if "calibrated" in row:
                raw["calibrated"] = row.get("calibrated")
            cells.append(normalize_cell(
                raw, f"{where}: systems[{arm!r}][{contrast!r}]",
                source_kind="joint_table", adapter=True))
    return cells


def load_cells(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load --cells (JSON or JSONL, generic or adapter). Raises ValueError/OSError."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    stripped = text.strip()
    info: dict[str, Any] = {"path": str(p), "rows_seen": 0, "source_kind": "generic"}
    if not stripped:
        return [], info
    data: Any = None
    whole_ok = False
    if stripped[0] in "[{":
        try:
            data = json.loads(stripped)
            whole_ok = True
        except ValueError:
            whole_ok = False  # multi-line JSONL: fall through to the line parser
    if whole_ok:
        if isinstance(data, list):
            cells = [normalize_cell(r, f"{p}: cell {i}") for i, r in enumerate(data)]
            info["rows_seen"] = len(data)
            return cells, info
        if isinstance(data, dict):
            if data.get("schema") == "upb-identity-apply/1" or (
                    isinstance(data.get("systems"), dict) and data.get("systems")
                    and isinstance(next(iter(data["systems"].values()), None), dict)
                    and any(isinstance(v, dict) and any("judged_positive" in r or "read" in r
                                                        for r in v.values() if isinstance(r, dict))
                            for v in data["systems"].values())):
                cells = _identity_adapter_cells(data, str(p))
                info.update({"rows_seen": len(cells), "source_kind": "identity_calib_apply"})
                return cells, info
            if isinstance(data.get("systems"), dict):
                cells = _joint_adapter_cells(data, str(p))
                info.update({"rows_seen": len(cells), "source_kind": "joint_table"})
                return cells, info
            if isinstance(data.get("cells"), list):
                cells = [normalize_cell(r, f"{p}: cells[{i}]")
                         for i, r in enumerate(data["cells"])]
                info["rows_seen"] = len(data["cells"])
                return cells, info
            if "cells" in data:
                raise ValueError(f"{p}: 'cells' must be a list (JSONL or list form is primary)")
            if "checkpoint" in data or "segment" in data:
                cells = [normalize_cell(data, f"{p}: cell")]
                info["rows_seen"] = 1
                return cells, info
            raise ValueError(f"{p}: unrecognised JSON schema for --cells "
                             "(expected a cell list, {'cells': [...]}, an "
                             "identity-apply object, or a joint-table object)")
        raise ValueError(f"{p}: --cells JSON must be a list or an object")
    cells = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        info["rows_seen"] += 1
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{p}:{line_no}: invalid JSON: {exc}") from exc
        cells.append(normalize_cell(row, f"{p}:{line_no}"))
    return cells, info


# --------------------------------------------------------------------- coverage/profile index

def _str_set(value: Any, field: str, where: str) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, dict):
        return {str(k) for k in value}
    if isinstance(value, list):
        out = set()
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f"{where}: {field} entries must be strings, got {item!r}")
            out.add(item)
        return out
    raise ValueError(f"{where}: {field} must be a list or object, got {type(value).__name__}")


def _pooled_index(pooled: Any, where: str) -> dict[str, Any]:
    if not isinstance(pooled, dict):
        raise ValueError(f"{where}: pooled summary is not an object")
    segments = _str_set(pooled.get("segment_inventory"), "segment_inventory", where)
    segments |= _str_set(pooled.get("segment_counts"), "segment_counts", where)
    bases = _str_set(pooled.get("base_segments"), "base_segments", where)
    bases |= _str_set(pooled.get("base_segment_counts"), "base_segment_counts", where)
    combos: set[tuple[str, str]] = set()
    raw_combos = pooled.get("base_modifier_combos")
    if raw_combos is not None:
        if not isinstance(raw_combos, list):
            raise ValueError(f"{where}: base_modifier_combos must be a list of [base, modifier] pairs")
        for pair in raw_combos:
            if not (isinstance(pair, list) and len(pair) == 2
                    and all(isinstance(x, str) for x in pair)):
                raise ValueError(f"{where}: base_modifier_combos entry {pair!r} is not a [base, modifier] pair")
            combos.add((pair[0], pair[1]))
    combo_counts = pooled.get("base_modifier_combo_counts")
    if combo_counts is not None:
        if not isinstance(combo_counts, dict):
            raise ValueError(f"{where}: base_modifier_combo_counts must be an object")
        for key in combo_counts:
            base, sep, modifier = str(key).partition("|")
            if not sep or not base or not modifier:
                raise ValueError(f"{where}: combo count key {key!r} is not 'base|modifier'")
            combos.add((base, modifier))
    modifier_hosts: dict[str, set[str]] = {}
    raw_hosts = pooled.get("modifier_hosts")
    if raw_hosts is not None:
        if not isinstance(raw_hosts, dict):
            raise ValueError(f"{where}: modifier_hosts must be an object")
        for modifier, info in raw_hosts.items():
            hosts: set[str] = set()
            if isinstance(info, dict):
                hosts = _str_set(info.get("hosts"), "modifier_hosts.hosts", where)
            elif isinstance(info, list):
                hosts = _str_set(info, "modifier_hosts", where)
            else:
                raise ValueError(f"{where}: modifier_hosts[{modifier!r}] is unrecognised")
            modifier_hosts[str(modifier)] = hosts
    pair_counts = pooled.get("modifier_host_pair_counts")
    if isinstance(pair_counts, dict):
        for key in pair_counts:
            modifier, sep, host = str(key).partition("|")
            if sep and modifier and host:
                modifier_hosts.setdefault(modifier, set()).add(host)
                combos.add((host, modifier))
    return {"segments": segments, "bases": bases, "combos": combos,
            "modifier_hosts": modifier_hosts}


def _merge_index(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["segments"] |= src["segments"]
    dst["bases"] |= src["bases"]
    dst["combos"] |= src["combos"]
    for modifier, hosts in src["modifier_hosts"].items():
        dst["modifier_hosts"].setdefault(modifier, set()).update(hosts)


def _empty_index() -> dict[str, Any]:
    return {"segments": set(), "bases": set(), "combos": set(), "modifier_hosts": {},
            "by_language": {}, "sources": set()}


def parse_coverage_data(data: Any, source: str, where: str) -> dict[str, Any]:
    """Index a phonetic_coverage output or a dataset_profile card."""
    index = _empty_index()
    index["sources"].add(source)
    if not isinstance(data, dict):
        raise ValueError(f"{where}: coverage/profile JSON is not an object")

    def absorb(pooled_map: Any, languages_map: Any) -> None:
        _merge_index(index, _pooled_index(pooled_map, where))
        if languages_map is not None:
            if not isinstance(languages_map, dict):
                raise ValueError(f"{where}: 'languages' must be an object")
            for lang in sorted(languages_map, key=str):
                lang_index = index["by_language"].setdefault(str(lang), _pooled_index({}, where))
                _merge_index(lang_index, _pooled_index(languages_map[lang], f"{where}: language {lang}"))

    inv = data.get("phonetic_inventory")
    if isinstance(inv, dict) and "pooled" in inv:
        absorb(inv.get("pooled"), inv.get("languages"))
        return index
    pools = data.get("pools")
    if isinstance(pools, list):
        for i, pool in enumerate(pools):
            if not isinstance(pool, dict) or "pooled" not in pool:
                raise ValueError(f"{where}: pools[{i}] has no 'pooled' summary")
            absorb(pool.get("pooled"), pool.get("languages"))
        return index
    if "pooled" in data:
        absorb(data.get("pooled"), data.get("languages"))
        return index
    raise ValueError(f"{where}: unrecognised coverage/profile schema "
                     "(expected phonetic_coverage 'pools' or dataset_profile "
                     "'phonetic_inventory.pooled')")


def load_coverage_index(paths: Any, source: str) -> tuple[dict[str, Any], list[str]]:
    merged = _empty_index()
    files: list[str] = []
    for path in paths or []:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        _merge_index(merged, parse_coverage_data(data, source, str(path)))
        # parse_coverage_data already merged per-language into its own index;
        # re-absorb by re-parsing deterministically (files are small joins).
        idx = parse_coverage_data(data, source, str(path))
        for lang, lang_idx in idx["by_language"].items():
            _merge_index(merged["by_language"].setdefault(lang, _pooled_index({}, str(path))), lang_idx)
        merged["sources"].update(idx["sources"])
        files.append(str(path))
    return merged, files


def symbolic_coverage(index: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    if not index["sources"]:
        return {"source": None, "segment_present": None, "base_present": None,
                "host_present": None, "modifier_present": None, "combo_present": None,
                "segment_present_in_language": None, "base_present_in_language": None,
                "host_present_in_language": None, "modifier_present_in_language": None,
                "combo_present_in_language": None}
    segment, host, modifier, language = cell["segment"], cell["host"], cell["modifier"], cell["language"]

    def flags(idx: dict[str, Any]) -> dict[str, Any]:
        host_bases = set().union(*idx["modifier_hosts"].values()) if idx["modifier_hosts"] else set()
        combo_bases = {b for b, _m in idx["combos"]}
        return {
            "segment_present": segment in idx["segments"] or segment in idx["bases"],
            "base_present": (host in idx["bases"]) if host is not None else (segment in idx["bases"]),
            "host_present": None if host is None else (
                host in idx["bases"] or host in host_bases or host in combo_bases),
            "modifier_present": None if modifier is None else modifier in idx["modifier_hosts"],
            "combo_present": None if modifier is None else (
                ((host or segment), modifier) in idx["combos"]),
        }

    pooled = flags(index)
    lang_flags: dict[str, Any] = {
        "segment_present_in_language": None, "base_present_in_language": None,
        "host_present_in_language": None, "modifier_present_in_language": None,
        "combo_present_in_language": None}
    if language is not None and index["by_language"]:
        if language in index["by_language"]:
            lf = flags(index["by_language"][language])
            lang_flags = {f"{k}_in_language": v for k, v in lf.items()}
        else:
            lang_flags = {f"{k}_in_language": (None if v is None else False)
                          for k, v in pooled.items()}
    return {"source": "+".join(sorted(index["sources"])), **pooled, **lang_flags}


# --------------------------------------------------------------------- exposure

def _normalise_exposure_kind(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where}: exposure kind must be a string, got {value!r}")
    kind = _KIND_ALIASES.get(value.strip().lower())
    if kind is None:
        raise ValueError(f"{where}: exposure kind {value!r} is not one of "
                         f"{list(EXPOSURE_KINDS)} (mandatory 'kind' field)")
    return kind


def _exposure_count(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{where}: exposure count must be a finite number, got {value!r}")
    if float(value) < 0:
        raise ValueError(f"{where}: exposure count must be >= 0, got {value!r}")
    return float(value)


def _scoped_entry(segment: Any, count: Any, kind: str, source: dict[str, Any],
                  where: str, priority: int) -> dict[str, Any]:
    seg = _as_req_str(segment, "segment", where)
    return {
        "segment": seg,
        "checkpoint": _as_opt_str(source.get("checkpoint"), "checkpoint", where),
        "language": _as_opt_str(source.get("language"), "language", where),
        "host": _as_opt_str(source.get("host"), "host", where),
        "modifier": _as_opt_str(source.get("modifier"), "modifier", where),
        "count": _round6(_exposure_count(count, where)),
        "kind": kind, "priority": priority,
    }


def _entries_from_items(items: Any, top_kind: str | None, where: str,
                          priority: int) -> list[dict[str, Any]]:
    if not isinstance(items, dict):
        raise ValueError(f"{where}: exposure counts must be an object keyed by segment")
    out = []
    for segment in sorted(items, key=str):
        value = items[segment]
        if isinstance(value, dict):
            kind_raw = value.get("kind", top_kind)
            if kind_raw is None:
                raise ValueError(f"{where}: exposure entry {segment!r} has no kind "
                                 "(mandatory 'kind' field: expected|realised|unknown)")
            kind = _normalise_exposure_kind(kind_raw, where)
            if top_kind is not None and _normalise_exposure_kind(top_kind, where) != kind:
                raise ValueError(f"{where}: exposure entry {segment!r} kind {kind!r} "
                                 f"conflicts with top-level kind {top_kind!r} (refusing to relabel)")
            count = value.get("count", value.get("value"))
            out.append(_scoped_entry(segment, count, kind, value,
                                     f"{where}: entry {segment!r}", priority))
        else:
            if top_kind is None:
                raise ValueError(f"{where}: exposure entry {segment!r} has no kind "
                                 "(mandatory 'kind' field: expected|realised|unknown)")
            out.append(_scoped_entry(segment, value,
                                     _normalise_exposure_kind(top_kind, where), {},
                                     f"{where}: entry {segment!r}", priority))
    return out


def load_exposure_file(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    where = str(p)
    info: dict[str, Any] = {"path": str(p), "entries": 0, "kind": None, "has_join": True}
    if isinstance(data, list):
        entries = []
        for i, item in enumerate(data):
            if not isinstance(item, dict) or "kind" not in item:
                raise ValueError(f"{where}[{i}]: scoped exposure entry has no kind "
                                 "(mandatory 'kind' field: expected|realised|unknown)")
            entries.append(_scoped_entry(item.get("segment"), item.get("count"),
                                         _normalise_exposure_kind(item.get("kind"), where),
                                         item, f"{where}[{i}]", 1))
        info["entries"] = len(entries)
        kinds = {e["kind"] for e in entries}
        info["kind"] = kinds.pop() if len(kinds) == 1 else "unknown"
        return entries, info
    if not isinstance(data, dict):
        raise ValueError(f"{where}: exposure JSON must be an object or a list of entries")
    top_kind_raw = data.get("kind", data.get("exposure_kind"))
    label = data.get("label")
    if isinstance(label, str) and "EXPECTED" in label.upper() and top_kind_raw is not None:
        if _normalise_exposure_kind(top_kind_raw, where) == "realised":
            raise ValueError(f"{where}: block is labelled {label!r} (EXPECTED exposure) "
                             "but claims kind 'realised'; refusing to label expected "
                             "exposure as realised")
    if isinstance(data.get("entries"), list):
        entries = []
        for i, item in enumerate(data["entries"]):
            if not isinstance(item, dict):
                raise ValueError(f"{where}: entries[{i}] is not an object")
            kind_raw = item.get("kind", top_kind_raw)
            if kind_raw is None:
                raise ValueError(f"{where}: entries[{i}] has no kind "
                                 "(mandatory 'kind' field: expected|realised|unknown)")
            kind = _normalise_exposure_kind(kind_raw, where)
            if top_kind_raw is not None and _normalise_exposure_kind(top_kind_raw, where) != kind:
                raise ValueError(f"{where}: entries[{i}] kind {kind!r} conflicts with "
                                 f"top-level kind {top_kind_raw!r} (refusing to relabel)")
            entries.append(_scoped_entry(item.get("segment"), item.get("count"), kind,
                                         item, f"{where}: entries[{i}]", 1))
    elif isinstance(data.get("counts"), dict):
        if top_kind_raw is None and not any(isinstance(v, dict) and "kind" in v
                                            for v in data["counts"].values()):
            raise ValueError(f"{where}: exposure has no 'kind' field "
                             "(mandatory: expected|realised|unknown)")
        entries = _entries_from_items(data["counts"], top_kind_raw, where, 1)
    elif isinstance(data.get("segments"), dict):
        # dataset_profile exposure-block form: EXPECTED by construction.
        if isinstance(label, str) and "EXPECTED" in label.upper() and top_kind_raw is not None \
                and _normalise_exposure_kind(top_kind_raw, where) == "realised":
            raise ValueError(f"{where}: refusing to label EXPECTED exposure as realised")
        kind = (_normalise_exposure_kind(top_kind_raw, where) if top_kind_raw is not None
                else ("expected" if data.get("status") == "computed" else "unknown"))
        if data.get("status") == "computed" and kind == "realised":
            raise ValueError(f"{where}: a computed dataset_profile exposure block is "
                             "EXPECTED exposure; refusing to label it realised")
        entries = _entries_from_items(data["segments"], kind, where, 1) \
            if data.get("status") == "computed" or top_kind_raw is not None else []
        if top_kind_raw is None and data.get("status") != "computed":
            entries = []
    else:
        reserved = {"kind", "exposure_kind", "status", "label", "parameters",
                    "denominators", "missing_parameters", "caveat", "counts",
                    "segments", "entries", "combos", "base_segments"}
        flat = {k: v for k, v in data.items() if k not in reserved}
        if top_kind_raw is None and not any(isinstance(v, dict) and "kind" in v
                                            for v in flat.values()):
            raise ValueError(f"{where}: exposure has no 'kind' field "
                             "(mandatory: expected|realised|unknown)")
        entries = _entries_from_items(flat, top_kind_raw, where, 1)
    info["entries"] = len(entries)
    kinds = {e["kind"] for e in entries}
    if top_kind_raw is not None:
        info["kind"] = _normalise_exposure_kind(top_kind_raw, where)
    elif len(kinds) == 1:
        info["kind"] = kinds.pop()
    elif kinds:
        info["kind"] = "unknown"
    else:
        info["kind"] = "unknown"
    return entries, info


def profile_exposure_entries(data: Any, where: str) -> tuple[list[dict[str, Any]], bool]:
    """EXPECTED entries from a dataset_profile card, or ([], has_unknown_join)."""
    if not isinstance(data, dict):
        return [], False
    block = data.get("exposure")
    if not isinstance(block, dict):
        return [], False
    if block.get("status") != "computed":
        return [], True
    segments = block.get("segments")
    if not isinstance(segments, dict):
        raise ValueError(f"{where}: profile exposure.status is 'computed' but "
                         "'segments' is not an object")
    entries = []
    for segment in sorted(segments, key=str):
        entries.append(_scoped_entry(segment, segments[segment], "expected", {},
                                     f"{where}: profile exposure {segment!r}", 2))
    return entries, True


def exposure_lookup(entries: list[dict[str, Any]], has_join: bool,
                    joint_kind: str | None, segment: str,
                    checkpoint: str | None, language: str | None,
                    host: str | None, modifier: str | None) -> dict[str, Any]:
    matches = []
    seg_entries = []
    for e in entries:
        if e["segment"] != segment:
            continue
        seg_entries.append(e)
        if e["checkpoint"] is not None and e["checkpoint"] != checkpoint:
            continue
        if e["language"] is not None and e["language"] != language:
            continue
        if e["host"] is not None and e["host"] != host:
            continue
        if e["modifier"] is not None and e["modifier"] != modifier:
            continue
        specificity = sum(e[f] is not None for f in ("checkpoint", "language", "host", "modifier"))
        matches.append((specificity, -e["priority"], e))
    lang_candidates = [e for e in seg_entries
                       if e["checkpoint"] is None or e["checkpoint"] == checkpoint]
    languages = sorted({e["language"] for e in lang_candidates if e["language"] is not None}) \
        if any(e["language"] is not None for e in lang_candidates) else None
    hosts = sorted({e["host"] for e in lang_candidates if e["host"] is not None}) \
        if any(e["host"] is not None for e in lang_candidates) else None
    checkpoints = sorted({e["checkpoint"] for e in seg_entries if e["checkpoint"] is not None}) \
        if any(e["checkpoint"] is not None for e in seg_entries) else None
    if matches:
        # Most specific first; on a tie the lower priority number (explicit
        # --exposure, priority 1) beats profile-derived expected (priority 2).
        matches.sort(key=lambda t: (-t[0], -t[1]))
        best = matches[0][2]
        scoped = [f for f in ("checkpoint", "language", "host", "modifier")
                  if best[f] is not None]
        scope = "+".join([*scoped, "segment"]) if scoped else "segment_only"
        if scope == "segment_only":
            # An unscoped (segment-only) count -- e.g. a dataset_profile
            # exposure block -- proves the segment exists in SOME pool; it
            # must not masquerade as this checkpoint/language/host exposure.
            # present/count stay false/null for scoped readers; the pool
            # presence is recorded separately as segment_in_pool.
            return {"count": None, "kind": best["kind"], "present": False,
                    "segment_in_pool": True,
                    "scope": scope, "languages": languages, "hosts": hosts,
                    "checkpoints": checkpoints}
        return {"count": best["count"], "kind": best["kind"], "present": True,
                "segment_in_pool": True,
                "scope": scope, "languages": languages, "hosts": hosts,
                "checkpoints": checkpoints}
    return {"count": None,
            "kind": (joint_kind if has_join else None),
            "present": False if has_join else None,
            "segment_in_pool": False,
            "scope": None, "languages": languages, "hosts": hosts,
            "checkpoints": checkpoints}


# --------------------------------------------------------------------- grading

def grade_cell(cell: dict[str, Any], coverage_min_fraction: float,
               coverage_min_count: int, *, min_speakers: int = 0,
               twin_preserved_min: float | None = None) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if cell.get("hit_definition") not in ("marked_and_identity_joint", "generic_schema_joint"):
        reasons.append("hit_definition_not_joint")
    if cell["calibrated"] is False:
        reasons.append("calibrated_explicitly_false")
    elif cell["calibrated"] is not True:
        reasons.append("calibrated_missing_or_not_true")
    if cell["target_hit"] is None:
        reasons.append("target_hit_missing")
    if cell["target_scored"] is None:
        reasons.append("target_scored_missing")
    elif cell["target_scored"] < coverage_min_count:
        reasons.append("target_scored_below_min_count")
    if cell["twin_scored"] is None:
        reasons.append("twin_scored_missing")
    elif cell["twin_scored"] < coverage_min_count:
        reasons.append("twin_scored_below_min_count")
    if cell["twin_marked"] is None:
        reasons.append("twin_marked_missing")
    if coverage_min_fraction > 0:
        for scored, read, label in (
                (cell["target_scored"], cell["target_read"], "target"),
                (cell["twin_scored"], cell["twin_read"], "twin")):
            if read is None:
                reasons.append(f"{label}_read_missing_fraction_unverifiable")
            elif read == 0 or scored is None or (scored / read) < coverage_min_fraction:
                reasons.append(f"{label}_coverage_fraction_below_min")
    if min_speakers > 0:
        if cell.get("n_speakers") is None:
            reasons.append("n_speakers_missing_min_unverifiable")
        elif cell["n_speakers"] < min_speakers:
            reasons.append("n_speakers_below_min")
    if twin_preserved_min is not None:
        preserved_hit, preserved_read = cell.get("twin_preserved_hit"), cell.get("twin_read")
        if preserved_hit is None or preserved_read is None:
            reasons.append("twin_preserved_missing_min_unverifiable")
        elif preserved_read == 0 or (preserved_hit / preserved_read) < twin_preserved_min:
            reasons.append("twin_preserved_below_min")
    if cell["calibrated"] is False:
        grade = "UNSUPPORTED_INSTRUMENT"
    elif reasons:
        grade = "INCONCLUSIVE_SAMPLE"
    else:
        grade = "MEASURED"
    return grade, sorted(set(reasons))


# --------------------------------------------------------------------- atlas build

def _row_sort_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple("" if row.get(f) is None else str(row.get(f)) for f in
                 ("checkpoint", "segment", "language", "host", "modifier", "context", "trait"))


def build_atlas(cells: list[dict[str, Any]], *, coverage_index: dict[str, Any] | None = None,
                exposure_entries: list[dict[str, Any]] | None = None,
                exposure_has_join: bool = False, exposure_joint_kind: str | None = None,
                checkpoints: list[str] | None = None,
                coverage_min_fraction: float = DEFAULT_COVERAGE_MIN_FRACTION,
                coverage_min_count: int = DEFAULT_COVERAGE_MIN_COUNT,
                min_speakers: int = 0, twin_preserved_min: float | None = None,
                sources: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fraction, min_count = validate_thresholds(coverage_min_fraction, coverage_min_count)
    min_speakers, twin_preserved_min = validate_optional_gates(min_speakers, twin_preserved_min)
    seen: dict[tuple[Any, ...], str] = {}
    for cell in cells:
        key = (cell["checkpoint"], cell["segment"], cell["language"],
               cell["host"], cell["modifier"], cell["context"])
        if key in seen:
            raise ValueError(f"duplicate cell for checkpoint={key[0]!r} segment={key[1]!r} "
                             f"language={key[2]!r} host={key[3]!r} modifier={key[4]!r} "
                             f"context={key[5]!r} ({seen[key]}): refusing to aggregate silently")
        seen[key] = cell["source_kind"]
    index = coverage_index or _empty_index()
    entries = exposure_entries or []
    rows: list[dict[str, Any]] = []

    def make_row(cell: dict[str, Any], grade: str, reasons: list[str]) -> dict[str, Any]:
        exposure = exposure_lookup(entries, exposure_has_join, exposure_joint_kind,
                                   cell["segment"], cell["checkpoint"], cell["language"],
                                   cell["host"], cell["modifier"])
        t_lo, t_hi = (wilson_interval(cell["target_hit"], cell["target_scored"])
                      if cell["target_hit"] is not None and cell["target_scored"] is not None
                      else (None, None))
        w_lo, w_hi = (wilson_interval(cell["twin_marked"], cell["twin_scored"])
                      if cell["twin_marked"] is not None and cell["twin_scored"] is not None
                      else (None, None))
        row = {
            "schema": SCHEMA_ROW,
            "checkpoint": cell["checkpoint"], "segment": cell["segment"],
            "language": cell["language"], "host": cell["host"],
            "modifier": cell["modifier"], "context": cell["context"],
            "trait": cell["trait"], "cell_kind": cell["cell_kind"],
            "calibrated": cell["calibrated"],
            "target_scored": cell["target_scored"], "target_hit": cell["target_hit"],
            "twin_scored": cell["twin_scored"], "twin_marked": cell["twin_marked"],
            "target_read": cell["target_read"], "twin_read": cell["twin_read"],
            "target_recall": _share(cell["target_hit"], cell["target_scored"]),
            "target_recall_ci95": [t_lo, t_hi] if t_lo is not None else None,
            "target_recall_bounds": manski_bounds(cell["target_hit"], cell["target_scored"],
                                                  cell["target_read"]),
            "twin_false_alarm": _share(cell["twin_marked"], cell["twin_scored"]),
            "twin_false_alarm_ci95": [w_lo, w_hi] if w_lo is not None else None,
            "twin_fa_bounds": manski_bounds(cell["twin_marked"], cell["twin_scored"],
                                            cell["twin_read"]),
            "twin_preserved": _share(cell.get("twin_preserved_hit"), cell["twin_read"]),
            "n_speakers": cell.get("n_speakers"), "n_utterances": cell.get("n_utterances"),
            "prompt_speaker_kind": cell.get("prompt_speaker_kind"),
            "donor_speaker_kind": cell.get("donor_speaker_kind"),
            "donor_language": cell.get("donor_language"),
            "symbolic_coverage": symbolic_coverage(index, cell),
            "exposure": {"count": exposure["count"], "kind": exposure["kind"],
                         "present": exposure["present"], "scope": exposure["scope"],
                         "segment_in_pool": exposure.get("segment_in_pool", False)},
            "exposure_count": exposure["count"], "exposure_kind": exposure["kind"],
            "exposure_present": exposure["present"], "exposure_scope": exposure["scope"],
            "exposure_segment_in_pool": exposure.get("segment_in_pool", False),
            "exposure_languages": exposure["languages"],
            "exposure_hosts": exposure["hosts"],
            "exposure_checkpoints": exposure["checkpoints"],
            "evidence_grade": grade, "grade_reasons": reasons,
            "target_hit_definition": cell["hit_definition"],
            "source_kind": cell["source_kind"],
        }
        if cell["adapter_extra"]:
            row["adapter_extra"] = dict(cell["adapter_extra"])
        return row

    for cell in cells:
        grade, reasons = grade_cell(cell, fraction, min_count, min_speakers=min_speakers,
                                    twin_preserved_min=twin_preserved_min)
        rows.append(make_row(cell, grade, reasons))

    # NO_EVIDENCE universe: (segment, language-or-None) from coverage / exposure.
    universe: set[tuple[str, str | None]] = set()
    if index["sources"]:
        if index["by_language"]:
            for lang in sorted(index["by_language"]):
                li = index["by_language"][lang]
                for seg in li["segments"] | li["bases"]:
                    universe.add((seg, lang))
        else:
            for seg in index["segments"] | index["bases"]:
                universe.add((seg, None))
    for e in entries:
        universe.add((e["segment"], e["language"]))
    checkpoint_universe = sorted(
        set(checkpoints or [])
        | {c["checkpoint"] for c in cells}
        | {e["checkpoint"] for e in entries if e["checkpoint"] is not None})
    if universe and checkpoint_universe:
        for ckpt in checkpoint_universe:
            for segment, language in sorted(universe, key=lambda t: (t[0], t[1] or "")):
                def matches(c: dict[str, Any]) -> bool:
                    return (c["checkpoint"] == ckpt and c["segment"] == segment
                            and (language is None or c["language"] == language))
                if any(matches(c) for c in cells):
                    continue
                pseudo = {"checkpoint": ckpt, "segment": segment, "language": language,
                          "host": None, "modifier": None, "context": None, "trait": None,
                          "cell_kind": None, "calibrated": None,
                          "target_scored": None, "target_hit": None,
                          "twin_scored": None, "twin_marked": None,
                          "target_read": None, "twin_read": None,
                          "twin_preserved_hit": None, "n_speakers": None,
                          "n_utterances": None, "prompt_speaker_kind": None,
                          "donor_speaker_kind": None, "donor_language": None,
                          "hit_definition": "target_hit_as_supplied",
                          "source_kind": "coverage_or_exposure_universe",
                          "adapter_extra": {}}
                rows.append(make_row(pseudo, "NO_EVIDENCE",
                                     ["no_cell_for_segment_in_coverage_or_exposure"]))

    rows.sort(key=_row_sort_key)
    grade_keys = ("MEASURED", "INCONCLUSIVE_SAMPLE", "UNSUPPORTED_INSTRUMENT", "NO_EVIDENCE")
    counts = {k: 0 for k in grade_keys}
    per_checkpoint: dict[str, dict[str, int]] = {}
    for row in rows:
        counts[row["evidence_grade"]] = counts.get(row["evidence_grade"], 0) + 1
        bucket = per_checkpoint.setdefault(
            row["checkpoint"], {**{k: 0 for k in grade_keys}, "total": 0})
        bucket[row["evidence_grade"]] += 1
        bucket["total"] += 1
    summary = {
        "schema": SCHEMA_SUMMARY,
        "thresholds": {"coverage_min_fraction": fraction,
                       "coverage_min_count": min_count,
                       "min_speakers": min_speakers,
                       "twin_preserved_min": twin_preserved_min},
        "checkpoints": sorted(per_checkpoint),
        "counts_by_grade": counts,
        "per_checkpoint": {k: per_checkpoint[k] for k in sorted(per_checkpoint)},
        "total_rows": len(rows),
        "sources": sources or {},
        "coverage_sources": sorted(index["sources"]),
        "exposure_has_join": bool(exposure_has_join),
        "exposure_joint_kind": exposure_joint_kind,
    }
    return rows, summary


# --------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", default=None,
                        help="generic cells JSON/JSONL, identity-apply JSON, or joint-table JSON")
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="checkpoint label (repeatable); filters cells and defines the "
                             "NO_EVIDENCE checkpoint universe")
    parser.add_argument("--coverage", action="append", default=[],
                        help="phonetic_coverage output JSON (repeatable)")
    parser.add_argument("--profile", action="append", default=[],
                        help="dataset_profile card JSON (repeatable)")
    parser.add_argument("--exposure", default=None,
                        help="exposure JSON with mandatory kind expected|realised|unknown")
    parser.add_argument("--coverage-min-fraction", type=float,
                        default=DEFAULT_COVERAGE_MIN_FRACTION,
                        help="min scored/read fraction for MEASURED (default 0.9; 0 disables)")
    parser.add_argument("--coverage-min-count", type=int,
                        default=DEFAULT_COVERAGE_MIN_COUNT,
                        help="min target_scored and twin_scored for MEASURED (default 20)")
    parser.add_argument("--min-speakers", type=int, default=0,
                        help="min n_speakers for MEASURED (default 0 = ungated); "
                             "Wilson CIs still assume iid tokens (see docstring)")
    parser.add_argument("--twin-preserved-min", type=float, default=None,
                        help="min twin_preserved_hit/twin_read for MEASURED "
                             "(default None = ungated)")
    parser.add_argument("--out", default=None, help="atlas JSONL output (default stdout)")
    parser.add_argument("--summary", default=None, help="summary JSON output (optional)")
    args = parser.parse_args(argv)

    try:
        fraction, min_count = validate_thresholds(args.coverage_min_fraction,
                                                  args.coverage_min_count)
        min_speakers, twin_preserved_min = validate_optional_gates(
            args.min_speakers, args.twin_preserved_min)
        cells, cells_info = ([], {"path": None, "rows_seen": 0, "source_kind": "none"}) \
            if args.cells is None else load_cells(args.cells)
        wanted = [c.strip() for c in args.checkpoint if c and c.strip()]
        if wanted:
            keep = set(wanted)
            cells = [c for c in cells if c["checkpoint"] in keep]

        coverage_index, coverage_files = load_coverage_index(args.coverage, "coverage")
        profile_index, profile_files = load_coverage_index(args.profile, "profile")
        _merge_index(coverage_index, profile_index)
        for lang, lang_idx in profile_index["by_language"].items():
            _merge_index(coverage_index["by_language"].setdefault(
                lang, _pooled_index({}, lang)), lang_idx)
        coverage_index["sources"].update(profile_index["sources"])

        exposure_entries: list[dict[str, Any]] = []
        exposure_info: dict[str, Any] = {"path": None, "entries": 0, "kind": None}
        profile_unknown_join = False
        if args.exposure is not None:
            exposure_entries, exposure_info = load_exposure_file(args.exposure)
        for path in args.profile:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            derived, unknown_join = profile_exposure_entries(data, str(path))
            exposure_entries.extend(derived)
            profile_unknown_join = profile_unknown_join or unknown_join
        has_join = args.exposure is not None or profile_unknown_join or bool(exposure_entries)
        kinds = {e["kind"] for e in exposure_entries}
        if kinds == {"expected"}:
            joint_kind = "expected"
        elif kinds == {"realised"}:
            joint_kind = "realised"
        elif args.exposure is not None and exposure_info.get("kind") in EXPOSURE_KINDS:
            joint_kind = exposure_info["kind"]
        elif kinds:
            joint_kind = "unknown"
        elif has_join:
            joint_kind = "unknown"
        else:
            joint_kind = None

        sources = {
            "cells": cells_info,
            "coverage_files": coverage_files,
            "profile_files": profile_files,
            "exposure": exposure_info,
            "checkpoint_filter": sorted(set(wanted)),
        }
        rows, summary = build_atlas(
            cells, coverage_index=coverage_index, exposure_entries=exposure_entries,
            exposure_has_join=has_join, exposure_joint_kind=joint_kind,
            checkpoints=wanted or None, coverage_min_fraction=fraction,
            coverage_min_count=min_count, min_speakers=min_speakers,
            twin_preserved_min=twin_preserved_min, sources=sources)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.summary:
        Path(args.summary).write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8")
    print(f"wrote {len(rows)} atlas rows "
          f"(MEASURED={summary['counts_by_grade']['MEASURED']} "
          f"INCONCLUSIVE_SAMPLE={summary['counts_by_grade']['INCONCLUSIVE_SAMPLE']} "
          f"UNSUPPORTED_INSTRUMENT={summary['counts_by_grade']['UNSUPPORTED_INSTRUMENT']} "
          f"NO_EVIDENCE={summary['counts_by_grade']['NO_EVIDENCE']})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

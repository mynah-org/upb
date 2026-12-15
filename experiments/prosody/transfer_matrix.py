#!/usr/bin/env python3
"""Transfer matrix from a capability atlas: forward vs backward rows, donor gaps and anchor scores.

Pure-Python CPU tool (stdlib only; no torch, no worker/network access).
It consumes the JSONL atlas written by ``capability_atlas.py`` (plus,
optionally, a ``retention_curves.py`` report JSON whose per-language
paired deltas pivot into backward rows) and emits transfer-matrix rows
that keep the direction of transfer explicit:

* ``forward`` -- a capability measured on a recipient language/host
  that is NOT in the exposure join for that checkpoint;
* ``backward`` -- retention-side rows: atlas cells flagged
  ``cell_kind`` backward/retention, and per-language paired deltas
  pivoted from a retention_curves report.

ABUSE WARNING (binding reading rule): a smaller donor-host gap caused
by WORSE donor performance is not independence -- neither voice
independence nor host/language independence. A gap can shrink because
the recipient improved or because the donor deteriorated; only the
donor recall reported beside every gap distinguishes the two. Never
read ``gap`` alone, and never read a small gap as transfer success
when ``donor_host_recall`` is itself low. This warning is also carried
verbatim in the ``--summary`` output (``abuse_warning``).

Problem
-------
An atlas row says a checkpoint recalls a trait on some language/host.
It does not by itself say whether that row is transfer (the trait was
never exposed on that language/host for this checkpoint), retention
(the trait was exposed earlier and is being re-measured), or an
in-exposure reference measurement. Conflating the three inflates
transfer claims. This tool makes the direction decidable from the
atlas exposure columns, grades undecidable rows
``INCONCLUSIVE_FORWARD`` instead of guessing, and summarises forward
transfer as a matched-trait Pareto table (never a scalar score) over
rows that are MEASURED and decidably forward.

Algorithm
---------
Per atlas row (NO_EVIDENCE rows -- no measurement -- are omitted and
counted in the summary; they are never emitted as zero-recall rows):

1. Trait: ``trait`` = the row's ``trait`` field if present, else its
   ``modifier`` if present, else its ``segment``. ``trait_kind`` is
   ``modifier`` when a modifier is present, else ``segment``.
   Recall/false alarm are read from ``target_recall`` /
   ``twin_false_alarm`` (aliases ``recall`` / ``false_alarm``
   accepted for hand-written atlases).
2. Donor reference: ``donor_host_recall`` for (checkpoint, trait) is
   the arithmetic mean of ``target_recall`` over MEASURED atlas rows
   for the same checkpoint+trait whose exposure join says the trait
   WAS exposed for that checkpoint (``exposure_present`` true) and
   whose cell is not backward-flagged. ``donor_n`` counts those rows.
   No such row -> donor recall and gap are null (never fabricated,
   never borrowed from an INCONCLUSIVE or other-checkpoint row).
   ``gap = donor_host_recall - recall`` (positive = recipient below
   donor), reported only beside the donor value (see warning above).
   A mean over several donor hosts hides host-to-host variance; the
   contributing recalls are listed in ``donor_host_recalls``.
   Donor floor (``--donor-floor F``, default None): ``donor_status``
   is ``donor_floor_not_set`` when no floor is given; with a floor it
   is ``DONOR_NOT_ACQUIRED`` when donor recall is below F (or no donor
   row exists, reported ``donor_missing``), else
   ``DONOR_MEETS_FLOOR``. A ``DONOR_NOT_ACQUIRED`` row's gap is NOT
   interpretable as a transfer gap -- the donor side never acquired
   the trait, so donor-minus-recipient measures two failures, not
   transfer -- and the row carries reason
   ``gap_not_interpretable_donor_not_acquired``. The arithmetic gap
   value is retained for audit beside the tag.
   Transfer axis (``transfer_axis``, primary key on every row):
   ``cross_speaker`` when the cell's ``prompt_speaker_kind`` is
   present and differs from the donor speaker kind (the row's
   ``donor_speaker_kind``, else the prompt kinds of the donor
   reference rows for this checkpoint+trait); else
   ``cross_language`` when the recipient language is known and absent
   from the donor/exposure languages (``exposure_languages``, else
   ``donor_language``, else donor-reference languages); else
   ``host_composition``. Axes are never pooled in summaries.
3. Direction:
   - Backward-flagged cells (``cell_kind``/``kind``/``direction`` in
     {backward, retention, retain, retained}) -> ``kind=backward``.
   - Otherwise the row is a forward candidate, decidable only from
     the atlas exposure columns:
     * ``exposure_kind`` missing or ``unknown`` ->
       ``grade=INCONCLUSIVE_FORWARD`` (forward status undecidable);
     * ``exposure_present`` false (kind expected/realised) ->
       decidably forward;
     * ``exposure_present`` true with scoped columns: recipient
       language not in ``exposure_languages`` (non-empty list), or
       recipient host not in ``exposure_hosts`` -> decidably forward;
       recipient inside the exposed set -> in-exposure reference row,
       omitted from the matrix (counted as ``omitted_in_exposure``;
       it may still serve as a donor reference above);
     * ``exposure_present`` true with segment-only scope
       (languages/hosts null) -> ``INCONCLUSIVE_FORWARD``: a
       segment-level join cannot decide language/host novelty.
   Grade of a decidable forward row: ``MEASURED`` iff the atlas row's
   ``evidence_grade`` is MEASURED, else ``INCONCLUSIVE``.
   ``INCONCLUSIVE_FORWARD`` takes precedence over the atlas grade.
   Output rows split the two notions: ``evidence_grade`` is the atlas
   grade, ``transfer_grade`` is this tool's grade, and ``grade`` is an
   alias of ``transfer_grade``. Parent baseline
   (``--parent-checkpoint LABEL``; unset = no parent designated and
   ``delta_vs_parent`` null everywhere): without a designated parent a
   decidable forward row is ``DESCRIPTIVE_NO_PARENT``, never MEASURED --
   a single-checkpoint level may be pre-existing parent skill. When a label
   is given, a forward row's ``delta_vs_parent = recall - parent
   recall`` is computed from the parent checkpoint's atlas row for
   the same trait + recipient language + recipient host (a
   MEASURED parent row is preferred when several match; the row
   itself never counts as its own parent), and forward MEASURED
   additionally REQUIRES such a parent row with a recall -- otherwise
   the row is ``INCONCLUSIVE_FORWARD`` with reason ``parent_missing``.
   Backward rows are unchanged by the parent option (their
   ``delta_vs_parent`` stays null).
4. Retention pivot (``--retention FILE``, a retention_curves report,
   schema ``upb-retention-curves/1`` as built by
   ``retention_curves.build_report``): for each arm (sorted) with
   ``status == "OK"``, for each language (sorted) in ``languages``,
   emit one backward row carrying ``paired_delta_per`` =
   ``languages[lang].paired.mean_change`` (arm - parent PER,
   positive = worse), ``interval95``, ``items_paired``,
   ``corpus_per`` and ``parent_corpus_per``. Recall/false alarm/donor
   are null for these rows: a PER delta is not a segment recall and
   must not be read as one. Grade is ``MEASURED`` when a paired entry
   with a numeric mean_change and ``items_paired > 0`` exists, else
   ``INCONCLUSIVE``. An arm whose status is not OK emits one visible
   ``INCONCLUSIVE`` backward row (language null) instead of vanishing.
   A retention file without an ``arms`` object is refused (exit 2).
5. Anchor scores (``--anchor-scores FILE``) -- matched-trait Pareto
   summary, NO scalar combined score anywhere (the previous per-trait
   scalar mean is removed). Candidate checkpoints are all checkpoints
   in the atlas except a designated ``--parent-checkpoint`` baseline
   (the parent is the reference, not a transfer candidate; direct
   ``anchor_scores()`` calls without an atlas checkpoint list use the
   checkpoints present among forward rows, minus the parent).
   Matched traits = the intersection, over ALL candidate checkpoints,
   of trait sets with at least one MEASURED forward row. For every
   (candidate checkpoint, transfer axis) pair the Pareto entry
   reports: ``matched_n`` (forward MEASURED rows for matched traits
   in the cell), ``matched_traits``, ``min_delta_vs_parent`` and
   ``median_delta_vs_parent`` (over ``delta_vs_parent`` when every
   cell row has one -- ``delta_basis="delta_vs_parent"``; partial
   parent coverage uses the available deltas only, labelled
   ``delta_vs_parent_partial``; no parent deltas at all falls back to
   raw ``recall``, labelled ``recall_fallback_labelled_not_delta``
   so a recall is never silently read as a delta), ``worst_backward_delta``
   (maximum ``paired_delta_per`` among retention-pivot backward rows
   in the cell, null when no retention rows exist there), and
   ``twin_damaged_cells`` (cell forward MEASURED matched rows with
   ``false_alarm > --twin-fa-max``; null when that parameter is unset).
   Status is ``INCONCLUSIVE`` when the matched-trait intersection is
   empty (no trait is measured forward on every candidate), else
   ``COMPUTED``. Nothing is extrapolated to unmatched traits.
   Reading warnings, carried in the document ``scope``: UNMATCHED
   SUBSETS -- the intersection can shrink to traits that happen to be
   measured everywhere, a biased subset that flatters or damns all
   checkpoints alike; COLLINEAR HOSTS -- host composition is routinely
   collinear with language and speaker, so axes separate descriptions,
   not causes; SMALL-N -- min/median over a handful of matched rows are
   unstable and move with a single cell; RETENTION-BLINDNESS -- the
   forward columns alone cannot see forgetting, which is why every
   cell carries ``worst_backward_delta`` beside them (null means "not
   measured here", never "no forgetting").

I/O schemas
-----------
Input atlas: JSONL (one ``capability_atlas`` row per non-blank line;
a JSON list is also accepted). Required per row: ``checkpoint`` and
at least one of ``segment``/``modifier``/``trait``. Optional, with the
atlas names preferred: ``language``, ``host``, ``modifier``,
``evidence_grade`` (alias ``grade``), ``target_recall``/``recall``,
``twin_false_alarm``/``false_alarm``,
``target_recall_ci95``/``interval95``, ``exposure_kind``/
``exposure.kind``, ``exposure_present``/``exposure.present``,
``exposure_languages``/``exposure.languages``,
``exposure_hosts``/``exposure.hosts``, ``cell_kind``/``kind``/
``direction``, ``prompt_speaker_kind``, ``donor_speaker_kind``,
``donor_language``. Malformed rows (bad checkpoint, non-numeric recall,
exposure kind outside expected|realised|unknown) abort the run
(exit 2, nothing written).

Output matrix: JSONL rows (stdout, or ``--out FILE``), schema
``upb-transfer-matrix-row/1``, fields ``checkpoint``/``stage``
(same value; ``stage`` is the tuple name used in cycle reports),
``trait``, ``trait_kind``, ``segment``, ``modifier``, ``host``,
``language``, ``recipient_language``, ``recipient_host``, ``kind``
(``forward|backward``), ``transfer_axis``, ``delta_vs_parent``,
``recall``, ``false_alarm``,
``recall_ci95``, ``donor_host_recall``, ``donor_host_recalls``
(sorted contributing donor recalls), ``donor_n``, ``donor_status``,
``gap``,
``evidence_grade`` (atlas grade), ``transfer_grade`` and its alias
``grade`` (``MEASURED|INCONCLUSIVE|INCONCLUSIVE_FORWARD|DESCRIPTIVE_NO_PARENT``),
``donor_floor_applied``, ``target_hit_definition``,
``exposure_kind``, ``exposure_present``, ``paired_delta_per``,
``interval95``, ``items_paired``, ``corpus_per``,
``parent_corpus_per``, ``source`` (``atlas|retention_curves``),
``reasons``. Sorted by (checkpoint, trait, segment, modifier,
recipient, kind); JSON keys sorted; byte-identical on rerun.
Progress lines go to stderr so stdout stays pure JSONL.

``--summary FILE``: counts by (axis, kind, grade) -- axes are never
pooled in summaries -- omissions (``omitted_no_evidence``,
``omitted_in_exposure``), retention row count, per-axis
measured-forward counts, the ``--parent-checkpoint`` /
``--donor-floor`` settings echoed, and the abuse warning above
(schema ``upb-transfer-summary/1``). ``--anchor-scores FILE``: schema
``upb-transfer-anchor-scores/2`` as described in step 5.

Interpretation limits / confounders
-----------------------------------
* Forward decidability is exactly as strong as the exposure join it
  rests on: a segment-only expected-exposure join can never licence a
  language/host forward claim, and an ``unknown``-kind join licences
  none at all (INCONCLUSIVE_FORWARD, excluded from anchors).
* ``donor_host_recall`` is a mean over in-exposure MEASURED rows for
  the same checkpoint+trait; it mixes hosts/languages when several
  contribute (see ``donor_host_recalls``), and it is null -- not 0 --
  when no MEASURED donor row exists. The gap beside a low donor value
  is meaningless as independence evidence (abuse warning above).
  Rule 3 of the repo applies: a smaller donor-host gap caused by
  worse donor performance is not voice independence.
* A MEASURED forward row here inherits MEASURED from the atlas grade
  (scored-count/fraction floors + calibrated flag). It asserts the
  cell was measured well enough to read; separateness from the twin
  still has to be read from the row's ``false_alarm``.
* Retention-pivot rows measure PER change vs the parent on paired
  sentences; ``MEASURED`` for them means a paired delta was computed
  (items_paired > 0), not that any segment contrast was acquired.
  They never enter anchor scores.
* Anchor Pareto entries describe only the matched-trait subset of
  THIS atlas. Unmatched subsets can bias every checkpoint alike;
  hosts are collinear with language/speaker; min/median at small
  matched_n are unstable; and forward columns are retention-blind
  except for the explicit ``worst_backward_delta`` column (null =
  not measured, not zero forgetting). There is deliberately no
  scalar combined score to hide behind.
* ``delta_vs_parent`` is only as meaningful as the parent row it
  subtracts (same trait + recipient, recall-bearing) and, with
  ``--parent-checkpoint`` set, its absence demotes forward MEASURED
  to ``INCONCLUSIVE_FORWARD`` (``parent_missing``). Axes separate
  descriptions of novelty (speaker/language/host composition);
  they do not identify a causal channel, and collinear hosts can
  make an axis label follow the language/speaker split instead.

CLI:
  ``transfer_matrix.py ATLAS.jsonl [--retention RET.json]
  [--parent-checkpoint LABEL] [--donor-floor F] [--twin-fa-max F]
  [--out MATRIX.jsonl] [--anchor-scores ANCHORS.json]
  [--summary SUMMARY.json]``
Exit codes: 0 = matrix written (an INCONCLUSIVE anchor document is a
result, not a tool failure); 2 = usage/input error (nothing written).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

SCHEMA_ROW = "upb-transfer-matrix-row/1"
SCHEMA_ANCHOR = "upb-transfer-anchor-scores/2"
SCHEMA_SUMMARY = "upb-transfer-summary/1"
ABUSE_WARNING = (
    "A smaller donor-host gap caused by worse donor performance is not "
    "independence (voice, host or language): gap = donor_host_recall - "
    "recall shrinks when the donor deteriorates just as when the "
    "recipient improves. Always read donor_host_recall beside gap; a "
    "small gap beside a low donor recall is not transfer success. "
    "When donor_status=DONOR_NOT_ACQUIRED the gap is not interpretable "
    "as a transfer gap at all. Anchor summaries are matched-trait "
    "Pareto tables per checkpoint and axis -- unmatched subsets, "
    "collinear hosts, small matched_n and retention-blindness apply; "
    "there is no scalar combined score."
)
EXPOSURE_KINDS = ("expected", "realised", "unknown")
AXES = ("cross_speaker", "cross_language", "host_composition")
_BACKWARD_KINDS = {"backward", "retention", "retain", "retained"}


def _round6(value: float) -> float:
    out = round(float(value), 6)
    return 0.0 if out == 0 else out


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _opt_number(value: Any, field: str, where: str) -> float | None:
    if value is None:
        return None
    if not _is_number(value):
        raise ValueError(f"{where}: {field} must be a finite number or null, got {value!r}")
    return _round6(float(value))


def _opt_str(value: Any, field: str, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{where}: {field} must be a string or null, got {value!r}")
    value = value.strip()
    return value or None


def _opt_str_list(value: Any, field: str, where: str) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where}: {field} must be a list of strings or null")
    return sorted({v.strip() for v in value if v.strip()})


def _interval(value: Any) -> list[float] | None:
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and _is_number(value[0]) and _is_number(value[1])):
        return [_round6(float(value[0])), _round6(float(value[1]))]
    return None


# --------------------------------------------------------------------- atlas loading

def load_atlas(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    stripped = text.strip()
    if not stripped:
        return []
    if stripped[0] == "[":
        try:
            data = json.loads(stripped)
        except ValueError as exc:
            raise ValueError(f"{p}: invalid JSON list: {exc}") from exc
        if not isinstance(data, list):
            raise ValueError(f"{p}: atlas JSON must be a list of rows")
        return [normalize_atlas_row(r, f"{p}: row {i}") for i, r in enumerate(data)]
    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{p}:{line_no}: invalid JSON: {exc}") from exc
        rows.append(normalize_atlas_row(raw, f"{p}:{line_no}"))
    return rows


def normalize_atlas_row(raw: Any, where: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: atlas row is not a JSON object")
    checkpoint = _opt_str(raw.get("checkpoint", raw.get("stage")), "checkpoint", where)
    if checkpoint is None:
        raise ValueError(f"{where}: missing required 'checkpoint'")
    segment = _opt_str(raw.get("segment"), "segment", where)
    modifier = _opt_str(raw.get("modifier"), "modifier", where)
    trait_field = _opt_str(raw.get("trait"), "trait", where)
    if segment is None and modifier is None and trait_field is None:
        raise ValueError(f"{where}: row has no segment, modifier or trait")
    exposure = raw.get("exposure") if isinstance(raw.get("exposure"), dict) else {}

    def exp_field(flat: str, nested: str) -> Any:
        return raw[flat] if raw.get(flat) is not None else exposure.get(nested)

    kind_raw = exp_field("exposure_kind", "kind")
    if kind_raw is not None and not isinstance(kind_raw, str):
        raise ValueError(f"{where}: exposure_kind must be a string or null")
    exposure_kind = None
    if kind_raw is not None:
        exposure_kind = kind_raw.strip().lower()
        exposure_kind = "realised" if exposure_kind == "realized" else exposure_kind
        if exposure_kind not in EXPOSURE_KINDS:
            raise ValueError(f"{where}: exposure_kind {kind_raw!r} is not one of "
                             f"{list(EXPOSURE_KINDS)}")
    present = exp_field("exposure_present", "present")
    if present is not None and not isinstance(present, bool):
        raise ValueError(f"{where}: exposure_present must be a boolean or null")
    grade_raw = raw.get("evidence_grade", raw.get("grade"))
    grade = _opt_str(grade_raw, "evidence_grade", where)
    cell_kind = _opt_str(raw.get("cell_kind", raw.get("kind", raw.get("direction"))),
                         "cell_kind", where)
    recall = _opt_number(raw.get("target_recall", raw.get("recall")),
                         "target_recall", where)
    false_alarm = _opt_number(raw.get("twin_false_alarm", raw.get("false_alarm")),
                              "twin_false_alarm", where)
    trait = trait_field or modifier or segment
    return {
        "checkpoint": checkpoint,
        "segment": segment, "modifier": modifier,
        "host": _opt_str(raw.get("host"), "host", where),
        "language": _opt_str(raw.get("language"), "language", where),
        "trait": trait,
        "trait_kind": "modifier" if modifier is not None else "segment",
        "cell_kind": cell_kind.lower() if cell_kind else None,
        "grade": grade.upper() if grade else None,
        "target_hit_definition": _opt_str(raw.get("target_hit_definition"),
                                          "target_hit_definition", where),
        "recall": recall, "false_alarm": false_alarm,
        "recall_ci95": _interval(raw.get("target_recall_ci95", raw.get("interval95"))),
        "exposure_kind": exposure_kind, "exposure_present": present,
        "exposure_languages": _opt_str_list(
            exp_field("exposure_languages", "languages"), "exposure_languages", where),
        "exposure_hosts": _opt_str_list(
            exp_field("exposure_hosts", "hosts"), "exposure_hosts", where),
        "prompt_speaker_kind": _opt_str(raw.get("prompt_speaker_kind"),
                                        "prompt_speaker_kind", where),
        "donor_speaker_kind": _opt_str(raw.get("donor_speaker_kind"),
                                       "donor_speaker_kind", where),
        "donor_language": _opt_str(raw.get("donor_language"), "donor_language", where),
    }


# --------------------------------------------------------------------- retention pivot

def retention_rows(data: Any, where: str = "<retention>",
                   donor_floor: float | None = None) -> list[dict[str, Any]]:
    """Pivot a retention_curves report into backward matrix rows (internal form)."""
    if not isinstance(data, dict) or not isinstance(data.get("arms"), dict):
        raise ValueError(f"{where}: retention JSON has no 'arms' object "
                         "(expected a retention_curves report)")
    parent = data.get("parent") if isinstance(data.get("parent"), dict) else {}
    out = []
    for arm in sorted(data["arms"], key=str):
        entry = data["arms"][arm]
        if not isinstance(entry, dict) or entry.get("status") != "OK":
            out.append({
                "checkpoint": str(arm), "trait": None, "trait_kind": None,
                "segment": None, "modifier": None, "host": None, "language": None,
                "kind": "backward", "recall": None, "false_alarm": None,
                "recall_ci95": None, "donor_host_recall": None,
                "donor_host_recalls": [], "donor_n": 0, "gap": None,
                "transfer_axis": "host_composition", "delta_vs_parent": None,
                "donor_status": ("donor_floor_not_set" if donor_floor is None
                                 else "donor_missing"),
                "grade": "INCONCLUSIVE", "exposure_kind": None, "exposure_present": None,
                "paired_delta_per": None, "interval95": None, "items_paired": None,
                "corpus_per": None, "parent_corpus_per": None,
                "source": "retention_curves",
                "reasons": ["retention_arm_unavailable"],
            })
            continue
        languages = entry.get("languages") if isinstance(entry.get("languages"), dict) else {}
        for lang in sorted(languages, key=str):
            le = languages[lang] if isinstance(languages[lang], dict) else {}
            paired = le.get("paired") if isinstance(le.get("paired"), dict) else None
            delta = paired.get("mean_change") if paired else None
            items = paired.get("items_paired") if paired else None
            measured = (_is_number(delta) and isinstance(items, int)
                        and not isinstance(items, bool) and items > 0)
            corpus = le.get("corpus_per")
            parent_corpus = le.get("parent_corpus_per", parent.get("languages", {})
                                  .get(lang, {}).get("corpus_per")
                                  if isinstance(parent.get("languages"), dict) else None)
            out.append({
                "checkpoint": str(arm), "trait": None, "trait_kind": None,
                "segment": None, "modifier": None, "host": None, "language": str(lang),
                "kind": "backward", "recall": None, "false_alarm": None,
                "recall_ci95": None, "donor_host_recall": None,
                "donor_host_recalls": [], "donor_n": 0, "gap": None,
                "transfer_axis": "host_composition", "delta_vs_parent": None,
                "donor_status": ("donor_floor_not_set" if donor_floor is None
                                 else "donor_missing"),
                "grade": "MEASURED" if measured else "INCONCLUSIVE",
                "evidence_grade": None,
                "transfer_grade": "MEASURED" if measured else "INCONCLUSIVE",
                "donor_floor_applied": donor_floor,
                "target_hit_definition": None,
                "exposure_kind": None, "exposure_present": None,
                "paired_delta_per": _round6(float(delta)) if _is_number(delta) else None,
                "interval95": _interval(paired.get("interval95")) if paired else None,
                "items_paired": items if isinstance(items, int) and not isinstance(items, bool) else None,
                "corpus_per": _round6(float(corpus)) if _is_number(corpus) else None,
                "parent_corpus_per": (_round6(float(parent_corpus))
                                      if _is_number(parent_corpus) else None),
                "source": "retention_curves",
                "reasons": [] if measured else ["no_paired_delta_or_no_paired_items"],
            })
    return out


# --------------------------------------------------------------------- matrix build

def _forward_verdict(row: dict[str, Any]) -> tuple[str, str]:
    """-> (decidable|in_exposure|undecidable, reason) for a forward candidate."""
    if row["exposure_kind"] not in ("expected", "realised"):
        return "undecidable", "exposure_kind_unknown_or_missing"
    if row["exposure_present"] is False:
        return "decidable", "trait_not_in_exposure_join_for_checkpoint"
    if row["exposure_present"] is None:
        return "undecidable", "exposure_present_unknown"
    languages, hosts = row["exposure_languages"], row["exposure_hosts"]
    language, host = row["language"], row["host"]
    if languages and language is not None and language not in languages:
        return "decidable", "recipient_language_not_in_exposure_join"
    if hosts and host is not None and host not in hosts:
        return "decidable", "recipient_host_not_in_exposure_join"
    if (languages and language in (languages or [])) or (hosts and host in (hosts or [])):
        return "in_exposure", "recipient_inside_exposure_join"
    if languages is not None or hosts is not None:
        return "undecidable", "exposure_scope_does_not_cover_recipient_check"
    return "undecidable", "exposure_scope_segment_only"


def validate_transfer_params(parent_checkpoint: Any = None, donor_floor: Any = None,
                             twin_fa_max: Any = None) -> tuple[str | None, float | None, float | None]:
    parent = None
    if parent_checkpoint is not None:
        if not isinstance(parent_checkpoint, str) or not parent_checkpoint.strip():
            raise ValueError("parent_checkpoint must be a non-empty string or None")
        parent = parent_checkpoint.strip()
    floor = None
    if donor_floor is not None:
        if not _is_number(donor_floor):
            raise ValueError("donor_floor must be a finite number or None")
        floor = float(donor_floor)
    twin_cap = None
    if twin_fa_max is not None:
        if not _is_number(twin_fa_max) or not (0.0 <= float(twin_fa_max) <= 1.0):
            raise ValueError("twin_fa_max must be a finite number in [0, 1] or None")
        twin_cap = float(twin_fa_max)
    return parent, floor, twin_cap


def donor_status_for(donor_mean: float | None, donor_floor: float | None) -> str:
    if donor_floor is None:
        return "donor_floor_not_set"
    if donor_mean is None:
        return "donor_missing"
    return "DONOR_NOT_ACQUIRED" if donor_mean < donor_floor else "DONOR_MEETS_FLOOR"


def transfer_axis_for(row: dict[str, Any], donor_speaker_kinds: set[str],
                      donor_languages: set[str]) -> str:
    prompt = row.get("prompt_speaker_kind")
    if prompt is not None:
        donor_kind = row.get("donor_speaker_kind")
        if donor_kind is not None and prompt != donor_kind:
            return "cross_speaker"
        if donor_kind is None and donor_speaker_kinds and prompt not in donor_speaker_kinds:
            return "cross_speaker"
    donor_langs: set[str] = set()
    if row.get("exposure_languages"):
        donor_langs.update(row["exposure_languages"])
    elif row.get("donor_language"):
        donor_langs.add(row["donor_language"])
    else:
        donor_langs.update(donor_languages)
    language = row.get("language")
    if language is not None and donor_langs and language not in donor_langs:
        return "cross_language"
    return "host_composition"


def build_matrix(atlas_rows: list[dict[str, Any]],
                 retention_data: Any = None,
                 retention_where: str = "<retention>", *,
                 parent_checkpoint: str | None = None,
                 donor_floor: float | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    parent_checkpoint, donor_floor, _twin_cap = validate_transfer_params(
        parent_checkpoint, donor_floor, None)
    donor_values: dict[tuple[str, str], list[float]] = {}
    donor_speaker_kinds: dict[tuple[str, str], set[str]] = {}
    donor_languages: dict[tuple[str, str], set[str]] = {}
    for row in atlas_rows:
        if (row["grade"] == "MEASURED" and row["recall"] is not None
                and row["exposure_present"] is True
                and row["cell_kind"] not in _BACKWARD_KINDS):
            key = (row["checkpoint"], row["trait"])
            donor_values.setdefault(key, []).append(row["recall"])
            if row.get("prompt_speaker_kind"):
                donor_speaker_kinds.setdefault(key, set()).add(row["prompt_speaker_kind"])
            if row.get("language"):
                donor_languages.setdefault(key, set()).add(row["language"])
    donor_index = {}
    for key in sorted(donor_values):
        values = sorted(donor_values[key])
        donor_index[key] = (values, _round6(sum(values) / len(values)))

    parent_index: dict[tuple[str, str | None, str | None], list[dict[str, Any]]] = {}
    if parent_checkpoint is not None:
        for row in atlas_rows:
            if row["checkpoint"] == parent_checkpoint and row["recall"] is not None:
                pkey = (row["trait"], row["language"], row["host"])
                parent_index.setdefault(pkey, []).append(row)
        for pkey in parent_index:
            parent_index[pkey].sort(key=lambda r: (
                0 if r["grade"] == "MEASURED" else 1, r["segment"] or "", r["trait"] or ""))

    def parent_recall_for(row: dict[str, Any]) -> float | None:
        if parent_checkpoint is None or row["checkpoint"] == parent_checkpoint:
            return None
        candidates = parent_index.get((row["trait"], row["language"], row["host"]), [])
        return candidates[0]["recall"] if candidates else None

    matrix: list[dict[str, Any]] = []
    omitted_no_evidence = 0
    omitted_in_exposure = 0
    for row in atlas_rows:
        if row["grade"] == "NO_EVIDENCE":
            omitted_no_evidence += 1
            continue
        reasons: list[str] = []
        values, donor_mean = donor_index.get((row["checkpoint"], row["trait"]), ([], None))
        gap = (_round6(donor_mean - row["recall"])
               if donor_mean is not None and row["recall"] is not None else None)
        axis = transfer_axis_for(
            row,
            donor_speaker_kinds.get((row["checkpoint"], row["trait"]), set()),
            donor_languages.get((row["checkpoint"], row["trait"]), set()))
        donor_status = donor_status_for(donor_mean, donor_floor)
        if donor_status == "DONOR_NOT_ACQUIRED":
            reasons.append("gap_not_interpretable_donor_not_acquired")
        parent_recall = parent_recall_for(row)
        delta_vs_parent = (_round6(row["recall"] - parent_recall)
                           if parent_recall is not None and row["recall"] is not None else None)
        if row["cell_kind"] in _BACKWARD_KINDS:
            kind = "backward"
            grade = "MEASURED" if row["grade"] == "MEASURED" else "INCONCLUSIVE"
            reasons.append("backward_flagged_cell")
        else:
            verdict, reason = _forward_verdict(row)
            if verdict == "in_exposure":
                omitted_in_exposure += 1
                continue
            kind = "forward"
            reasons.append(reason)
            parent_missing = parent_checkpoint is not None and parent_recall is None
            if parent_missing:
                reasons.append("parent_missing")
            if verdict == "undecidable" or parent_missing:
                grade = "INCONCLUSIVE_FORWARD"
            elif parent_checkpoint is None:
                # No designated parent: a single-checkpoint level is NOT
                # measured transfer (it may be pre-existing parent skill).
                # Fail-closed lives in the schema, not only in prose.
                grade = "DESCRIPTIVE_NO_PARENT"
                reasons.append("parent_not_designated_descriptive_only")
            else:
                grade = "MEASURED" if row["grade"] == "MEASURED" else "INCONCLUSIVE"
        matrix.append({
            "schema": SCHEMA_ROW,
            "checkpoint": row["checkpoint"], "stage": row["checkpoint"],
            "trait": row["trait"], "trait_kind": row["trait_kind"],
            "segment": row["segment"], "modifier": row["modifier"],
            "host": row["host"], "language": row["language"],
            "recipient_language": row["language"], "recipient_host": row["host"],
            "kind": kind, "recall": row["recall"], "false_alarm": row["false_alarm"],
            "recall_ci95": row["recall_ci95"],
            "transfer_axis": axis,
            "delta_vs_parent": delta_vs_parent if kind == "forward" else None,
            "donor_host_recall": donor_mean,
            "donor_host_recalls": list(values), "donor_n": len(values),
            "donor_status": donor_status,
            "donor_floor_applied": donor_floor,
            "target_hit_definition": row.get("target_hit_definition"),
            "evidence_grade": row["grade"], "transfer_grade": grade,
            "gap": gap, "grade": grade,
            "exposure_kind": row["exposure_kind"],
            "exposure_present": row["exposure_present"],
            "paired_delta_per": None, "interval95": None, "items_paired": None,
            "corpus_per": None, "parent_corpus_per": None,
            "source": "atlas", "reasons": sorted(set(reasons)),
        })

    retention_count = 0
    if retention_data is not None:
        pivoted = retention_rows(retention_data, retention_where, donor_floor=donor_floor)
        retention_count = len(pivoted)
        matrix.extend(pivoted)

    matrix.sort(key=lambda r: tuple("" if r.get(f) is None else str(r.get(f)) for f in
                                    ("checkpoint", "trait", "segment", "modifier",
                                     "recipient_language", "recipient_host", "kind")))
    counts: dict[str, Any] = {}
    measured_forward_by_axis: dict[str, int] = {axis: 0 for axis in AXES}
    for row in matrix:
        axis_counts = counts.setdefault(row.get("transfer_axis") or "host_composition", {})
        bucket = axis_counts.setdefault(row["kind"], {})
        bucket[row["grade"]] = bucket.get(row["grade"], 0) + 1
        if row["kind"] == "forward" and row["grade"] == "MEASURED":
            axis_key = row.get("transfer_axis") or "host_composition"
            measured_forward_by_axis[axis_key] = measured_forward_by_axis.get(axis_key, 0) + 1
    summary = {
        "schema": SCHEMA_SUMMARY,
        "total_rows": len(matrix),
        "counts_by_axis_kind_grade": {
            axis: {k: {g: counts[axis][k][g] for g in sorted(counts[axis][k])}
                   for k in sorted(counts[axis])}
            for axis in sorted(counts)},
        "measured_forward_by_axis": measured_forward_by_axis,
        "parent_checkpoint": parent_checkpoint,
        "donor_floor": donor_floor,
        "omitted_no_evidence": omitted_no_evidence,
        "omitted_in_exposure": omitted_in_exposure,
        "retention_rows": retention_count,
        "abuse_warning": ABUSE_WARNING,
    }
    return matrix, summary


def anchor_scores(matrix: list[dict[str, Any]], *, checkpoints: Any = None,
                  parent_checkpoint: Any = None,
                  twin_fa_max: Any = None) -> dict[str, Any]:
    """Matched-trait Pareto summary per candidate checkpoint and axis.

    No scalar combined score is emitted. ``checkpoints`` is the atlas
    checkpoint list when the caller has it (CLI does); the designated
    parent baseline is excluded from candidates. Without it, candidates
    are the checkpoints present among forward rows (minus parent).
    """
    _parent, _floor, twin_cap = validate_transfer_params(parent_checkpoint, None, twin_fa_max)
    if checkpoints is not None:
        candidates = sorted({str(c) for c in checkpoints
                             if _parent is None or str(c) != _parent})
    else:
        candidates = sorted({r["checkpoint"] for r in matrix
                             if r["kind"] == "forward"
                             and (_parent is None or r["checkpoint"] != _parent)})
    trait_sets: dict[str, set[tuple[str, str | None]]] = {c: set() for c in candidates}
    for row in matrix:
        if (row["kind"] == "forward" and row["grade"] == "MEASURED"
                and row["checkpoint"] in trait_sets and row.get("trait") is not None):
            trait_sets[row["checkpoint"]].add((row["trait"], row.get("trait_kind")))
    matched: set[tuple[str, str | None]] = set()
    if candidates:
        matched = set.intersection(*trait_sets.values()) if trait_sets else set()
    matched_traits = [{"trait": t, "trait_kind": k}
                      for t, k in sorted(matched, key=lambda x: (x[0], x[1] or ""))]

    pareto = []
    for ckpt in candidates:
        for axis in AXES:
            cell_rows = [r for r in matrix
                         if r["kind"] == "forward" and r["grade"] == "MEASURED"
                         and r["checkpoint"] == ckpt
                         and r.get("transfer_axis", "host_composition") == axis
                         and (r.get("trait"), r.get("trait_kind")) in matched]
            deltas = [r["delta_vs_parent"] for r in cell_rows
                      if r.get("delta_vs_parent") is not None]
            if cell_rows and len(deltas) == len(cell_rows):
                values, basis = deltas, "delta_vs_parent"
            elif deltas:
                values, basis = deltas, "delta_vs_parent_partial"
            elif cell_rows:
                values = [r["recall"] for r in cell_rows if r.get("recall") is not None]
                basis = "recall_fallback_labelled_not_delta"
            else:
                values, basis = [], None
            backward_deltas = [r["paired_delta_per"] for r in matrix
                               if r["kind"] == "backward"
                               and r.get("source") == "retention_curves"
                               and r["checkpoint"] == ckpt
                               and r.get("transfer_axis", "host_composition") == axis
                               and r.get("paired_delta_per") is not None]
            twin_damaged = None
            if twin_cap is not None:
                twin_damaged = sum(1 for r in cell_rows
                                   if r.get("false_alarm") is not None
                                   and r["false_alarm"] > twin_cap)
            pareto.append({
                "checkpoint": ckpt, "transfer_axis": axis,
                "matched_n": len(cell_rows),
                "matched_traits": sorted({r["trait"] for r in cell_rows}),
                "min_delta_vs_parent": _round6(min(values)) if values else None,
                "median_delta_vs_parent": (_round6(float(statistics.median(values)))
                                           if values else None),
                "delta_basis": basis,
                "worst_backward_delta": (_round6(max(backward_deltas))
                                         if backward_deltas else None),
                "twin_damaged_cells": twin_damaged,
            })
    return {
        "schema": SCHEMA_ANCHOR,
        "status": "COMPUTED" if matched else "INCONCLUSIVE",
        "scope": ("Matched-trait Pareto summary per candidate checkpoint and "
                  "transfer axis; no scalar combined score anywhere. Warnings: "
                  "unmatched subsets (the intersection over all candidate "
                  "checkpoints can shrink to a biased trait subset), collinear "
                  "hosts (host composition is collinear with language and "
                  "speaker), small-n (min/median over few matched rows are "
                  "unstable), and retention-blindness (forward columns alone "
                  "cannot see forgetting; worst_backward_delta is null when no "
                  "retention rows exist in the cell, never zero forgetting). "
                  "delta_vs_parent falls back to recall only when labelled "
                  "recall_fallback_labelled_not_delta."),
        "checkpoints": candidates,
        "parent_checkpoint": _parent,
        "twin_fa_max": twin_cap,
        "matched_traits": matched_traits,
        "pareto": pareto,
    }


# --------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas", help="capability atlas JSONL (from capability_atlas.py)")
    parser.add_argument("--retention", default=None,
                        help="retention_curves report JSON (optional; pivots per-language "
                             "paired deltas into backward rows)")
    parser.add_argument("--parent-checkpoint", default=None,
                        help="parent checkpoint label: forward MEASURED then requires a "
                             "parent row (same trait+recipient) and delta_vs_parent is set")
    parser.add_argument("--donor-floor", type=float, default=None,
                        help="donor recall floor; below it donor_status=DONOR_NOT_ACQUIRED "
                             "and the gap is not interpretable (default None = not set)")
    parser.add_argument("--twin-fa-max", type=float, default=None,
                        help="twin false-alarm ceiling for twin_damaged_cells in the "
                             "anchor Pareto summary (default None = not counted)")
    parser.add_argument("--out", default=None,
                        help="transfer matrix JSONL output (default stdout)")
    parser.add_argument("--anchor-scores", default=None,
                        help="anchor scores JSON output (optional)")
    parser.add_argument("--summary", default=None, help="summary JSON output (optional)")
    args = parser.parse_args(argv)

    try:
        parent_checkpoint, donor_floor, twin_cap = validate_transfer_params(
            args.parent_checkpoint, args.donor_floor, args.twin_fa_max)
        atlas_rows = load_atlas(args.atlas)
        retention_data = None
        retention_where = "<retention>"
        if args.retention is not None:
            retention_data = json.loads(Path(args.retention).read_text(encoding="utf-8-sig"))
            retention_where = str(args.retention)
        matrix, summary = build_matrix(atlas_rows, retention_data, retention_where,
                                       parent_checkpoint=parent_checkpoint,
                                       donor_floor=donor_floor)
        anchors = anchor_scores(
            matrix, checkpoints=sorted({r["checkpoint"] for r in atlas_rows}),
            parent_checkpoint=parent_checkpoint, twin_fa_max=twin_cap)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in matrix)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.anchor_scores:
        Path(args.anchor_scores).write_text(
            json.dumps(anchors, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8")
    if args.summary:
        Path(args.summary).write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8")
    print(f"wrote {len(matrix)} transfer rows "
          f"(forward MEASURED by axis={summary['measured_forward_by_axis']}; "
          f"anchors {anchors['status']} matched_traits={len(anchors['matched_traits'])})",
          file=sys.stderr)
    print(ABUSE_WARNING, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

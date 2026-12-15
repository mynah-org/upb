#!/usr/bin/env python3
"""Cost-to-first-pass curves for one arm's checkpoint series (pure stdlib CPU tool).

Problem
-------
A retention/acquisition readout answers "did this checkpoint pass?" per step,
but the operating-point question is cost-shaped: at which step did ALL
pre-registered gates pass simultaneously for the first time, how much GPU time
and donor exposure (unique minutes, drawn rows) had been spent by then, and
what did each additional checkpoint cost? Picking the minimum-PER checkpoint
instead would silently drop the retention/cap gates. This tool joins a
checkpoint series (cost side) to retention_curves reports (verdict side) and
reports, per checkpoint, every gate verdict, plus the FIRST checkpoint at
which every gate passes at once (fail-closed: a missing cell, a missing
report, or an INCONCLUSIVE verdict blocks it exactly like a FAIL).

Gate evaluation is NOT reimplemented: this tool imports
``experiments/prosody/retention_curves.py`` by file path (the sibling import
pattern used across experiments/prosody) and calls its ``evaluate_gates`` with
the caller's gates file, so the gates-file format, aliases, thresholds and
PASS/FAIL/INCONCLUSIVE semantics are exactly retention_curves'. Paired
statistics therefore also stay in STIT / paired_recognition.py, consumed here
only as already-paired retention reports.

Inputs
------
--series FILE (required): JSONL, one object per checkpoint of ONE arm:

    {"arm": "CTRL", "checkpoint": "checkpoint_000500.pt", "step": 500,
     "unique_donor_minutes": 12.5, "exposure_rows": 4000,
     "gpu_seconds": 612.0,
     "retention": "b1_pv500.json"}            # optional, see below

  * ``step`` (int >= 0) and ``checkpoint`` (string) are required; ``arm``
    (string) is required unless --arm is given (and must then be unique in
    the file after filtering). Rows may be in any file order; output is
    sorted by ascending step, and duplicate steps are an error.
  * ``unique_donor_minutes`` / ``exposure_rows`` / ``gpu_seconds`` are
    numbers or null/absent (emitted as null, marginals null). ``gpu_seconds``
    is the INCREMENTAL GPU time spent reaching this checkpoint from the
    previous series checkpoint (the training segment, as recorded by the
    caller); cumulative GPU seconds are the running sum in step order. A row
    may carry ``gpu_seconds_cumulative`` instead with
    ``gpu_seconds_is_cumulative: true``; increments are then differences of
    successive cumulative values. Optional passthrough cost-vector fields:
    ``unique_donor_rows``, ``eval_gpu_s``, ``budget_minutes``, ``strategy``
    (semantics in the Output section below).
  * ``queue_id`` (exact queue entry id) or ``queue_pattern`` (substring of
    an entry id) optionally resolve the incremental GPU seconds from
    --queue when ``gpu_seconds`` is absent (see Queue below).
  * Retention linkage, any of:
      - ``retention`` / ``retention_file`` / ``retention_path``: a path
        string, or a LIST of path strings (one per panel, e.g. an
        acquisition report and a retention report for the same checkpoint;
        arm entries are merged, later files winning field-by-field and
        language-by-language). A pointer is matched against the --retention
        files by exact string then by basename; if no --retention file
        matches and the path exists on disk it is loaded directly.
      - ``retention_arm``: the arm name inside the retention report when it
        differs from the series ``arm``. Gate evaluation then exposes that
        entry under BOTH names, so a gates file written against either
        name evaluates as written.
      - ``arms``: an inline retention_curves-format ``arms`` mapping for
        this checkpoint (with optional ``calibrated_languages``), evaluated
        against --gates exactly like a report file.
      - ``gates``: an inline ``{gate_id: "PASS"|"FAIL"|"INCONCLUSIVE"}``
        mapping, used only when no retention report/arms entry is available
        for the row. Values outside the three verdicts are an error.
    Row linkage takes precedence over --retention-step mappings, which take
    precedence over a single --retention file applied to every row.

--retention FILE (repeatable): retention_curves report JSONs
    (schema ``upb-retention-curves/1``: ``arms`` mapping with per-arm
    ``languages``/``paired``, ``calibrated_aggregate``, ``all``; top-level
    ``calibrated_languages``). They are a pool matched by series pointers,
    or --retention-step STEP=FILE mappings (repeat --retention-step to map
    one step to several panels; the mapping order is the merge order).

--gates FILE: the retention_curves gates spec, reused verbatim (its
    ``evaluate_gates`` semantics, including unknown-key INCONCLUSIVE and
    fail-closed missing arm/language). If omitted, a matched report's own
    ``gates`` verdict list is used (filtered to this arm); if neither
    exists the checkpoint gets the single synthetic gate
    ``_no_gates_evaluated: INCONCLUSIVE`` and can never pass.

--queue FILE (optional): a standalone queue JSON as written by
    scripts/queue_worker.py (a list of entries, or an object with
    ``entries``). Realised duration per entry is read, in order, from a
    numeric ``gpu_seconds``/``duration_s``/``elapsed_s`` field, else from
    ISO ``started_at``/``finished_at`` timestamps on the entry. This is
    best-effort by design: the current worker records those timestamps on
    the entry, but older/foreign queue files may not, in which case the
    field stays null with a warning and ``gpu_seconds`` from --series
    remains the source of truth. Queue durations are wall-clock entry
    durations, not metered GPU-seconds; no GPU-hour budget accounting is
    claimed from them.

Output JSON (schema ``upb-acquisition-cost/1``, sorted keys, deterministic):
    checkpoints[]: {step, checkpoint, unique_donor_minutes, exposure_rows,
      gpu_seconds (incremental), gpu_seconds_source, cumulative_gpu_seconds,
      gates {id: verdict}, gate_details [retention_curves verdict dicts],
      all_pass, retention_sources}
    marginal[]: between adjacent checkpoints {from_step, to_step,
      delta_unique_donor_minutes, delta_exposure_rows, gpu_seconds}
    first_pass: the earliest all_pass checkpoint
      {step, checkpoint, cumulative_gpu_seconds, unique_donor_minutes,
      exposure_rows} or null; ``first_pass_reason`` explains a null (the
      checkpoint with the fewest non-PASS gates and its blocking gate ids,
      or the structural reason). ``cost_to_first_pass`` mirrors first_pass
      with explicit cost keys (null when there is no first pass -- the cost
      of a pass that never happened is not invented).
    all_pass is true iff the gates dict is non-empty and every verdict is
    PASS. A checkpoint with no matched retention report evaluates its gates
    spec against an empty arms mapping, i.e. every gate INCONCLUSIVE.

Two milestones are reported (Neon reconciliation):

* ``first_promotion_pass`` / ``first_promotion_pass_step`` -- the strict
  milestone: the earliest checkpoint at which ALL gates PASS with zero
  INCONCLUSIVE. This is exactly the historical ``first_pass`` semantics;
  the key ``first_pass`` is kept as an alias of the promotion milestone
  (same object) for backward compatibility.
* ``first_candidate`` / ``first_candidate_step`` -- the screening knee,
  explicitly NOT a pass: the earliest checkpoint at which all ACQUISITION
  gates for this arm PASS and no gate anywhere is FAIL. INCONCLUSIVE
  verdicts (e.g. an underpowered retention panel whose interval straddles
  its bound) do not block candidacy but tag the milestone and that
  checkpoint with ``screening_tag: "underpowered_screening_panel"``; a
  candidate with no INCONCLUSIVE carries a null tag. Acquisition gates are
  identified robustly, in this order: (1) verdict ``kind == "acquisition"``
  from retention_curves.evaluate_gates, restricted to this series arm;
  (2) gate-id prefix ``acquisition:<arm>:`` (retention_curves ids encode
  kind/arm/language); (3) expansion of the ``acquisition`` list of the
  loaded gates spec to its expected ids (incl. ``#n`` duplicates). Inline
  ``gates`` dicts without details resolve by rule (2).

``promotion_pass_window`` is the contiguous run (in series order) of
promotion-passing checkpoints containing the first promotion pass: its
step/checkpoint lists plus span widths (``width_steps`` = last step minus
first step; ``width_gpu_seconds``/``width_seconds`` = cumulative GPU span
across the window, or the summed incremental seconds inside it when an
endpoint cumulative is unknown; null when neither is computable). The
window breaks at the first non-passing checkpoint on either side (for the
first pass, the left break is by construction its predecessor).

Physical cost vector (passthrough, no currency conversion): optional
series fields ``unique_donor_rows`` (-> per-checkpoint
``donor_passes = exposure_rows / unique_donor_rows``), ``eval_gpu_s``
(-> running ``cumulative_eval_gpu_seconds``), and the grouping fields
``budget_minutes`` / ``strategy`` are carried onto each checkpoint (and
the milestone objects) verbatim. ``budget_minutes``/``strategy`` exist so
a titration series can be grouped externally by (budget, strategy); this
tool applies no logic to them. Nulls propagate as for training GPU
seconds (once a cumulative is unknown it stays unknown downstream).

--md FILE writes a small Markdown table (one row per checkpoint + the
first-pass line). Exit codes: 0 = a first pass exists; 1 = inputs complete
but no checkpoint passes all gates; 2 = usage error / unreadable required
input (series, gates, or an explicitly named --retention/--queue file);
4 = report written but a retention pointer inside the series could not be
resolved/loaded (those checkpoints are INCONCLUSIVE, fail-closed).

Limits: this tool does not run retention_curves or any paired statistic; it
cannot recover a report nobody produced. ``unique_donor_minutes`` and
``exposure_rows`` are whatever the caller recorded in the series (commonly
exposure_rows = step * batch_size from the trainer checkpoint/config; see
experiments/prosody/exposure_replay.py for the offline auditor that checks
what such numbers can and cannot mean). GPU seconds are caller/queue
accounting, not a budget ledger: reconcile against the queue budget guard
before quoting GPU-hours.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = "upb-acquisition-cost/1"
VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE")

_HERE = Path(__file__).resolve()


def _retention_curves_candidates():
    yield _HERE.parent / "retention_curves.py"
    yield _HERE.parents[2] / "experiments" / "prosody" / "retention_curves.py"
    yield Path.cwd() / "experiments" / "prosody" / "retention_curves.py"


_RC_CACHE = None


def load_retention_curves_module(path=None):
    """Import retention_curves.py by file path (sibling pattern); stdlib-only at import."""
    global _RC_CACHE
    if path is None and _RC_CACHE is not None:
        return _RC_CACHE
    import os
    cands = []
    if path:
        cands.append(Path(path))
    env = os.environ.get("UPB_RETENTION_CURVES_PATH")
    if env:
        cands.append(Path(env))
    cands.extend(_retention_curves_candidates())
    for p in cands:
        if p.is_file():
            spec = importlib.util.spec_from_file_location("upb_retention_curves_for_acquisition_cost", str(p))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot build an import spec for {p}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            if not callable(getattr(mod, "evaluate_gates", None)):
                raise RuntimeError(f"{p}: retention_curves module has no callable evaluate_gates()")
            if path is None:
                _RC_CACHE = mod
            return mod
    raise RuntimeError(
        "retention_curves.py not found (looked in: " + ", ".join(str(c) for c in cands)
        + "); set UPB_RETENTION_CURVES_PATH")


# --------------------------------------------------------------------------- small helpers

def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _num(x):
    return float(x) if _is_number(x) else None


def _error_str(e):
    s = str(e)
    return s if s else repr(e)


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_text(path, text):
    p = Path(path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _round6(x):
    return None if x is None else round(float(x), 6)


# --------------------------------------------------------------------------- series

def load_series(path):
    """Parse the series JSONL. Returns (rows, errors); raises ValueError on malformed rows."""
    rows, errors = [], []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path}:{lineno}: not JSON ({e})") from e
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: series row is not a JSON object")
            step = row.get("step")
            if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                raise ValueError(f"{path}:{lineno}: step must be an int >= 0, got {step!r}")
            ckpt = row.get("checkpoint")
            if not isinstance(ckpt, str) or not ckpt:
                raise ValueError(f"{path}:{lineno}: checkpoint must be a non-empty string")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no series rows")
    return rows, errors


def filter_series(rows, arm):
    """Select one arm's rows; arm=None requires the file to hold exactly one arm."""
    arms_present = sorted({str(r.get("arm")) for r in rows if r.get("arm") is not None})
    missing_arm = [r.get("step") for r in rows if r.get("arm") is None]
    if arm is None:
        if missing_arm:
            raise ValueError(f"series rows at steps {missing_arm} have no 'arm'; pass --arm")
        if len(arms_present) != 1:
            raise ValueError(
                f"series holds arms {arms_present}; pass --arm to select one (tool is per-arm)")
        arm = arms_present[0]
    else:
        rows = [r for r in rows if str(r.get("arm")) == str(arm)]
        if not rows:
            raise ValueError(f"--arm {arm!r} matches no series row (arms present: {arms_present})")
    seen_step = {}
    for r in rows:
        s = r["step"]
        if s in seen_step:
            raise ValueError(f"duplicate step {s} for arm {arm!r} ({seen_step[s]!r} and {r.get('checkpoint')!r})")
        seen_step[s] = r.get("checkpoint")
    return arm, sorted(rows, key=lambda r: r["step"])


def incremental_gpu_seconds(rows):
    """Per-row incremental gpu_seconds, honouring gpu_seconds_cumulative rows.

    Returns (list of (value|None, source), warnings). A row with an explicit
    incremental gpu_seconds wins; a cumulative row yields the difference to
    the previous row's cumulative value (None for the first cumulative row
    when no earlier cumulative total is known, unless it also carries an
    incremental value).
    """
    out, warnings = [], []
    prev_cum = None
    for r in rows:
        inc = _num(r.get("gpu_seconds"))
        cum = _num(r.get("gpu_seconds_cumulative"))
        is_cum = bool(r.get("gpu_seconds_is_cumulative")) or (cum is not None and inc is None and "gpu_seconds" not in r)
        if inc is not None and not (r.get("gpu_seconds_is_cumulative") and cum is not None):
            out.append((inc, "series"))
            if cum is not None:
                prev_cum = cum
            continue
        if cum is not None:
            if prev_cum is None:
                if inc is not None:
                    out.append((inc, "series"))
                else:
                    out.append((None, "unresolved"))
                    warnings.append(f"step {r.get('step')}: cumulative gpu_seconds with no previous "
                                    "cumulative total; incremental value unknown")
            else:
                out.append((cum - prev_cum, "series_cumulative"))
            prev_cum = cum
            continue
        if is_cum:
            out.append((None, "unresolved"))
            warnings.append(f"step {r.get('step')}: gpu_seconds_is_cumulative set but no numeric value")
            continue
        out.append((None, "unresolved"))
    return out, warnings


# --------------------------------------------------------------------------- queue (best-effort)

def queue_entries(container):
    """Entries of a standalone queue file: a list, or a dict with 'entries' (queue_worker.py)."""
    if isinstance(container, dict):
        entries = container.get("entries")
        if isinstance(entries, list):
            return entries
        raise ValueError("queue object has no 'entries' list")
    if isinstance(container, list):
        return container
    raise ValueError("queue file is neither a list nor an object with 'entries'")


def _parse_iso(value):
    if not isinstance(value, str) or not value.strip():
        return None
    txt = value.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(txt)
    except ValueError:
        return None


def queue_entry_duration_seconds(entry):
    """Realised wall duration of one queue entry, or None (see module docstring order)."""
    if not isinstance(entry, dict):
        return None
    for field in ("gpu_seconds", "duration_s", "elapsed_s", "duration_seconds"):
        v = _num(entry.get(field))
        if v is not None and v >= 0:
            return v
    start, finish = _parse_iso(entry.get("started_at")), _parse_iso(entry.get("finished_at"))
    if start is not None and finish is not None:
        delta = (finish - start).total_seconds()
        return delta if delta >= 0 else None
    return None


def load_queue_durations(path):
    """{entry_id: duration_seconds|None} plus warnings. Raises ValueError on a malformed file."""
    container = _load_json(path)
    durations, warnings = {}, []
    for entry in queue_entries(container):
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            continue
        eid = entry["id"]
        if eid in durations:
            warnings.append(f"queue entry id {eid!r} appears twice; first duration kept")
            continue
        durations[eid] = queue_entry_duration_seconds(entry)
    return durations, warnings


def resolve_queue_duration(row, durations, warnings):
    """Duration for one series row from queue_id / queue_pattern, or None (+warning if ambiguous)."""
    qid = row.get("queue_id")
    if isinstance(qid, str) and qid:
        if qid in durations:
            return durations[qid]
        warnings.append(f"step {row.get('step')}: queue_id {qid!r} not in the queue file")
        return None
    pattern = row.get("queue_pattern")
    if isinstance(pattern, str) and pattern:
        matches = sorted(eid for eid in durations if pattern in eid)
        if len(matches) == 1:
            return durations[matches[0]]
        if not matches:
            warnings.append(f"step {row.get('step')}: queue_pattern {pattern!r} matches no queue entry")
        else:
            warnings.append(f"step {row.get('step')}: queue_pattern {pattern!r} matches {matches}; "
                            "duration left unresolved (ambiguous)")
    return None


# --------------------------------------------------------------------------- retention reports

class RetentionPool:
    """--retention files (explicit loads are errors) plus on-demand pointer loads."""

    def __init__(self):
        self.by_exact = {}
        self.by_basename = {}
        self.errors = []

    def add(self, path, *, explicit):
        try:
            report = _load_json(path)
        except (Exception, SystemExit) as e:
            msg = f"{path}: {_error_str(e)}"
            if explicit:
                raise
            self.errors.append(msg)
            return None
        if not isinstance(report, dict) or not isinstance(report.get("arms"), dict):
            msg = f"{path}: not a retention_curves report (no 'arms' object)"
            if explicit:
                raise ValueError(msg)
            self.errors.append(msg)
            return None
        self.by_exact[str(path)] = (str(path), report)
        self.by_basename.setdefault(Path(str(path)).name, (str(path), report))
        return report

    def resolve_pointer(self, pointer):
        """(path, report) for a series pointer, or (None, reason)."""
        if pointer in self.by_exact:
            return self.by_exact[pointer]
        base = Path(str(pointer)).name
        if base in self.by_basename:
            return self.by_basename[base]
        if Path(str(pointer)).is_file():
            report = self.add(pointer, explicit=False)
            if report is not None:
                return self.by_exact[str(pointer)]
            return None, f"pointer {pointer!r} could not be loaded"
        return None, f"pointer {pointer!r} matches no --retention file and is not a readable path"


def merge_arm_entry(dst, src):
    out = dict(dst or {})
    for k, v in (src or {}).items():
        if k == "languages" and isinstance(v, dict) and isinstance(out.get("languages"), dict):
            merged = dict(out["languages"])
            for lang, entry in v.items():
                if isinstance(entry, dict) and isinstance(merged.get(lang), dict):
                    le = dict(merged[lang])
                    le.update(entry)
                    merged[lang] = le
                else:
                    merged[lang] = entry
            out["languages"] = merged
        else:
            out[k] = v
    return out


def merge_reports(reports):
    """Merge several retention reports (panels of one checkpoint) into one view."""
    arms, calibrated, gates = {}, [], []
    for rep in reports:
        for name, entry in (rep.get("arms") or {}).items():
            arms[name] = merge_arm_entry(arms.get(name), entry)
        cal = rep.get("calibrated_languages")
        if not cal and isinstance(rep.get("parent"), dict):
            cal = rep["parent"].get("calibrated_languages")
        for lang in cal or []:
            if str(lang) not in calibrated:
                calibrated.append(str(lang))
        if isinstance(rep.get("gates"), list):
            gates.extend(rep["gates"])
    return {"arms": arms, "calibrated_languages": sorted(calibrated), "gates": gates}


def arms_for_evaluation(merged, arm, retention_arm):
    """Arms mapping for evaluate_gates: the matched entry under its own name and the series arm."""
    arms = dict(merged.get("arms") or {})
    if retention_arm and retention_arm in arms and arm not in arms:
        arms[arm] = arms[retention_arm]
    elif retention_arm and retention_arm in arms and arm != retention_arm:
        arms[arm] = arms[retention_arm]
    return arms


def row_pointers(row):
    for field in ("retention", "retention_file", "retention_path"):
        v = row.get(field)
        if v is None:
            continue
        if isinstance(v, str) and v:
            return [v]
        if isinstance(v, list) and v and all(isinstance(x, str) and x for x in v):
            return list(v)
        return None  # present but malformed
    return None


def evaluate_checkpoint(row, *, arm, gates_spec, pool, step_map, single_report, rc, errors):
    """Gate verdicts for one checkpoint. Returns (gates_dict, details, sources, calibrated)."""
    sources = []
    reports = []
    calibrated = []
    pointers = row_pointers(row)
    if pointers is None and any(row.get(f) is not None for f in ("retention", "retention_file", "retention_path")):
        errors.append(f"step {row.get('step')}: retention pointer is neither a string nor a list of strings")
        pointers = []
    if pointers:
        for ptr in pointers:
            got = pool.resolve_pointer(ptr)
            if got[0] is None:
                errors.append(f"step {row.get('step')}: {got[1]}")
            else:
                reports.append(got[1])
                sources.append(got[0])
    elif row.get("step") in step_map:
        for path in step_map[row["step"]]:
            got = pool.resolve_pointer(path)
            if got[0] is None:
                errors.append(f"step {row.get('step')}: --retention-step file {path!r}: {got[1]}")
            else:
                reports.append(got[1])
                sources.append(got[0])
    elif single_report is not None:
        reports.append(single_report)
        sources.append("single --retention file")

    retention_arm = row.get("retention_arm") or arm
    if reports:
        merged = merge_reports(reports)
        calibrated = merged["calibrated_languages"]
        arms_map = arms_for_evaluation(merged, arm, retention_arm if retention_arm != arm else None)
        if gates_spec is not None:
            details = rc.evaluate_gates(gates_spec, arms_map, calibrated)
        elif merged.get("gates"):
            details = [g for g in merged["gates"]
                       if isinstance(g, dict) and (g.get("arm") in (arm, retention_arm) or g.get("arm") is None)]
            if not details:
                details = list(merged["gates"])
        else:
            details = None
    elif isinstance(row.get("arms"), dict):
        calibrated = [str(x) for x in row.get("calibrated_languages") or []]
        arms_map = arms_for_evaluation({"arms": row["arms"]}, arm,
                                       retention_arm if retention_arm != arm else None)
        sources.append("inline arms")
        if gates_spec is not None:
            details = rc.evaluate_gates(gates_spec, arms_map, calibrated)
        else:
            details = None
    elif isinstance(row.get("gates"), dict):
        details = None
        sources.append("inline gates")
        gates = {}
        for gid in sorted(row["gates"], key=str):
            verdict = row["gates"][gid]
            if verdict not in VERDICTS:
                raise ValueError(f"step {row.get('step')}: inline gate {gid!r} verdict {verdict!r} "
                                 f"not one of {VERDICTS}")
            gates[str(gid)] = verdict
        return gates, [{"id": str(g), "verdict": v} for g, v in sorted(gates.items())], sources, calibrated
    else:
        # No evidence for this checkpoint: evaluate the spec (if any) against
        # nothing -> every gate INCONCLUSIVE (fail-closed), or the synthetic gate.
        if gates_spec is not None:
            details = rc.evaluate_gates(gates_spec, {}, calibrated)
        else:
            details = None

    if details is None:
        return {"_no_gates_evaluated": "INCONCLUSIVE"}, [], sources, calibrated
    gates = {}
    for d in details:
        if isinstance(d, dict) and d.get("id") is not None:
            verdict = d.get("verdict")
            gates[str(d["id"])] = verdict if verdict in VERDICTS else "INCONCLUSIVE"
    if not gates:
        gates = {"_no_gates_evaluated": "INCONCLUSIVE"}
    return gates, details, sources, calibrated


# --------------------------------------------------------------------------- milestones

def _spec_list(value):
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return value
    return [value]


def acquisition_gate_ids(gates, details, arm, gates_spec=None):
    """Gate ids of this arm's ACQUISITION gates present in ``gates``.

    Rule (documented in the module docstring): verdict ``kind`` first
    (retention_curves.evaluate_gates verdicts carry kind/arm/language),
    then the ``acquisition:<arm>:`` id prefix, then expansion of the
    gates-spec ``acquisition`` list. Restricted to this arm throughout.
    """
    ids = set()
    for d in details or []:
        if not isinstance(d, dict) or d.get("id") is None:
            continue
        gid = str(d["id"])
        if d.get("kind") == "acquisition" and (d.get("arm") is None or str(d.get("arm")) == str(arm)):
            ids.add(gid)
    for gid in gates:
        parts = str(gid).split(":")
        if len(parts) >= 3 and parts[0] == "acquisition" and parts[1] == str(arm):
            ids.add(str(gid))
    if isinstance(gates_spec, dict):
        for entry in _spec_list(gates_spec.get("acquisition")):
            if isinstance(entry, dict) and str(entry.get("arm")) == str(arm) and entry.get("language"):
                base = f"acquisition:{arm}:{entry.get('language')}"
                for gid in gates:
                    if str(gid) == base or str(gid).startswith(base + "#"):
                        ids.add(str(gid))
    return sorted(g for g in ids if g in gates)


def _milestone_object(c, *, extra=None):
    obj = {
        "step": c["step"], "checkpoint": c["checkpoint"],
        "cumulative_gpu_seconds": c["cumulative_gpu_seconds"],
        "cumulative_eval_gpu_seconds": c["cumulative_eval_gpu_seconds"],
        "unique_donor_minutes": c["unique_donor_minutes"],
        "unique_donor_rows": c["unique_donor_rows"],
        "donor_passes": c["donor_passes"],
        "exposure_rows": c["exposure_rows"],
        "budget_minutes": c["budget_minutes"], "strategy": c["strategy"],
    }
    if extra:
        obj.update(extra)
    return obj


def _promotion_window(checkpoints, first_index):
    """Contiguous promotion-passing run containing checkpoints[first_index]."""
    if first_index is None:
        return None
    lo = first_index
    while lo > 0 and checkpoints[lo - 1].get("is_promotion_pass"):
        lo -= 1
    hi = first_index
    while hi + 1 < len(checkpoints) and checkpoints[hi + 1].get("is_promotion_pass"):
        hi += 1
    window = checkpoints[lo:hi + 1]
    first_c, last_c = window[0], window[-1]
    if first_c["cumulative_gpu_seconds"] is not None and last_c["cumulative_gpu_seconds"] is not None:
        span_gpu = _round6(last_c["cumulative_gpu_seconds"] - first_c["cumulative_gpu_seconds"])
    elif all(c["gpu_seconds"] is not None for c in window[1:]):
        span_gpu = _round6(sum(c["gpu_seconds"] for c in window[1:]))
    else:
        span_gpu = None
    return {
        "steps": [c["step"] for c in window],
        "checkpoints": [c["checkpoint"] for c in window],
        "n_checkpoints": len(window),
        "width_steps": last_c["step"] - first_c["step"],
        "width_gpu_seconds": span_gpu,
        "width_seconds": span_gpu,
    }


# --------------------------------------------------------------------------- cost assembly

def build_cost_report(*, rows, arm, gates_spec, pool, step_map, single_report, queue_durations, rc):
    errors = list(pool.errors) if pool is not None else []
    warnings = []
    increments, inc_warnings = incremental_gpu_seconds(rows)
    warnings.extend(inc_warnings)
    if queue_durations is not None:
        for i, r in enumerate(rows):
            value, source = increments[i]
            if value is None:
                dur = resolve_queue_duration(r, queue_durations, warnings)
                if dur is not None:
                    increments[i] = (dur, "queue")

    checkpoints = []
    cumulative = 0.0
    cumulative_known = True
    cumulative_eval = 0.0
    cumulative_eval_known = True
    for i, row in enumerate(rows):
        gates, details, sources, calibrated = evaluate_checkpoint(
            row, arm=arm, gates_spec=gates_spec, pool=pool, step_map=step_map,
            single_report=single_report, rc=rc, errors=errors)
        gpu_seconds, gpu_source = increments[i]
        if gpu_seconds is None:
            cumulative_known = False
            cum_value = None
        elif cumulative_known:
            cumulative += float(gpu_seconds)
            cum_value = _round6(cumulative)
        else:
            cum_value = None
        eval_seconds = _num(row.get("eval_gpu_s"))
        if eval_seconds is None:
            cumulative_eval_known = False
            cum_eval_value = None
        elif cumulative_eval_known:
            cumulative_eval += float(eval_seconds)
            cum_eval_value = _round6(cumulative_eval)
        else:
            cum_eval_value = None
        all_pass = bool(gates) and all(v == "PASS" for v in gates.values())
        # --- physical cost vector passthrough (no currency conversion)
        exposure_rows = _num(row.get("exposure_rows"))
        unique_rows = _num(row.get("unique_donor_rows"))
        donor_passes = (_round6(exposure_rows / unique_rows)
                        if exposure_rows is not None and unique_rows else None)
        # --- two milestones per checkpoint
        # acquisition identification follows the EFFECTIVE arm (retention_arm
        # when the series arm differs from the name inside the report);
        # identifying against the series arm alone misses every gate.
        effective_arm = str(row.get("retention_arm") or arm)
        acq_ids = acquisition_gate_ids(gates, details, effective_arm, gates_spec)
        acquisition_gates = {g: gates[g] for g in acq_ids}
        inconclusive_ids = sorted(g for g, v in gates.items() if v == "INCONCLUSIVE")
        fail_ids = sorted(g for g, v in gates.items() if v == "FAIL")
        acq_all_pass = bool(acq_ids) and all(v == "PASS" for v in acquisition_gates.values())
        # Neon final-forms fix: an INCONCLUSIVE from a MISSING evaluation
        # (arm/report/cell absent, no threshold) is not a CI straddle on a
        # screening panel. retention_curves details carry the observed
        # values: an evaluated gate has a detail with measured observed
        # values; a missing-input gate has none. Only evaluated straddles
        # may qualify a screening candidate.
        details_by_id = {str(d.get("id")): d for d in (details or [])
                         if isinstance(d, dict) and d.get("id") is not None}
        def _evaluated(gid):
            d = details_by_id.get(gid)
            if d is None:
                return False
            observed = d.get("observed") or {}
            if not any(v is not None for v in observed.values()):
                return False
            return "no threshold" not in str(d.get("detail") or "")
        inconclusive_evaluated = [g for g in inconclusive_ids if _evaluated(g)]
        inconclusive_missing = [g for g in inconclusive_ids if not _evaluated(g)]
        is_candidate = bool(acq_all_pass and not fail_ids and not inconclusive_missing)
        screening_tag = ("underpowered_screening_panel"
                         if is_candidate and inconclusive_evaluated else None)
        checkpoints.append({
            "step": row["step"],
            "checkpoint": row.get("checkpoint"),
            "unique_donor_minutes": _num(row.get("unique_donor_minutes")),
            "unique_donor_rows": unique_rows,
            "donor_passes": donor_passes,
            "exposure_rows": exposure_rows,
            "gpu_seconds": _round6(gpu_seconds),
            "gpu_seconds_source": gpu_source if gpu_seconds is not None else "unresolved",
            "cumulative_gpu_seconds": cum_value,
            "eval_gpu_s": _round6(eval_seconds),
            "cumulative_eval_gpu_seconds": cum_eval_value,
            "budget_minutes": _num(row.get("budget_minutes")),
            "strategy": row.get("strategy") if isinstance(row.get("strategy"), str) else None,
            "gates": {k: gates[k] for k in sorted(gates)},
            "gate_details": details,
            "all_pass": all_pass,
            "is_promotion_pass": all_pass,
            "is_candidate": is_candidate,
            "screening_tag": screening_tag,
            "acquisition_gates": acquisition_gates,
            "inconclusive_gates": inconclusive_ids,
            "inconclusive_evaluated_gates": inconclusive_evaluated,
            "inconclusive_missing_evaluation_gates": inconclusive_missing,
            "fail_gates": fail_ids,
            "calibrated_languages": calibrated,
            "retention_sources": sources,
        })

    marginal = []
    for prev, cur in zip(checkpoints, checkpoints[1:]):
        marginal.append({
            "from_step": prev["step"],
            "to_step": cur["step"],
            "delta_unique_donor_minutes": (
                _round6(cur["unique_donor_minutes"] - prev["unique_donor_minutes"])
                if prev["unique_donor_minutes"] is not None and cur["unique_donor_minutes"] is not None else None),
            "delta_exposure_rows": (
                _round6(cur["exposure_rows"] - prev["exposure_rows"])
                if prev["exposure_rows"] is not None and cur["exposure_rows"] is not None else None),
            "delta_unique_donor_rows": (
                _round6(cur["unique_donor_rows"] - prev["unique_donor_rows"])
                if prev["unique_donor_rows"] is not None and cur["unique_donor_rows"] is not None else None),
            "gpu_seconds": cur["gpu_seconds"],
            "eval_gpu_s": cur["eval_gpu_s"],
        })

    def blocking(c):
        return sorted(g for g, v in c["gates"].items() if v != "PASS")

    # --- promotion milestone (strict; first_pass is its alias)
    first_index = next((i for i, c in enumerate(checkpoints) if c["is_promotion_pass"]), None)
    first = checkpoints[first_index] if first_index is not None else None
    if first is not None:
        first_pass = _milestone_object(first)
        reason = (f"step {first['step']} is the earliest checkpoint at which every gate passes "
                  f"({len(first['gates'])} gates, zero INCONCLUSIVE)")
    else:
        first_pass = None
        if not checkpoints:
            reason = "no checkpoints in the series"
        else:
            best = min(checkpoints, key=lambda c: (len(blocking(c)), c["step"]))
            reason = (f"no checkpoint passed all gates simultaneously; closest is step {best['step']} "
                      f"blocked by {blocking(best)}")
    promotion_reason = reason

    # --- candidate milestone (screening knee; explicitly NOT a pass)
    cand = next((c for c in checkpoints if c["is_candidate"]), None)
    if cand is not None:
        cand_extra = {"screening_tag": cand["screening_tag"],
                      "inconclusive_gates": cand["inconclusive_gates"],
                      "acquisition_gates": cand["acquisition_gates"],
                      "is_promotion_pass": cand["is_promotion_pass"]}
        first_candidate = _milestone_object(cand, extra=cand_extra)
        if cand["inconclusive_gates"]:
            candidate_reason = (
                f"step {cand['step']} is the earliest screening candidate (all acquisition gates PASS, "
                f"no FAIL anywhere) but is NOT a promotion pass: INCONCLUSIVE gates "
                f"{cand['inconclusive_gates']} tagged underpowered_screening_panel")
        else:
            candidate_reason = (
                f"step {cand['step']} is the earliest screening candidate (all acquisition gates PASS, "
                f"no FAIL, no INCONCLUSIVE); candidacy is not itself a promotion pass")
    else:
        first_candidate = None
        if not checkpoints:
            candidate_reason = "no checkpoints in the series"
        elif not any(c["acquisition_gates"] for c in checkpoints):
            candidate_reason = ("no acquisition gates were identified for this arm at any checkpoint "
                                "(no acquisition verdicts in reports/spec/inline gates); "
                                "no screening candidate can be formed")
        else:
            acq_passing = [c for c in checkpoints
                           if c["acquisition_gates"]
                           and all(v == "PASS" for v in c["acquisition_gates"].values())]
            if acq_passing:
                c0 = acq_passing[0]
                if c0["inconclusive_missing_evaluation_gates"]:
                    candidate_reason = (
                        f"no screening candidate: step {c0['step']} passes all acquisition gates but "
                        f"gates {c0['inconclusive_missing_evaluation_gates']} were never evaluated "
                        f"(missing report/cell/threshold) -- missing evaluation is not a "
                        f"screening-panel straddle and qualifies nothing")
                else:
                    candidate_reason = (
                        f"no screening candidate: step {c0['step']} passes all acquisition gates but is "
                        f"blocked by FAIL gates {c0['fail_gates']}")
            else:
                def acq_blocking(c):
                    return sorted(g for g, v in c["acquisition_gates"].items() if v != "PASS")
                best = min((c for c in checkpoints if c["acquisition_gates"]),
                           key=lambda c: (len(acq_blocking(c)), c["step"]))
                candidate_reason = (
                    f"no screening candidate: acquisition gates never all PASS; closest is step "
                    f"{best['step']} blocked by {acq_blocking(best)}")

    window = _promotion_window(checkpoints, first_index)
    window_reason = (f"contiguous promotion-passing run containing step {first['step']}"
                     if window else "no promotion pass; no pass window")

    cost_to_first = None
    if first_pass is not None:
        cost_to_first = dict(first_pass)
        cost_to_first["cumulative_gpu_hours"] = (
            _round6(first_pass["cumulative_gpu_seconds"] / 3600.0)
            if first_pass["cumulative_gpu_seconds"] is not None else None)

    return {
        "schema": SCHEMA,
        "arm": arm,
        "checkpoints": checkpoints,
        "marginal": marginal,
        # promotion milestone; first_pass kept as documented alias
        "first_promotion_pass": first_pass,
        "first_promotion_pass_step": first["step"] if first else None,
        "first_promotion_pass_reason": promotion_reason,
        "first_pass": first_pass,
        "first_pass_reason": promotion_reason,
        # screening candidate milestone (NOT a pass)
        "first_candidate": first_candidate,
        "first_candidate_step": cand["step"] if cand else None,
        "first_candidate_reason": candidate_reason,
        "promotion_pass_window": window,
        "promotion_pass_window_reason": window_reason,
        "cost_to_first_pass": cost_to_first,
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
    }, errors


def render_markdown(report):
    lines = ["# Acquisition cost — first checkpoint passing all gates", "",
             f"Arm: `{report.get('arm')}`", "",
             f"First pass: {report.get('first_pass_reason')}", "",
             f"Candidate (screening knee, NOT a pass): {report.get('first_candidate_reason')}", ""]
    window = report.get("promotion_pass_window")
    if window:
        lines.append(f"Promotion pass window: steps {window.get('steps')} "
                     f"(width {window.get('width_steps')} steps, {window.get('width_gpu_seconds')} gpu s)")
        lines.append("")
    lines += ["| step | checkpoint | unique donor min | exposure rows | gpu s (step) | "
              "cumulative gpu s | all pass | gates |",
              "|---:|---|---:|---:|---:|---:|---|---|"]
    for c in report.get("checkpoints") or []:
        gate_summary = ", ".join(f"{k}:{v}" for k, v in sorted((c.get("gates") or {}).items())) or "—"
        gate_summary = gate_summary.replace("|", "\\|")
        pass_word = "YES" if c.get("all_pass") else "no"
        lines.append(
            f"| {c.get('step')} | {c.get('checkpoint')} | {c.get('unique_donor_minutes')} | "
            f"{c.get('exposure_rows')} | {c.get('gpu_seconds')} | {c.get('cumulative_gpu_seconds')} | "
            f"{pass_word} | {gate_summary} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI

def _parse_retention_steps(specs):
    out = {}
    for s in specs or []:
        if "=" not in s:
            raise ValueError(f"--retention-step {s!r} is not STEP=FILE")
        step_s, path = s.split("=", 1)
        try:
            step = int(step_s)
        except ValueError:
            raise ValueError(f"--retention-step {s!r}: step is not an int") from None
        if step < 0 or not path:
            raise ValueError(f"--retention-step {s!r} is not STEP=FILE with step >= 0")
        out.setdefault(step, []).append(path)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Cost curves and first all-gates-passing checkpoint for one arm's series. "
                    "Gates are evaluated by retention_curves.evaluate_gates; see the module docstring.")
    parser.add_argument("--series", required=True, help="series JSONL (see module docstring schema)")
    parser.add_argument("--retention", action="append", default=[],
                        help="retention_curves report JSON (repeatable; matched by series pointers)")
    parser.add_argument("--retention-step", action="append", default=[],
                        help="STEP=FILE mapping (repeatable; several files per step merge in order)")
    parser.add_argument("--gates", default=None, help="retention_curves gates spec JSON (optional)")
    parser.add_argument("--queue", default=None,
                        help="standalone queue JSON for realised entry durations (optional, best-effort)")
    parser.add_argument("--arm", default=None, help="series arm to select (default: the file's single arm)")
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--md", default=None, help="also write a Markdown table to this path")
    args = parser.parse_args(argv)

    try:
        rc = load_retention_curves_module()
        rows, _ = load_series(args.series)
        arm, rows = filter_series(rows, args.arm)
        step_map = _parse_retention_steps(args.retention_step)
        gates_spec = None
        if args.gates:
            gates_spec = _load_json(args.gates)
            if not isinstance(gates_spec, dict):
                raise ValueError(f"{args.gates}: gates spec is not a JSON object")
        pool = RetentionPool()
        # --retention-step files must exist (named explicitly on the CLI);
        # bare --retention files are additionally the pointer pool.
        for step in sorted(step_map):
            for path in step_map[step]:
                if not Path(path).is_file():
                    raise ValueError(f"--retention-step file {path!r} does not exist")
                pool.add(path, explicit=True)
        single_report = None
        if args.retention:
            for path in args.retention:
                report = pool.add(path, explicit=True)
                if len(args.retention) == 1:
                    single_report = report
        queue_durations = None
        if args.queue:
            queue_durations, qwarnings = load_queue_durations(args.queue)
            # warnings are re-emitted inside the report build via its own list
            _ = qwarnings
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {_error_str(e)}", file=sys.stderr)
        return 2

    report, errors = build_cost_report(
        rows=rows, arm=arm, gates_spec=gates_spec, pool=pool, step_map=step_map,
        single_report=single_report, queue_durations=queue_durations, rc=rc)
    if args.queue and qwarnings:
        report["warnings"] = sorted(set(report.get("warnings") or []) | set(qwarnings))
    report["inputs"] = {
        "series": str(args.series),
        "retention_files": [str(p) for p in args.retention],
        "retention_steps": {str(k): v for k, v in sorted(step_map.items())},
        "gates": str(args.gates) if args.gates else None,
        "queue": str(args.queue) if args.queue else None,
        "queue_note": ("durations from entry started_at/finished_at" if args.queue else
                       "no --queue given; gpu_seconds come from --series only"),
    }
    _write_text(args.out, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    if args.md:
        _write_text(args.md, render_markdown(report))
    for w in report.get("warnings") or []:
        print(f"warning: {w}", file=sys.stderr)
    for e in report.get("errors") or []:
        print(f"error-recorded: {e}", file=sys.stderr)
    print(f"first_pass: {report['first_pass_reason']}")
    print(f"wrote {args.out}")
    if errors:
        return 4
    return 0 if report["first_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

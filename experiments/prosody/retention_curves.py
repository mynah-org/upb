#!/usr/bin/env python3
"""Retention / acquisition tables from recognition readouts, with pre-registered gates.

Consolidates the hand-made B1 / Gate-0 readouts (docs/SUPERVISED_TRACK.md sections 11, 14.1 and 22.4):
one report over a parent (baseline) recognition readout and any number of arm readouts, in the campaign
``score_recognition.py`` format (``items`` with language/filename/seed/edits/ref_len/hit_max_frames,
``by_condition_language``, ``real_speech_floor``), plus optional Kabyle-style probe cell files.

    python3 experiments/prosody/retention_curves.py OUT.json \
        --parent W2=path/to/recognition.json \
        --arms FR500=path/to/recognition.json --arms CTRL500=path/to/recognition.json \
        [--probe kab=path/to/probe.json ...] [--gates gates.json] [--md OUT.md] \
        [--boot 10000] [--condition COND] [--calibrated-floor-max 0.40]

What is reported, per arm and language:

- corpus PER of the arm (and of the parent): total edits / total reference length over the arm's items
  (``--condition`` filtered when given), cap count and cap rate;
- the paired delta against the parent (candidate - parent; positive = worse), mean change, 95% interval
  and sign-test p over sentences, from ``stit.paired.compare`` through
  ``experiments/nc1/paired_recognition.py`` (``items_of`` + ``pair``), imported by file path with
  importlib -- the paired mathematics is NOT reimplemented here. The same entry carries the paired
  frame-cap counts and the items present on one side only (counted and listed);
- a calibrated-language aggregate: the languages whose ``real_speech_floor`` per in the PARENT readout
  is <= ``--calibrated-floor-max`` (default 0.40; read from the file, never a hardcoded list, and the
  floor value may be a ``{"per": x}`` dict or a bare number). The aggregate is ``pair()`` itself run on
  the items restricted to those languages (units = language + sentence), so its interval is a genuine
  paired interval, not an average of per-language intervals. A descriptive macro point (unweighted mean
  of the per-language paired mean changes and corpus PERs over the calibrated languages) is reported
  beside it, without a fabricated interval.

Gates (``--gates FILE``; all thresholds come from the file, nothing is defaulted). Every gate is emitted
with an explicit PASS / FAIL / INCONCLUSIVE verdict, fail-closed: missing arm, language, paired items or
interval is INCONCLUSIVE, never a silent pass. Shapes (a single object is accepted wherever a list is):

    {
      "acquisition": [{"arm": "FR500", "language": "fr",
                       "point_max": -0.18, "ci_upper_max": -0.15}],
      "retention_macro": [{"arm": "FR500", "point_max": 0.008, "ci_upper_max": 0.015}],
      "retention_per_language": [{"arm": "FR500", "languages": ["cs", "en"],
                                  "point_max": 0.025, "ci_lower_max": 0.010}],
      "cap": [{"arm": "FR500", "language": "fr", "count_delta_max": 1},
              {"arm": "FR500", "scope": "calibrated", "count_delta_max": 2}]
    }

(The numbers above are the section 22.4 example, shown to fix the field meanings; they are not defaults.)
Meanings, delta = arm - parent on the paired items:

- acquisition (per arm + language): PASS iff point <= point_max (when set) and the 95% interval upper
  <= ci_upper_max (when set). FAIL iff the point breaches point_max, or the whole interval lies above
  ci_upper_max. An interval straddling ci_upper_max is INCONCLUSIVE.
- retention_macro (per arm, over the calibrated aggregate): the same two bounds on the aggregate point
  and interval upper.
- retention_per_language (per arm + language; languages default to the calibrated set): PASS iff
  point <= point_max (when set) and interval lower <= ci_lower_max (when set) -- sized to small panels,
  where no per-language interval upper bound is decidable. FAIL iff the point breaches point_max or the
  interval lower exceeds ci_lower_max. ``significant_degradation_flag`` records interval lower >
  ci_lower_flag_gt (default 0.0) on every verdict, PASS included.
- cap (per arm + language, or scope "calibrated" / "ALL"): the paired cap-count delta (arm minus parent
  over the paired items, denominator = paired items for the rate delta). FAIL iff a set bound is
  exceeded; INCONCLUSIVE when there are no paired items or no bound is set.

Alias keys are accepted for the thresholds (``delta_upper_bound_max`` / ``macro_ci_upper_max`` /
``per_language_point_max`` / ``per_language_ci_lower_max`` / ``delta_max`` for the cap count) and are
echoed canonically in each verdict's ``thresholds``. Unknown top-level keys (other than ``note`` /
``description``) yield one INCONCLUSIVE verdict rather than being silently ignored.

Probes: a probe JSON has a ``cells`` dict keyed like ``"MODEL|q|k|q|*|all"`` (model | pair | phone |
position | novelty, the pair itself containing a pipe) mapping to ``rate_judged_marked``, ``ci95`` and
``n_tokens`` (the full kab-probe fields model/pair/phone/member/position/novelty/calibration are used
when present; the member -- marked/plain -- is inferred from the phone against the pair otherwise).
The report carries the flat cells sorted by key and the paired table grouped by (model, pair, position,
novelty): marked-member cell as recall, plain-member cell as false alarm (for q|k: q recall + k FA),
either side ``null`` when absent. Cells without ``rate_judged_marked`` (unvalidated calibration) keep
``rate_not_for_conclusions`` separate and never enter the recall/FA rates.

Exit codes: 3 = STIT (stit.paired.compare) or paired_recognition.py unavailable (clear error, nothing
written); 4 = report written but a parent/arm/probe/gates input was unreadable or incomplete (including
a language with no paired item, as in paired_recognition.py) -- a missing arm file is recorded as an
error entry, never a traceback; 1 = report written, inputs complete, but a gate is FAIL or
INCONCLUSIVE; 0 = report written and every gate PASS (or no gates file). 2 = usage error.

Ordering is deterministic everywhere (names and languages sorted, JSON written with sorted keys).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path

SCHEMA = "upb-retention-curves/1"
DEFAULT_BOOT = 10000            # mirror experiments/nc1/paired_recognition.py
DEFAULT_CALIBRATED_FLOOR_MAX = 0.40

_HERE = Path(__file__).resolve()


# --------------------------------------------------------------------------- loading the reused core

def _paired_candidates():
    yield _HERE.parents[2] / "experiments" / "nc1" / "paired_recognition.py"
    yield _HERE.parents[1] / "nc1" / "paired_recognition.py"
    yield Path.cwd() / "experiments" / "nc1" / "paired_recognition.py"


def paired_recognition_path(explicit=None):
    """Path of experiments/nc1/paired_recognition.py (env UPB_PAIRED_RECOGNITION_PATH wins)."""
    import os
    if explicit:
        return Path(explicit)
    env = os.environ.get("UPB_PAIRED_RECOGNITION_PATH")
    if env:
        return Path(env)
    for cand in _paired_candidates():
        if cand.is_file():
            return cand
    raise RuntimeError(
        "paired_recognition.py not found (looked in: "
        + ", ".join(str(c) for c in _paired_candidates())
        + "); set UPB_PAIRED_RECOGNITION_PATH to experiments/nc1/paired_recognition.py")


_PAIRED_CACHE = None


def load_paired_module(path=None):
    """Import experiments/nc1/paired_recognition.py as a module via importlib from its file path."""
    global _PAIRED_CACHE
    if path is None and _PAIRED_CACHE is not None:
        return _PAIRED_CACHE
    p = paired_recognition_path(path)
    if not p.is_file():
        raise RuntimeError(f"paired_recognition.py not found at {p} "
                           "(set UPB_PAIRED_RECOGNITION_PATH)")
    spec = importlib.util.spec_from_file_location("upb_paired_recognition_retention", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot build an import spec for {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("items_of", "pair"):
        if not callable(getattr(mod, attr, None)):
            raise RuntimeError(f"{p}: paired_recognition module has no callable {attr}()")
    if path is None:
        _PAIRED_CACHE = mod
    return mod


def load_compare():
    """stit.paired.compare, resolved at call time.

    A stub already placed in sys.modules as ``stit.paired`` (tests) wins; otherwise the real STIT is
    imported. Raises a clear RuntimeError when neither is available.
    """
    mod = sys.modules.get("stit.paired")
    if mod is not None and callable(getattr(mod, "compare", None)):
        return mod.compare
    pkg = sys.modules.get("stit")
    paired_attr = getattr(pkg, "paired", None) if pkg is not None else None
    if paired_attr is not None and callable(getattr(paired_attr, "compare", None)):
        return paired_attr.compare
    try:
        imported = importlib.import_module("stit.paired")
    except Exception as e:
        raise RuntimeError(
            f"STIT is not importable (stit.paired.compare unavailable: {e}): "
            "set PYTHONPATH to the STIT src directory, or inject a stub stit.paired.compare "
            "in sys.modules before importing/calling this tool") from e
    compare = getattr(imported, "compare", None)
    if not callable(compare):
        raise RuntimeError("stit.paired is importable but has no callable compare()")
    return compare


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


def floor_per_value(v):
    """Real-speech-floor PER for one language: {"per": x} dict or bare number, else None."""
    if _is_number(v):
        return float(v)
    if isinstance(v, dict):
        return _num(v.get("per"))
    return None


def calibrated_languages_from_floor(floor, floor_max=DEFAULT_CALIBRATED_FLOOR_MAX):
    """Languages whose parent-readout floor per <= floor_max, sorted. Read from the file only."""
    if not isinstance(floor, dict):
        return []
    out = []
    for lang in sorted(floor, key=str):
        per = floor_per_value(floor[lang])
        if per is not None and per <= floor_max:
            out.append(str(lang))
    return out


def corpus_stats(items, condition=None):
    """Per-language corpus PER = sum(edits)/sum(ref_len), item count, cap count/rate.

    Items with a non-positive or missing ref_len contribute to the item/cap counts but not to the
    corpus sums (mirroring items_of, which gives them no per-item error). ``condition`` filters exactly
    as paired_recognition.items_of does (str comparison).
    """
    acc = {}
    for i in items or []:
        if condition is not None and str(i.get("condition")) != condition:
            continue
        lang = str(i.get("language"))
        a = acc.setdefault(lang, {"edits": 0, "ref_len": 0, "items": 0, "cap_count": 0})
        a["items"] += 1
        if i.get("hit_max_frames"):
            a["cap_count"] += 1
        ref = i.get("ref_len")
        if _is_number(ref) and float(ref) > 0:
            edits = i.get("edits")
            if not _is_number(edits):
                raise ValueError(f"item {i.get('filename')} ({lang}) has no numeric edits")
            a["edits"] += edits
            a["ref_len"] += ref
    out = {}
    for lang in sorted(acc):
        a = acc[lang]
        out[lang] = {
            "corpus_per": (a["edits"] / a["ref_len"]) if a["ref_len"] else None,
            "edits": a["edits"],
            "ref_len": a["ref_len"],
            "items": a["items"],
            "cap_count": a["cap_count"],
            "cap_rate": (a["cap_count"] / a["items"]) if a["items"] else None,
        }
    return out


def _ci95(v):
    if isinstance(v, (list, tuple)) and len(v) == 2 and _is_number(v[0]) and _is_number(v[1]):
        return [float(v[0]), float(v[1])]
    return None


def _paired_summary(entry, cand_items, base_items, languages=None):
    """Flatten one paired_recognition.pair() entry; list the one-sided items (not just their counts)."""
    per = entry.get("per") or {}
    at_cap = entry.get("at_cap") or {}
    scope = set(languages) if languages is not None else None

    def _only(mine, other):
        return sorted(list(k) for k in mine
                      if k not in other and (scope is None or k[0] in scope))

    only_c = _only(cand_items, base_items)
    only_b = _only(base_items, cand_items)
    return {
        "mean_change": per.get("mean_change"),
        "interval95": per.get("interval95"),
        "p_sign": per.get("p_sign"),
        "units": per.get("units"),
        "units_worse": per.get("units_worse"),
        "units_better": per.get("units_better"),
        "items_paired": entry.get("items_paired"),
        "items_with_error_on_both": entry.get("items_with_error_on_both"),
        "interval": entry.get("interval"),
        "per_candidate_mean": entry.get("per_candidate"),
        "per_baseline_mean": entry.get("per_baseline"),
        "at_cap_candidate": entry.get("at_cap_candidate"),
        "at_cap_baseline": entry.get("at_cap_baseline"),
        "at_cap_mean_change": at_cap.get("mean_change"),
        "at_cap_interval95": at_cap.get("interval95"),
        "at_cap_p_sign": at_cap.get("p_sign"),
        "at_cap_units_worse": at_cap.get("units_worse"),
        "at_cap_units_better": at_cap.get("units_better"),
        "only_candidate": entry.get("only_candidate", len(only_c)),
        "only_baseline": entry.get("only_baseline", len(only_b)),
        "only_candidate_items": only_c,
        "only_baseline_items": only_b,
        "recogniser_calibrated": entry.get("recogniser_calibrated"),
        "per_compare": per,
        "at_cap_compare": at_cap,
    }


def _extract_aggregate(subpair):
    """The pooled entry of a pair() result over a restricted item set: "ALL", else the sole language."""
    if not subpair:
        return None
    if "ALL" in subpair:
        return subpair["ALL"]
    langs = [k for k in subpair if k not in ("ALL", "ALL_CALIBRATED")]
    if len(langs) == 1:
        return subpair[langs[0]]
    return None


def _macro_calibrated(languages_report, calibrated):
    langs = [l for l in calibrated
             if languages_report.get(l, {}).get("paired", {}).get("mean_change") is not None]
    changes = [languages_report[l]["paired"]["mean_change"] for l in langs]
    corpus = [languages_report[l]["corpus_per"] for l in calibrated
              if l in languages_report and languages_report[l].get("corpus_per") is not None]
    return {
        "languages": langs,
        "n_languages": len(langs),
        "mean_paired_mean_change": (sum(changes) / len(changes)) if changes else None,
        "mean_corpus_per": (sum(corpus) / len(corpus)) if corpus else None,
    }


# --------------------------------------------------------------------------- probes

def parse_probe_key(key):
    """Parse "MODEL|q|k|q|*|all" -> model, pair "q|k", phone, position, novelty (member is in the cell)."""
    toks = str(key).split("|")
    if len(toks) >= 6:
        return {"model": "|".join(toks[:-5]), "pair": "|".join(toks[-5:-3]),
                "phone": toks[-3], "position": toks[-2], "novelty": toks[-1]}
    if len(toks) == 5:
        return {"model": toks[0], "pair": toks[1], "phone": toks[2],
                "position": toks[3], "novelty": toks[4]}
    return {"model": None, "pair": None, "phone": None, "position": None, "novelty": None}


def _infer_member(phone, pair):
    if not phone or not pair:
        return None
    parts = str(pair).split("|")
    if phone == parts[0]:
        return "marked"
    if len(parts) > 1 and phone == parts[1]:
        return "plain"
    return None


def extract_probe_cells(cells):
    """Flat sorted cell table + recall/false-alarm pairs grouped by (model, pair, position, novelty)."""
    flat = []
    groups = {}
    for key in sorted(cells, key=str):
        raw = cells[key]
        if not isinstance(raw, dict):
            flat.append({"key": str(key), "malformed": True})
            continue
        parsed = parse_probe_key(key)
        model = raw.get("model") or parsed["model"]
        pair = raw.get("pair") or parsed["pair"]
        phone = raw.get("phone") or parsed["phone"]
        position = raw.get("position") if raw.get("position") is not None else parsed["position"]
        novelty = raw.get("novelty") if raw.get("novelty") is not None else parsed["novelty"]
        member = raw.get("member") or _infer_member(phone, pair)
        rate = _num(raw.get("rate_judged_marked"))
        if rate is None:
            rate = _num(raw.get("rate"))
        cell = {
            "key": str(key),
            "model": model,
            "pair": pair,
            "phone": phone,
            "member": member,
            "position": position,
            "novelty": novelty,
            "rate_judged_marked": rate,
            "ci95": _ci95(raw.get("ci95")),
            "n_tokens": raw.get("n_tokens"),
            "calibration": raw.get("calibration"),
            "verdict": raw.get("verdict"),
            "rate_not_for_conclusions": _num(raw.get("rate_not_for_conclusions")),
        }
        flat.append(cell)
        gkey = (model, pair, position, novelty)
        g = groups.setdefault(gkey, {})
        if member in ("marked", "plain") and member not in g:
            g[member] = cell
        else:
            g.setdefault("other", []).append(cell)
    pairs = []
    for gkey in sorted(groups, key=lambda t: tuple("" if v is None else str(v) for v in t)):
        model, pair, position, novelty = gkey
        marked = groups[gkey].get("marked")
        plain = groups[gkey].get("plain")
        parts = str(pair).split("|") if pair else []
        pairs.append({
            "model": model,
            "pair": pair,
            "marked_phone": parts[0] if parts else None,
            "plain_phone": parts[1] if len(parts) > 1 else None,
            "position": position,
            "novelty": novelty,
            "recall": marked,
            "false_alarm": plain,
            "marked": marked,
            "plain": plain,
            "recall_rate": marked["rate_judged_marked"] if marked else None,
            "false_alarm_rate": plain["rate_judged_marked"] if plain else None,
            "recall_ci95": marked["ci95"] if marked else None,
            "false_alarm_ci95": plain["ci95"] if plain else None,
            "recall_n_tokens": marked["n_tokens"] if marked else None,
            "false_alarm_n_tokens": plain["n_tokens"] if plain else None,
            "recall_key": marked["key"] if marked else None,
            "false_alarm_key": plain["key"] if plain else None,
        })
    return {"cells": flat, "pairs": pairs}


def extract_probe_file(path):
    try:
        raw = _load_json(path)
        cells = raw.get("cells") if isinstance(raw, dict) else None
        if not isinstance(cells, dict):
            raise ValueError(f"{path}: probe JSON has no 'cells' dict")
        return {"status": "OK", "path": str(path), **extract_probe_cells(cells)}
    except (Exception, SystemExit) as e:
        return {"status": "ERROR", "path": str(path), "error": _error_str(e), "cells": [], "pairs": []}


# --------------------------------------------------------------------------- gates

def _as_list(v):
    if v is None:
        return []
    if isinstance(v, dict):
        return [v]
    if isinstance(v, list):
        return v
    return [v]


def _threshold(entry, *names):
    for n in names:
        if n in entry:
            return _num(entry.get(n))
    return None


def _gate_verdict(gid, kind, arm, language, verdict, detail, observed, thresholds, **extra):
    v = {"id": gid, "kind": kind, "arm": arm, "language": language, "verdict": verdict,
         "detail": detail, "observed": observed, "thresholds": thresholds}
    v.update(extra)
    return v


def _upper_bound_verdict(point, ci, point_max, ci_upper_max):
    """Shared acquisition / retention-macro logic on (point, interval)."""
    if point_max is None and ci_upper_max is None:
        return "INCONCLUSIVE", "no threshold set in the gates spec for this gate"
    if point is not None and point_max is not None and point > point_max:
        return "FAIL", f"point {point} > point_max {point_max}"
    if ci is not None and ci_upper_max is not None and ci[0] > ci_upper_max:
        return "FAIL", f"whole interval {ci} lies above ci_upper_max {ci_upper_max}"
    if point_max is not None and point is None:
        return "INCONCLUSIVE", "no paired point estimate (missing arm/language or no paired items)"
    if ci_upper_max is not None and ci is None:
        return "INCONCLUSIVE", "no paired interval (missing arm/language or no paired items)"
    if ci_upper_max is not None and ci is not None and ci[1] > ci_upper_max:
        return "INCONCLUSIVE", f"interval {ci} straddles ci_upper_max {ci_upper_max}"
    return "PASS", "point and interval-upper bound met"


def _paired_of(arms, arm, language):
    entry = arms.get(arm) if isinstance(arms, dict) else None
    if entry is None:
        return None, f"arm {arm!r} not in the report"
    if entry.get("status") != "OK":
        return None, f"arm {arm!r} unavailable: {entry.get('error') or entry.get('status')}"
    lang_entry = (entry.get("languages") or {}).get(language)
    if lang_entry is None:
        return None, f"language {language!r} not present for arm {arm!r}"
    paired = lang_entry.get("paired")
    if paired is None:
        return None, f"no paired entry for arm {arm!r} language {language!r}"
    return paired, ""


def _aggregate_of(arms, arm, scope):
    entry = arms.get(arm) if isinstance(arms, dict) else None
    if entry is None:
        return None, f"arm {arm!r} not in the report"
    if entry.get("status") != "OK":
        return None, f"arm {arm!r} unavailable: {entry.get('error') or entry.get('status')}"
    agg = entry.get("calibrated_aggregate") if scope == "calibrated" else entry.get("all")
    if agg is None:
        return None, f"no {scope} aggregate for arm {arm!r}"
    return agg, ""


def evaluate_gates(spec, arms, calibrated_languages):
    """Evaluate a gates spec (see module docstring) against the arms mapping of a report."""
    calib = list(calibrated_languages or [])
    if not isinstance(spec, dict):
        return [_gate_verdict("gates:malformed", "gates_spec", None, None, "INCONCLUSIVE",
                               "gates spec is not a JSON object", {}, {})]
    verdicts = []
    seen_ids = {}

    def gid(base):
        n = seen_ids.get(base, 0)
        seen_ids[base] = n + 1
        return base if n == 0 else f"{base}#{n + 1}"

    unknown = sorted(set(spec) - {"acquisition", "retention_macro", "retention_per_language",
                                  "cap", "note", "description"})
    if unknown:
        verdicts.append(_gate_verdict("gates:unknown_keys", "gates_spec", None, None, "INCONCLUSIVE",
                                      f"unknown top-level gates keys {unknown}", {"unknown_keys": unknown}, {}))

    for entry in _as_list(spec.get("acquisition")):
        if not isinstance(entry, dict):
            verdicts.append(_gate_verdict(gid("acquisition:malformed"), "acquisition", None, None,
                                          "INCONCLUSIVE", "acquisition entry is not an object", {}, {}))
            continue
        arm, lang = entry.get("arm"), entry.get("language") or entry.get("lang")
        point_max = _threshold(entry, "point_max")
        ci_upper_max = _threshold(entry, "ci_upper_max", "delta_upper_bound_max",
                                  "delta_ci_upper_max", "ci_upper_bound_max")
        thresholds = {"point_max": point_max, "ci_upper_max": ci_upper_max}
        paired, why = _paired_of(arms, arm, lang) if arm and lang else (None, "entry lacks arm/language")
        point = paired.get("mean_change") if paired else None
        ci = _ci95(paired.get("interval95")) if paired else None
        observed = {"mean_change": point, "interval95": ci,
                    "p_sign": paired.get("p_sign") if paired else None,
                    "items_paired": paired.get("items_paired") if paired else None}
        if paired is None:
            verdicts.append(_gate_verdict(gid(f"acquisition:{arm}:{lang}"), "acquisition", arm, lang,
                                          "INCONCLUSIVE", why, observed, thresholds))
        else:
            verdict, detail = _upper_bound_verdict(point, ci, point_max, ci_upper_max)
            verdicts.append(_gate_verdict(gid(f"acquisition:{arm}:{lang}"), "acquisition", arm, lang,
                                          verdict, detail, observed, thresholds))

    for entry in _as_list(spec.get("retention_macro")):
        if not isinstance(entry, dict):
            verdicts.append(_gate_verdict(gid("retention_macro:malformed"), "retention_macro", None, None,
                                          "INCONCLUSIVE", "retention_macro entry is not an object", {}, {}))
            continue
        arm = entry.get("arm")
        point_max = _threshold(entry, "point_max", "macro_point_max")
        ci_upper_max = _threshold(entry, "ci_upper_max", "macro_ci_upper_max", "delta_ci_upper_max")
        thresholds = {"point_max": point_max, "ci_upper_max": ci_upper_max}
        paired, why = _aggregate_of(arms, arm, "calibrated") if arm else (None, "entry lacks arm")
        point = paired.get("mean_change") if paired else None
        ci = _ci95(paired.get("interval95")) if paired else None
        observed = {"mean_change": point, "interval95": ci,
                    "p_sign": paired.get("p_sign") if paired else None,
                    "items_paired": paired.get("items_paired") if paired else None,
                    "languages": paired.get("languages") if paired else None}
        if paired is None:
            verdicts.append(_gate_verdict(gid(f"retention_macro:{arm}"), "retention_macro", arm, None,
                                          "INCONCLUSIVE", why, observed, thresholds))
        else:
            verdict, detail = _upper_bound_verdict(point, ci, point_max, ci_upper_max)
            verdicts.append(_gate_verdict(gid(f"retention_macro:{arm}"), "retention_macro", arm, None,
                                          verdict, detail, observed, thresholds))

    for entry in _as_list(spec.get("retention_per_language")):
        if not isinstance(entry, dict):
            verdicts.append(_gate_verdict(gid("retention_per_language:malformed"),
                                          "retention_per_language", None, None, "INCONCLUSIVE",
                                          "retention_per_language entry is not an object", {}, {}))
            continue
        arm = entry.get("arm")
        point_max = _threshold(entry, "point_max", "per_language_point_max")
        ci_lower_max = _threshold(entry, "ci_lower_max", "per_language_ci_lower_max",
                                  "ci_lower_bound_max")
        flag_gt = _threshold(entry, "ci_lower_flag_gt", "significant_degradation_ci_lower_gt")
        if flag_gt is None:
            flag_gt = 0.0
        thresholds = {"point_max": point_max, "ci_lower_max": ci_lower_max,
                      "ci_lower_flag_gt": flag_gt}
        langs = entry.get("languages")
        if langs is None and entry.get("language"):
            langs = [entry.get("language")]
        if langs is None:
            langs = list(calib)
        langs = sorted({str(l) for l in langs})
        if not langs:
            verdicts.append(_gate_verdict(gid(f"retention_per_language:{arm}"),
                                          "retention_per_language", arm, None, "INCONCLUSIVE",
                                          "no languages to evaluate (calibrated set is empty)", {},
                                          thresholds))
            continue
        for lang in langs:
            paired, why = _paired_of(arms, arm, lang) if arm else (None, "entry lacks arm")
            point = paired.get("mean_change") if paired else None
            ci = _ci95(paired.get("interval95")) if paired else None
            observed = {"mean_change": point, "interval95": ci,
                        "p_sign": paired.get("p_sign") if paired else None,
                        "items_paired": paired.get("items_paired") if paired else None}
            flag = bool(ci is not None and ci[0] > flag_gt)
            if paired is None:
                verdicts.append(_gate_verdict(
                    gid(f"retention_per_language:{arm}:{lang}"), "retention_per_language", arm, lang,
                    "INCONCLUSIVE", why, observed, thresholds, significant_degradation_flag=flag))
            elif point_max is None and ci_lower_max is None:
                verdicts.append(_gate_verdict(
                    gid(f"retention_per_language:{arm}:{lang}"), "retention_per_language", arm, lang,
                    "INCONCLUSIVE", "no threshold set in the gates spec for this gate", observed,
                    thresholds, significant_degradation_flag=flag))
            elif point is not None and point_max is not None and point > point_max:
                verdicts.append(_gate_verdict(
                    gid(f"retention_per_language:{arm}:{lang}"), "retention_per_language", arm, lang,
                    "FAIL", f"point {point} > point_max {point_max}", observed, thresholds,
                    significant_degradation_flag=flag))
            elif ci is not None and ci_lower_max is not None and ci[0] > ci_lower_max:
                verdicts.append(_gate_verdict(
                    gid(f"retention_per_language:{arm}:{lang}"), "retention_per_language", arm, lang,
                    "FAIL", f"interval lower {ci[0]} > ci_lower_max {ci_lower_max} "
                            "(significant degradation)", observed, thresholds,
                    significant_degradation_flag=flag))
            elif (point_max is not None and point is None) or (ci_lower_max is not None and ci is None):
                verdicts.append(_gate_verdict(
                    gid(f"retention_per_language:{arm}:{lang}"), "retention_per_language", arm, lang,
                    "INCONCLUSIVE", "missing paired point or interval", observed, thresholds,
                    significant_degradation_flag=flag))
            else:
                verdicts.append(_gate_verdict(
                    gid(f"retention_per_language:{arm}:{lang}"), "retention_per_language", arm, lang,
                    "PASS", "per-language point and CI-lower bounds met", observed, thresholds,
                    significant_degradation_flag=flag))

    for entry in _as_list(spec.get("cap")):
        if not isinstance(entry, dict):
            verdicts.append(_gate_verdict(gid("cap:malformed"), "cap", None, None, "INCONCLUSIVE",
                                          "cap entry is not an object", {}, {}))
            continue
        arm = entry.get("arm")
        lang = entry.get("language") or entry.get("lang")
        scope = entry.get("scope")
        count_max = _threshold(entry, "count_delta_max", "delta_max", "cap_delta_max",
                               "max_count_delta")
        rate_max = _threshold(entry, "rate_delta_max", "cap_rate_delta_max")
        thresholds = {"count_delta_max": count_max, "rate_delta_max": rate_max}
        label = lang or scope or "?"
        if lang:
            paired, why = _paired_of(arms, arm, lang) if arm else (None, "entry lacks arm")
        elif scope in ("calibrated", "ALL", "all"):
            paired, why = _aggregate_of(arms, arm, "calibrated" if scope == "calibrated" else "all") \
                if arm else (None, "entry lacks arm")
        else:
            paired, why = None, "cap entry lacks language and a scope of calibrated/ALL"
        cand = paired.get("at_cap_candidate") if paired else None
        base = paired.get("at_cap_baseline") if paired else None
        items_paired = paired.get("items_paired") if paired else None
        count_delta = (cand - base) if (_is_number(cand) and _is_number(base)) else None
        rate_delta = (count_delta / items_paired) if (count_delta is not None and items_paired) else None
        observed = {"at_cap_candidate": cand, "at_cap_baseline": base, "count_delta": count_delta,
                    "rate_delta": rate_delta, "items_paired": items_paired,
                    "only_candidate": paired.get("only_candidate") if paired else None,
                    "only_baseline": paired.get("only_baseline") if paired else None}
        base_id = gid(f"cap:{arm}:{label}")
        if paired is None:
            verdicts.append(_gate_verdict(base_id, "cap", arm, lang, "INCONCLUSIVE", why,
                                          observed, thresholds, scope=scope))
        elif count_max is None and rate_max is None:
            verdicts.append(_gate_verdict(base_id, "cap", arm, lang, "INCONCLUSIVE",
                                          "no threshold set in the gates spec for this gate",
                                          observed, thresholds, scope=scope))
        elif not items_paired:
            verdicts.append(_gate_verdict(base_id, "cap", arm, lang, "INCONCLUSIVE",
                                          "no paired items for the cap delta", observed, thresholds,
                                          scope=scope))
        elif count_delta is not None and count_max is not None and count_delta > count_max:
            verdicts.append(_gate_verdict(base_id, "cap", arm, lang, "FAIL",
                                          f"cap count delta {count_delta} > count_delta_max {count_max}",
                                          observed, thresholds, scope=scope))
        elif rate_delta is not None and rate_max is not None and rate_delta > rate_max:
            verdicts.append(_gate_verdict(base_id, "cap", arm, lang, "FAIL",
                                          f"cap rate delta {rate_delta} > rate_delta_max {rate_max}",
                                          observed, thresholds, scope=scope))
        else:
            verdicts.append(_gate_verdict(base_id, "cap", arm, lang, "PASS",
                                          "paired cap delta within bound", observed, thresholds,
                                          scope=scope))
    return verdicts


def _gates_summary(verdicts, evaluated):
    counts = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0}
    for v in verdicts:
        if v.get("verdict") in counts:
            counts[v["verdict"]] += 1
    if not evaluated:
        verdict = "NOT_EVALUATED"
    elif counts["FAIL"]:
        verdict = "FAIL"
    elif counts["INCONCLUSIVE"] or not verdicts:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS"
    return {"verdict": verdict, "counts": counts, "n_gates": len(verdicts)}


# --------------------------------------------------------------------------- report building

def build_report(parent_spec, arm_specs, *, probe_specs=(), gates_spec=None, gates_error=None,
                 condition=None, boot=DEFAULT_BOOT,
                 calibrated_floor_max=DEFAULT_CALIBRATED_FLOOR_MAX,
                 compare=None, paired_module=None):
    """Build the report dict. parent_spec/arm_specs/probe_specs are (name, path) pairs.

    Never raises for a missing/unreadable arm or probe file: the entry is recorded as ERROR.
    Raises RuntimeError only for the preconditions (paired_recognition.py / STIT unavailable).
    """
    paired = paired_module if paired_module is not None else load_paired_module()
    if compare is None:
        compare = load_compare()
    uncal = getattr(paired, "UNCALIBRATED", None)
    if isinstance(uncal, set):
        uncal.clear()   # items_of accumulates into this global; isolate successive reports

    errors = []
    parent_name, parent_path = parent_spec
    floor_map, calibrated, parent_corpus, parent_items = {}, [], {}, None
    parent_entry = {"name": parent_name, "path": str(parent_path)}
    try:
        parent_raw = _load_json(parent_path)
        parent_items = paired.items_of(str(parent_path), condition)
        parent_corpus = corpus_stats(parent_raw.get("items") or [], condition)
        floor_raw = parent_raw.get("real_speech_floor")
        if isinstance(floor_raw, dict):
            floor_map = {str(k): floor_per_value(floor_raw[k]) for k in sorted(floor_raw, key=str)}
        calibrated = calibrated_languages_from_floor(floor_raw, calibrated_floor_max)
        parent_entry.update({
            "status": "OK",
            "calibrated_languages": calibrated,
            "real_speech_floor": floor_map,
            "languages": {
                lang: {**parent_corpus.get(lang, {"corpus_per": None, "edits": 0, "ref_len": 0,
                                                  "items": 0, "cap_count": 0, "cap_rate": None}),
                       "real_speech_floor_per": floor_map.get(lang),
                       "calibrated": lang in calibrated}
                for lang in sorted(parent_corpus)},
        })
    except (Exception, SystemExit) as e:
        parent_entry.update({"status": "ERROR", "error": _error_str(e),
                             "calibrated_languages": [], "real_speech_floor": {}, "languages": {}})
        errors.append({"scope": "parent", "name": parent_name, "path": str(parent_path),
                       "error": _error_str(e)})
    calibrated_set = set(calibrated)

    arms_report = {}
    unusable = []
    seen_arms = set()
    for name, path in sorted(arm_specs, key=lambda s: str(s[0])):
        if name in seen_arms:
            arms_report[name] = {"status": "ERROR", "path": str(path),
                                 "error": f"arm {name!r} given twice"}
            errors.append({"scope": "arm", "name": name, "path": str(path),
                           "error": f"arm {name!r} given twice"})
            continue
        seen_arms.add(name)
        try:
            if parent_items is None:
                raise RuntimeError("parent readout unavailable (see parent.error): "
                                   "cannot pair this arm against the parent")
            arm_raw = _load_json(path)
            cand_items = paired.items_of(str(path), condition)
            pair_res = paired.pair(cand_items, parent_items, compare, boot)
            arm_corpus = corpus_stats(arm_raw.get("items") or [], condition)
            langs_union = sorted({k[0] for k in cand_items} | {k[0] for k in parent_items})
            languages = {}
            for lang in langs_union:
                entry = pair_res.get(lang)
                if entry is not None and not entry.get("items_paired"):
                    unusable.append(f"{name} {lang}")
                cs = arm_corpus.get(lang, {"corpus_per": None, "edits": 0, "ref_len": 0,
                                           "items": 0, "cap_count": 0, "cap_rate": None})
                ps = parent_corpus.get(lang, {"corpus_per": None, "cap_count": 0, "cap_rate": None})
                languages[lang] = {
                    **cs,
                    "parent_corpus_per": ps.get("corpus_per"),
                    "parent_cap_count": ps.get("cap_count"),
                    "parent_cap_rate": ps.get("cap_rate"),
                    "real_speech_floor_parent": floor_map.get(lang),
                    "calibrated": lang in calibrated_set,
                    "paired": _paired_summary(entry, cand_items, parent_items, [lang])
                    if entry is not None else None,
                }
            all_entry = pair_res.get("ALL")
            if all_entry is not None and not all_entry.get("items_paired"):
                unusable.append(f"{name} ALL")
            all_summary = (_paired_summary(all_entry, cand_items, parent_items)
                           if all_entry is not None else None)
            # Floor-calibrated aggregate: pair() itself on the calibrated subset of items.
            cand_cal = {k: v for k, v in cand_items.items() if k[0] in calibrated_set}
            base_cal = {k: v for k, v in parent_items.items() if k[0] in calibrated_set}
            cal_summary = None
            if cand_cal or base_cal:
                agg = _extract_aggregate(paired.pair(cand_cal, base_cal, compare, boot))
                if agg is not None:
                    if not agg.get("items_paired"):
                        unusable.append(f"{name} CALIBRATED")
                    cal_summary = _paired_summary(agg, cand_cal, base_cal)
                    cal_summary["languages"] = sorted({k[0] for k in cand_cal}
                                                      | {k[0] for k in base_cal})
                    cal_summary["floor_calibrated_languages"] = sorted(calibrated_set)
            arms_report[name] = {
                "status": "OK",
                "path": str(path),
                "languages": languages,
                "all": all_summary,
                "calibrated_aggregate": cal_summary,
                "macro_calibrated": _macro_calibrated(languages, calibrated),
            }
        except (Exception, SystemExit) as e:
            arms_report[name] = {"status": "ERROR", "path": str(path), "error": _error_str(e)}
            errors.append({"scope": "arm", "name": name, "path": str(path), "error": _error_str(e)})

    probes_report = {}
    for name, path in sorted(probe_specs, key=lambda s: str(s[0])):
        entry = extract_probe_file(path)
        probes_report[name] = entry
        if entry.get("status") != "OK":
            errors.append({"scope": "probe", "name": name, "path": str(path),
                           "error": entry.get("error")})

    if gates_error is not None:
        gate_verdicts = []
        gates_summary = {"verdict": "INCONCLUSIVE", "counts": {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0},
                         "n_gates": 0, "error": gates_error}
        errors.append({"scope": "gates", "name": None, "path": None, "error": gates_error})
    elif gates_spec is not None:
        gate_verdicts = evaluate_gates(gates_spec, arms_report, calibrated)
        gates_summary = _gates_summary(gate_verdicts, evaluated=True)
    else:
        gate_verdicts = []
        gates_summary = _gates_summary(gate_verdicts, evaluated=False)

    return {
        "schema": SCHEMA,
        "parent": parent_entry,
        "calibrated_floor_max": calibrated_floor_max,
        "calibrated_languages": calibrated,
        "condition": condition,
        "boot": boot,
        "arms": arms_report,
        "probes": probes_report,
        "gates": gate_verdicts,
        "gates_summary": gates_summary,
        "unusable_pairs": sorted(unusable),
        "errors": errors,
    }


# --------------------------------------------------------------------------- markdown

def _fmt(x, spec=".3f"):
    return "—" if x is None else format(float(x), spec)


def _fmt_ci(ci):
    if not ci:
        return "—"
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _esc(x):
    return str(x).replace("|", "\\|")


def render_markdown(report):
    lines = []
    parent = report.get("parent") or {}
    lines.append("# Retention / acquisition curves")
    lines.append("")
    lines.append(f"Parent: `{_esc(parent.get('name'))}` ({_esc(parent.get('path'))}) "
                 f"status {_esc(parent.get('status'))}")
    calib = report.get("calibrated_languages") or []
    lines.append(f"Calibrated languages (parent real-speech floor per <= "
                 f"{report.get('calibrated_floor_max')}): {', '.join(calib) or '—'}")
    floor_map = parent.get("real_speech_floor") or {}
    if floor_map:
        lines.append("Parent real-speech floor per: " + ", ".join(
            f"{_esc(k)}={_fmt(v)}" for k, v in sorted(floor_map.items())))
    lines.append("")
    lines.append("## Per arm and language (paired delta = arm - parent; positive = worse)")
    lines.append("")
    lines.append("| arm | lang | corpus PER arm | corpus PER parent | cap arm/parent | "
                 "paired delta [95% CI] (p) | paired n | only arm/parent |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name in sorted(report.get("arms") or {}):
        arm = report["arms"][name]
        if arm.get("status") != "OK":
            lines.append(f"| {_esc(name)} | — | ERROR: {_esc(arm.get('error'))} | | | | | |")
            continue
        for lang in sorted(arm.get("languages") or {}):
            le = arm["languages"][lang]
            p = le.get("paired") or {}
            lines.append(
                f"| {_esc(name)} | {_esc(lang)} | {_fmt(le.get('corpus_per'))} | "
                f"{_fmt(le.get('parent_corpus_per'))} | {le.get('cap_count')}/{le.get('parent_cap_count')} | "
                f"{_fmt(p.get('mean_change'), '+.3f')} {_fmt_ci(p.get('interval95'))} "
                f"(p {_fmt(p.get('p_sign'))}) | {p.get('items_paired')} | "
                f"{p.get('only_candidate')}/{p.get('only_baseline')} |")
        cal = arm.get("calibrated_aggregate")
        if cal:
            lines.append(
                f"| {_esc(name)} | CALIBRATED | — | — | {cal.get('at_cap_candidate')}/"
                f"{cal.get('at_cap_baseline')} | {_fmt(cal.get('mean_change'), '+.3f')} "
                f"{_fmt_ci(cal.get('interval95'))} (p {_fmt(cal.get('p_sign'))}) | "
                f"{cal.get('items_paired')} | {cal.get('only_candidate')}/{cal.get('only_baseline')} |")
    gates = report.get("gates") or []
    if gates:
        lines.append("")
        lines.append(f"## Gates (overall {_esc((report.get('gates_summary') or {}).get('verdict'))})")
        lines.append("")
        lines.append("| verdict | kind | arm | language | observed | thresholds | detail |")
        lines.append("|---|---|---|---|---|---|---|")
        for g in gates:
            obs = g.get("observed") or {}
            if "mean_change" in obs:
                obs_s = (f"Δ {_fmt(obs.get('mean_change'), '+.3f')} {_fmt_ci(obs.get('interval95'))} "
                         f"n={obs.get('items_paired')}")
            elif "count_delta" in obs:
                obs_s = (f"capΔ {obs.get('count_delta')} "
                         f"({obs.get('at_cap_candidate')} vs {obs.get('at_cap_baseline')}, "
                         f"n={obs.get('items_paired')})")
            else:
                obs_s = "—"
            thr = ", ".join(f"{k}={v}" for k, v in sorted((g.get("thresholds") or {}).items())
                            if v is not None) or "—"
            lines.append(f"| {_esc(g.get('verdict'))} | {_esc(g.get('kind'))} | {_esc(g.get('arm'))} | "
                         f"{_esc(g.get('language'))} | {_esc(obs_s)} | {_esc(thr)} | "
                         f"{_esc(g.get('detail'))} |"
                         + (" [significant-degradation flag]" if g.get("significant_degradation_flag") else ""))
    probes = report.get("probes") or {}
    if probes:
        lines.append("")
        lines.append("## Probes (recall = marked member, false alarm = plain member)")
        lines.append("")
        for pname in sorted(probes):
            probe = probes[pname]
            lines.append(f"### {_esc(pname)}")
            lines.append("")
            if probe.get("status") != "OK":
                lines.append(f"ERROR: {_esc(probe.get('error'))}")
                lines.append("")
                continue
            lines.append("| model | pair | position | novelty | recall [95% CI] (n) | "
                         "false alarm [95% CI] (n) |")
            lines.append("|---|---|---|---|---|---|")
            for pr in probe.get("pairs") or []:
                lines.append(
                    f"| {_esc(pr.get('model'))} | {_esc(pr.get('pair'))} | {_esc(pr.get('position'))} | "
                    f"{_esc(pr.get('novelty'))} | {_fmt(pr.get('recall_rate'))} "
                    f"{_fmt_ci(pr.get('recall_ci95'))} (n={pr.get('recall_n_tokens')}) | "
                    f"{_fmt(pr.get('false_alarm_rate'))} {_fmt_ci(pr.get('false_alarm_ci95'))} "
                    f"(n={pr.get('false_alarm_n_tokens')}) |")
            lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI

def _parse_specs(specs, flag):
    out = []
    for s in specs or []:
        if "=" not in s:
            raise ValueError(f"{flag} spec {s!r} is not NAME=PATH")
        name, path = s.split("=", 1)
        if not name or not path:
            raise ValueError(f"{flag} spec {s!r} is not NAME=PATH")
        out.append((name, path))
    return out


def _check_duplicates(specs, flag):
    seen = set()
    for name, _ in specs:
        if name in seen:
            raise ValueError(f"{flag}: name {name!r} given twice")
        seen.add(name)


def _write_text(path, text):
    p = Path(path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Retention/acquisition tables from recognition readouts, with FAIL-CLOSED gates. "
                    "See the module docstring for the gates spec.")
    parser.add_argument("out", nargs="?", help="output JSON path")
    parser.add_argument("--out", dest="out_option", default=None, help="output JSON path (alternative)")
    parser.add_argument("--parent", required=True, help="baseline: NAME=recognition.json (one)")
    parser.add_argument("--arms", "--arm", action="append", nargs="+", default=[],
                        help="arm readout NAME=recognition.json (repeatable, or several values at once)")
    parser.add_argument("--probe", "--probes", action="append", nargs="+", default=[],
                        help="probe cells NAME=probe.json (repeatable, optional)")
    parser.add_argument("--gates", "--gate", default=None, help="gates JSON spec (optional)")
    parser.add_argument("--md", default=None, help="also write a Markdown table to this path")
    parser.add_argument("--boot", type=int, default=DEFAULT_BOOT)
    parser.add_argument("--condition", default=None,
                        help="single recognition condition (required by items_of for multi-condition readouts)")
    parser.add_argument("--calibrated-floor-max", type=float, default=DEFAULT_CALIBRATED_FLOOR_MAX,
                        help="parent floor PER at/below which a language is calibrated (default 0.40)")
    args = parser.parse_args(argv)

    out = args.out_option or args.out
    if args.out and args.out_option and args.out != args.out_option:
        print("error: output given both positionally and with --out, and they differ", file=sys.stderr)
        return 2
    if not out:
        print("error: no output JSON path (positional OUT.json or --out)", file=sys.stderr)
        return 2
    def _flatten(groups):
        return [s for g in groups or [] for s in (g if isinstance(g, list) else [g])]

    try:
        parent_specs = _parse_specs([args.parent], "--parent")
        arm_specs = _parse_specs(_flatten(args.arms), "--arms")
        probe_specs = _parse_specs(_flatten(args.probe), "--probe")
        _check_duplicates(arm_specs, "--arms")
        _check_duplicates(probe_specs, "--probe")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    try:
        compare = load_compare()
        paired = load_paired_module()
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 3

    gates_spec, gates_error = None, None
    if args.gates:
        try:
            gates_spec = _load_json(args.gates)
            if not isinstance(gates_spec, dict):
                gates_error = f"{args.gates}: gates spec is not a JSON object"
                gates_spec = None
        except (Exception, SystemExit) as e:
            gates_error = f"{args.gates}: {_error_str(e)}"

    report = build_report(parent_specs[0], arm_specs, probe_specs=probe_specs,
                          gates_spec=gates_spec, gates_error=gates_error,
                          condition=args.condition, boot=args.boot,
                          calibrated_floor_max=args.calibrated_floor_max,
                          compare=compare, paired_module=paired)
    _write_text(out, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    if args.md:
        _write_text(args.md, render_markdown(report))

    for name in sorted(report["arms"]):
        arm = report["arms"][name]
        if arm.get("status") == "OK":
            cal = arm.get("calibrated_aggregate") or {}
            print(f"{name}: calibrated delta {_fmt(cal.get('mean_change'), '+.4f')} "
                  f"{_fmt_ci(cal.get('interval95'))} (paired n={cal.get('items_paired')})")
        else:
            print(f"{name}: ERROR {arm.get('error')}", file=sys.stderr)
    gs = report["gates_summary"]
    if gs.get("verdict") != "NOT_EVALUATED":
        print(f"gates: {gs.get('verdict')} {gs.get('counts')}")
    print(f"wrote {out}")

    if report["errors"] or report["unusable_pairs"]:
        return 4
    if gs.get("verdict") in ("FAIL", "INCONCLUSIVE"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

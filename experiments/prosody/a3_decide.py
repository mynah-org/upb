"""Track C A3 decision metrics (pure stdlib, no numpy/torch/worker imports).

Implements the locked decision rules of DESIGN_A3 sec.8
(reviews/20261222_a3design/DESIGN_A3.md lines 348-376; preregistration
docs/SUPERVISED_TRACK.md sec.65) over a Gate-0a-style readout results dict:

    {"pairs": {base: {"clean_host": [token_call, ...],
                      "clean_mod":  [token_call, ...],
                      "cells": {cell_key: {"tokens": [...],
                                            "patch_status": ..., "frames": ...}}}}}

``cell_key`` is the canonical cell id ("C1".."C12", as written by
reviews/20261222_a3impl/readout_a3.py) or, accepted for robustness, a raw
cell-root directory name "A3-C1-L12-a1.0" (normalised here; two raw keys
mapping to one canonical cell for the same pair are ambiguous and dropped).

Primary leg: ``probe_frozen_score`` (frozen atilde win/L10 rel1.0 leg).

Token collapsing (stated convention): per pair, a condition score is the
mean of ``probe_frozen_score`` over tokens with a finite score and
status "ok" (status absent is accepted; a present non-"ok" status is
excluded), applied symmetrically to clean and cell tokens. The per-pair
delta d(cell) = cell_mean - own_clean_mean (clean_host for C1-C10/C12,
clean_mod for C11), and cell medians are medians over pairs (DESIGN sec.6
estimand). A pooled-token median per cell is also reported, descriptive
only (Gate-0b's headline medians were pooled over tokens; the decision
rules here follow sec.6's per-pair estimand -- see READOUT_RECEIPT.md).

Cap-frame items (frames >= 240, DESIGN sec.2.7/6) are excluded from deltas
and counted per cell; they still count as applied when patch_status says so.

Fail closed: missing cells/pairs/scores never raise; they yield None
statistics and an INCONCLUSIVE verdict with reasons.
"""
from __future__ import annotations

import math
import random
import re

CELLS = tuple(f"C{i}" for i in range(1, 13))
# Cells whose integrity/presence gates the SUPPORTED verdict (sec.8 (a)-(f)
# plus the C5 corroboration contrast and the C2 dose cell). C4/C8 are
# secondary falsifiers, C11 diagnostic-only, C12 secondary-only, and C6
# feeds only the composition classification, so none of those block the
# primary direction verdict (sec.8: "C11/C12/C13 never rescue a failed
# primary"; C6 is not in (a)-(f)).
REQUIRED_CELLS = ("C1", "C2", "C3", "C5", "C7", "C9", "C10")
MOD_CLEAN_CELLS = frozenset({"C11"})
# Real runner patch_status values (activation_patching.py:2538) are
# "applied" / "null_alpha0" / "parity_inert"; "patched" (the item mode) is
# also accepted as applied so a readout recording mode-as-status still reads.
APPLIED_STATUSES = frozenset({"applied", "patched"})
C9_STATUSES = APPLIED_STATUSES | {"null_alpha0"}

MIN_PAIRS = 12            # sec.8: qualifying N floor
CAP_FRAMES = 240          # sec.2.7/6: cap-frame exclusion
C1_GAP_FRACTION = 0.25    # sec.8(a): C1 median >= 25% of median clean gap
NULL_BAND_FRACTION = 0.25  # sec.8(d)(e): |median| <= 0.25 x C1 median
ADDITIVITY_FRACTION = 0.25  # sec.8 composition: band +/-0.25 x d(C1) median

_DIR_RE = re.compile(r"^A3-(C(?:[1-9]|1[0-2]))-L\d+-a[0-9.]+")


def canonical_cell(key):
    """Raw readout cell key -> "C1".."C12", or None when unrecognised."""
    if not isinstance(key, str):
        return None
    if key in CELLS:
        return key
    m = _DIR_RE.match(key)
    return m.group(1) if m else None


def _median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return None
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return float((vals[mid - 1] + vals[mid]) / 2.0)


def _mean(vals):
    vals = list(vals)
    return float(sum(vals) / len(vals)) if vals else None


def _percentile(sorted_vals, q):
    """Linear-interpolation percentile of an already-sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _token_score(tok):
    """Finite probe_frozen_score of an ok token, else None."""
    if not isinstance(tok, dict):
        return None
    status = tok.get("status")
    if status is not None and status != "ok":
        return None
    v = tok.get("probe_frozen_score")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(float(v)) else None


def _pair_mean(tokens):
    """Token-averaged per-pair score (see module docstring), or None."""
    if not isinstance(tokens, (list, tuple)):
        return None
    vals = [s for s in (_token_score(t) for t in tokens) if s is not None]
    return _mean(vals)


def _pooled_deltas(cell_tokens, clean_tokens):
    """Per-token deltas matched on j (descriptive pooled median only)."""
    if not isinstance(cell_tokens, (list, tuple)) or not isinstance(clean_tokens, (list, tuple)):
        return []
    clean_by_j = {}
    for t in clean_tokens:
        if isinstance(t, dict) and "j" in t:
            s = _token_score(t)
            if s is not None:
                clean_by_j[t["j"]] = s
    out = []
    for t in cell_tokens:
        if isinstance(t, dict) and "j" in t and t["j"] in clean_by_j:
            s = _token_score(t)
            if s is not None:
                out.append(s - clean_by_j[t["j"]])
    return out


def _bootstrap_ci(values, rng, n_bootstrap, alpha=0.05):
    """Percentile bootstrap CI for the median by resampling items."""
    vals = list(values)
    if not vals:
        return None
    if n_bootstrap <= 0:
        return None
    n = len(vals)
    boots = []
    for _ in range(int(n_bootstrap)):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        boots.append(_median(sample))
    boots.sort()
    return [_percentile(boots, alpha / 2.0), _percentile(boots, 1.0 - alpha / 2.0)]


def _paired(per_pair, cell_a, cell_b):
    """{pair: d(a)-d(b)} over pairs where both deltas are usable."""
    out = {}
    for pair, deltas in per_pair.items():
        a, b = deltas.get(cell_a), deltas.get(cell_b)
        if a is not None and b is not None:
            out[pair] = a - b
    return out


def decide(results, *, seed=20261222, n_bootstrap=2000, min_pairs=MIN_PAIRS,
           cap_frames=CAP_FRAMES):
    """A3 verdict report (plain JSON-serialisable dict) for a readout dict.

    Rule order (DESIGN sec.8): integrity prerequisites (applied counts,
    C9 exact identity, N >= min_pairs) -> NEGATIVE (C1 <= 0 or S <= 0 with
    the C7/C10 span/layer nulls intact against the clean gap and machinery
    verified; C3's magnitude is the specificity evidence itself via S, so
    it is not a separate null gate -- a literal C3-null requirement would
    make the S <= 0 branch unreachable when C1 > 0)
    -> SUPPORTED gates (a)-(f) incl. dose monotonicity, C7/C10 null bands
    vs C1, C5 corroboration (C5 median > 0), and bootstrap CIs for the C1
    median and S excluding 0. Any falsifier/integrity/dose/CI failure on
    the positive path is INCONCLUSIVE, never SUPPORTED.
    """
    reasons = []
    report = {
        "verdict": "INCONCLUSIVE",
        "reasons": reasons,
        "primary_leg": "probe_frozen_score",
        "token_collapsing": (
            "per-pair token mean over finite probe_frozen_score tokens with "
            "status ok/absent, symmetric for clean and cell; decision "
            "medians are over pairs; pooled-token medians descriptive only"),
        "thresholds": {
            "c1_min_fraction_of_median_clean_gap": C1_GAP_FRACTION,
            "null_band_fraction_of_c1_median": NULL_BAND_FRACTION,
            "additivity_fraction_of_c1_median": ADDITIVITY_FRACTION,
            "min_qualifying_pairs": int(min_pairs),
            "cap_frames_excluded": int(cap_frames),
        },
        "n_pairs": 0,
        "clean_gap": {"median": None, "mean": None, "n": 0, "per_pair": {}},
        "cells": {},
        "specificity": {"S_median": None, "n": 0, "ci95": None},
        "dose": {"c1_median": None, "c2_median": None, "monotone_c2_lt_c1": None},
        "null_bands": {},
        "c5_corroboration": {"median": None, "corroborates": None},
        "c9_identity": {"max_abs_delta": None, "exact_zero": None, "n": 0},
        "additivity": {"A_median": None, "n": 0, "classification": None,
                       "c6_minus_c1_paired_median": None},
        "bootstrap": {"method": "percentile bootstrap of the median over "
                                 "resampled pairs (items), seeded",
                      "seed": int(seed), "n_bootstrap": int(n_bootstrap),
                      "alpha": 0.05,
                      "c1_median_ci95": None, "specificity_S_ci95": None},
        "integrity": {"machinery_failed": False, "qualifying_n": 0,
                      "n_floor_ok": False, "per_cell": {}},
        "per_pair_deltas": {},
    }
    if not isinstance(results, dict) or not isinstance(results.get("pairs"), dict):
        reasons.append("missing_or_malformed_pairs")
        return report
    pairs = results["pairs"]
    panel_n = len(pairs)
    report["n_pairs"] = panel_n
    report["integrity"]["qualifying_n"] = panel_n
    report["integrity"]["n_floor_ok"] = panel_n >= int(min_pairs)
    if panel_n < int(min_pairs):
        reasons.append(f"qualifying_n_below_{int(min_pairs)}:{panel_n}")

    per_pair = {}
    gaps = {}
    cell_stats = {c: {"present": 0, "applied": 0, "cap_excluded": 0,
                      "status_values": {}, "deltas": [], "pooled": []}
                  for c in CELLS}
    for pair in sorted(pairs, key=str):
        entry = pairs[pair] if isinstance(pairs[pair], dict) else {}
        clean_host = _pair_mean(entry.get("clean_host"))
        clean_mod = _pair_mean(entry.get("clean_mod"))
        if clean_host is not None and clean_mod is not None:
            gaps[pair] = clean_mod - clean_host
        # Normalise raw cell keys; ambiguity (two keys -> one cell) drops it.
        raw_cells = entry.get("cells") if isinstance(entry.get("cells"), dict) else {}
        by_cell, ambiguous = {}, set()
        for raw_key, cell_entry in raw_cells.items():
            cell = canonical_cell(raw_key)
            if cell is None:
                continue
            if cell in by_cell:
                ambiguous.add(cell)
            by_cell[cell] = cell_entry
        for cell in ambiguous:
            by_cell.pop(cell, None)
            reasons.append(f"ambiguous_cell_keys:{pair}:{cell}")
        deltas = {}
        for cell in CELLS:
            if cell not in by_cell:
                deltas[cell] = None
                continue
            centry = by_cell[cell] if isinstance(by_cell[cell], dict) else {}
            st = cell_stats[cell]
            st["present"] += 1
            status = centry.get("patch_status")
            st["status_values"][str(status)] = st["status_values"].get(str(status), 0) + 1
            accepted = C9_STATUSES if cell == "C9" else APPLIED_STATUSES
            if isinstance(status, str) and status in accepted:
                st["applied"] += 1
            frames = centry.get("frames")
            is_cap = (isinstance(frames, (int, float)) and not isinstance(frames, bool)
                      and math.isfinite(float(frames)) and float(frames) >= float(cap_frames))
            if is_cap:
                st["cap_excluded"] += 1
                deltas[cell] = None
                continue
            clean_ref = clean_mod if cell in MOD_CLEAN_CELLS else clean_host
            cell_mean = _pair_mean(centry.get("tokens"))
            delta = (cell_mean - clean_ref
                     if cell_mean is not None and clean_ref is not None else None)
            deltas[cell] = delta
            if delta is not None:
                st["deltas"].append(delta)
                clean_tokens = entry.get("clean_mod") if cell in MOD_CLEAN_CELLS else entry.get("clean_host")
                st["pooled"].extend(_pooled_deltas(centry.get("tokens"), clean_tokens))
        per_pair[pair] = deltas
    report["per_pair_deltas"] = {
        pair: {c: per_pair[pair][c] for c in CELLS} for pair in per_pair}
    report["clean_gap"] = {"median": _median(gaps.values()), "mean": _mean(gaps.values()),
                           "n": len(gaps), "per_pair": dict(gaps)}

    for cell in CELLS:
        st = cell_stats[cell]
        report["cells"][cell] = {
            "n": len(st["deltas"]),
            "median": _median(st["deltas"]),
            "mean": _mean(st["deltas"]),
            "pooled_token_median_descriptive": _median(st["pooled"]),
            "pooled_token_n_descriptive": len(st["pooled"]),
            "present": st["present"],
            "applied": st["applied"],
            "cap_excluded": st["cap_excluded"],
            "status_values": dict(st["status_values"]),
        }
        report["integrity"]["per_cell"][cell] = {
            "applied": st["applied"], "present": st["present"],
            "expected_applied_equals_n_pairs": panel_n,
            "cap_excluded": st["cap_excluded"],
            "status_values": dict(st["status_values"]),
        }

    def med(cell):
        return report["cells"][cell]["median"]

    # --- integrity prerequisites (sec.6/8(f)): applied == panel, C9 exact ---
    machinery_failed = False
    for cell in REQUIRED_CELLS:
        st = report["cells"][cell]
        if st["present"] == 0:
            reasons.append(f"missing_cell:{cell}")
        elif st["applied"] < panel_n:
            machinery_failed = True
            reasons.append(f"cell_applied_below_panel:{cell}:{st['applied']}/{panel_n}")
        if st["n"] == 0:
            reasons.append(f"no_usable_deltas:{cell}")
        elif st["n"] < int(min_pairs):
            reasons.append(f"cell_n_below_{int(min_pairs)}:{cell}:{st['n']}")
    c9_deltas = [d for d in (per_pair[p]["C9"] for p in per_pair) if d is not None]
    report["c9_identity"] = {
        "max_abs_delta": max((abs(d) for d in c9_deltas), default=None),
        "exact_zero": bool(c9_deltas) and all(d == 0.0 for d in c9_deltas),
        "n": len(c9_deltas),
    }
    if c9_deltas and not report["c9_identity"]["exact_zero"]:
        machinery_failed = True
        reasons.append(f"c9_identity_nonzero:max_abs={report['c9_identity']['max_abs_delta']}")
    report["integrity"]["machinery_failed"] = machinery_failed

    # --- derived paired quantities -------------------------------------------
    s_vals = _paired(per_pair, "C1", "C3")
    a_vals = {p: per_pair[p]["C6"] - per_pair[p]["C1"] - per_pair[p]["C3"]
              for p in per_pair
              if per_pair[p]["C6"] is not None and per_pair[p]["C1"] is not None
              and per_pair[p]["C3"] is not None}
    c6m1_vals = _paired(per_pair, "C6", "C1")
    c1_med, gap_med = med("C1"), report["clean_gap"]["median"]
    rng = random.Random(int(seed))
    c1_ci = _bootstrap_ci([per_pair[p]["C1"] for p in per_pair
                           if per_pair[p]["C1"] is not None], rng, n_bootstrap)
    s_ci = _bootstrap_ci(list(s_vals.values()), rng, n_bootstrap)
    report["bootstrap"]["c1_median_ci95"] = c1_ci
    report["bootstrap"]["specificity_S_ci95"] = s_ci
    report["specificity"] = {"S_median": _median(s_vals.values()), "n": len(s_vals),
                             "ci95": s_ci}
    report["dose"] = {"c1_median": c1_med, "c2_median": med("C2"),
                      "monotone_c2_lt_c1": (med("C2") < c1_med
                                            if med("C2") is not None and c1_med is not None else None)}
    report["c5_corroboration"] = {"median": med("C5"),
                                  "corroborates": (med("C5") > 0 if med("C5") is not None else None)}
    if not s_vals:
        reasons.append("no_paired_c1_c3_for_specificity")

    def band(median_v, reference):
        if median_v is None or reference is None:
            return {"median": median_v, "band": None, "within": None}
        b = NULL_BAND_FRACTION * reference
        return {"median": median_v, "band": b, "within": abs(median_v) <= b}

    for cell in ("C3", "C7", "C10"):
        report["null_bands"][cell] = {
            "vs_c1": band(med(cell), c1_med),
            "vs_clean_gap": band(med(cell), gap_med),
        }

    # --- additivity / composition (sec.8, weak form) --------------------------
    add = report["additivity"]
    add["A_median"] = _median(a_vals.values())
    add["n"] = len(a_vals)
    add["c6_minus_c1_paired_median"] = _median(c6m1_vals.values())
    if add["A_median"] is not None and c1_med is not None and c1_med > 0:
        tol = ADDITIVITY_FRACTION * c1_med
        if add["A_median"] < -tol:
            add["classification"] = "interference"
        elif abs(add["A_median"]) <= tol and (add["c6_minus_c1_paired_median"] or 0) > 0:
            add["classification"] = "additive"
        else:
            add["classification"] = "dominance"
    else:
        reasons.append("additivity_not_classifiable")

    # --- verdict (sec.8 rule order) --------------------------------------------
    structural_fail = bool(machinery_failed) or not report["integrity"]["n_floor_ok"]
    for cell in REQUIRED_CELLS:
        if report["cells"][cell]["present"] == 0 or report["cells"][cell]["n"] < int(min_pairs):
            structural_fail = True
    if gap_med is None:
        structural_fail = True
        reasons.append("missing_clean_gap")
    if structural_fail:
        # Machinery/integrity/N failures are INCONCLUSIVE, never NEGATIVE:
        # an implementation failure does not reject the hypothesis.
        report["verdict"] = "INCONCLUSIVE"
        return report

    s_med = report["specificity"]["S_median"]
    nulls_intact = all(
        report["null_bands"][c]["vs_clean_gap"]["within"] for c in ("C7", "C10"))
    if c1_med <= 0 or (s_med is not None and s_med <= 0):
        if nulls_intact and gap_med > 0:
            report["verdict"] = "NEGATIVE"
            reasons.append("negative:c1_or_specificity_nonpositive_with_nulls_intact")
        else:
            reasons.append("nonpositive_primary_but_nulls_not_intact")
        return report
    if s_med is None:
        return report  # INCONCLUSIVE, reason already recorded
    if not report["dose"]["monotone_c2_lt_c1"]:
        reasons.append("dose_non_monotone:c2_median_not_below_c1_median")
        return report
    if not (gap_med > 0 and c1_med >= C1_GAP_FRACTION * gap_med):
        reasons.append("c1_median_below_25pct_of_clean_gap")
        return report
    if not report["null_bands"]["C7"]["vs_c1"]["within"]:
        reasons.append("c7_outside_null_band")
        return report
    if not report["null_bands"]["C10"]["vs_c1"]["within"]:
        reasons.append("c10_outside_null_band")
        return report
    if not report["c5_corroboration"]["corroborates"]:
        reasons.append("c5_not_corroborating_plus2_shift_reopened")
        return report
    for label, ci in (("c1_median", c1_ci), ("specificity_S", s_ci)):
        if ci is None or ci[0] <= 0 <= ci[1]:
            reasons.append(f"bootstrap_ci_contains_zero:{label}")
            return report
    report["verdict"] = "SUPPORTED"
    reasons.append("supported:(a)-(f)_plus_c5_and_cis")
    return report


__all__ = ["decide", "canonical_cell", "CELLS", "REQUIRED_CELLS"]

"""Pure tests for the sec.68 A2 readout decision (decide_a2 in
reviews/20261222_neon_h1/readout_a2.py) and the A2 cell-dir parsing.

Mutation targets: specificity sign flipped (S computed C3-C1),
bootstrap CI lower bound used instead of upper for NEGATIVE,
C9 identity not required exact, floor fraction drift, dose gate
inverted, cap-frame items leaking into deltas.
"""
import importlib.util
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
_spec = importlib.util.spec_from_file_location(
    "readout_a2", _REPO / "reviews" / "20261222_neon_h1" / "readout_a2.py")
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)


def _tok(score, j=0, status="ok"):
    return {"j": j, "status": status, "probe_frozen_score": score}


def _pair(clean_host, clean_mod, cells):
    # cells: {cell: (score_mean, frames)}
    return {"clean_host": [_tok(clean_host)], "clean_mod": [_tok(clean_mod)],
            "cells": {c: {"tokens": [_tok(s)], "frames": f}
                      for c, (s, f) in cells.items()}}


def _results(pairs):
    return {"pairs": pairs}


def _strong_pairs(n=15, c1=+2.0, c3=0.0, c2=+1.0, gap=4.0):
    pairs = {}
    for i in range(n):
        pairs[f"p{i}"] = _pair(0.0, gap,
                               {"C1": (c1, 100), "C2": (c2, 100),
                                "C3": (c3, 100), "C9": (0.0, 100)})
    return pairs


def test_supported_directional():
    r = ra.decide_a2(_results(_strong_pairs()))
    assert r["verdict"] == "SUPPORTED-directional"
    assert r["floor_25pct"] == 1.0
    assert r["cells_median"]["C1"] == 2.0
    assert r["specificity_S"] == 2.0
    assert r["c9_identity"]["exact_zero"] is True


def test_negative_when_c1_below_floor_ci_excludes():
    r = ra.decide_a2(_results(_strong_pairs(c1=0.1, c2=0.05)))
    assert r["verdict"] == "NEGATIVE-A2-form"
    assert r["c1_ci95"][1] < r["floor_25pct"]


def test_identity_failure_voids():
    pairs = _strong_pairs()
    pairs["p0"]["cells"]["C9"] = {"tokens": [_tok(0.5)], "frames": 100}
    r = ra.decide_a2(_results(pairs))
    assert r["verdict"] == "INCONCLUSIVE"
    assert "c9_identity_not_exact_voids_batch" in r["reasons"]


def test_specificity_direction_required():
    # C3 as strong as C1 -> S ~ 0 -> not SUPPORTED (and C1 above floor
    # so not NEGATIVE either): INCONCLUSIVE
    r = ra.decide_a2(_results(_strong_pairs(c3=2.0)))
    assert r["verdict"] == "INCONCLUSIVE"
    assert r["specificity_S"] == 0.0


def test_dose_inversion_blocks_supported():
    r = ra.decide_a2(_results(_strong_pairs(c2=3.0)))
    assert r["verdict"] == "INCONCLUSIVE"


def test_cap_frames_excluded():
    pairs = _strong_pairs()
    for p in pairs.values():
        p["cells"]["C1"] = {"tokens": [_tok(99.0)], "frames": 240}
    r = ra.decide_a2(_results(pairs))
    assert r["cells_median"]["C1"] is None
    assert r["cap_excluded"]["C1"] == 15
    assert r["verdict"] == "INCONCLUSIVE"


def _hetero_pairs(c1_vals, c3_val=0.0, c2_val=None, gap=4.0):
    pairs = {}
    for i, v in enumerate(c1_vals):
        pairs[f"p{i}"] = _pair(0.0, gap,
                               {"C1": (v, 100), "C2": (v if c2_val is None else c2_val, 100),
                                "C3": (c3_val, 100), "C9": (0.0, 100)})
    return pairs


def test_median_not_mean_governs():
    # mean(C1)=1.4 >= floor 1.0 but median=0.0: mean-mutation would pass
    pairs = _hetero_pairs([0.0] * 8 + [3.0] * 7)
    r = ra.decide_a2(_results(pairs))
    assert r["cells_median"]["C1"] == 0.0
    assert r["verdict"] == "INCONCLUSIVE"


def test_negative_requires_upper_ci_below_floor():
    # median 0.9 < floor 1.0 but bootstrap upper reaches 1.05 > floor:
    # lower-bound mutation would wrongly call NEGATIVE
    pairs = _hetero_pairs([0.0] * 7 + [0.9] + [1.05] * 7)
    r = ra.decide_a2(_results(pairs))
    assert r["cells_median"]["C1"] == 0.9
    assert r["c1_ci95"][1] > r["floor_25pct"]
    assert r["verdict"] != "NEGATIVE-A2-form"


def test_specificity_lower_bound_blocks_supported():
    # S median +2 but CI lower < 0 (7 pairs at -2): upper-bound mutation
    # would wrongly SUPPORT
    pairs = {}
    for i in range(15):
        c1 = 2.0 if i < 8 else 0.0
        c3 = 0.0 if i < 8 else 2.0
        pairs[f"p{i}"] = _pair(0.0, 4.0, {"C1": (c1, 100), "C2": (0.0, 100),
                                         "C3": (c3, 100), "C9": (0.0, 100)})
    r = ra.decide_a2(_results(pairs))
    assert r["specificity_S"] == 2.0
    assert r["specificity_ci95"][0] <= 0
    assert r["verdict"] == "INCONCLUSIVE"


def test_floor_equality_supports():
    # median C1 exactly at floor (>= semantics), S CI>0, dose ok
    pairs = {}
    for i in range(15):
        pairs[f"p{i}"] = _pair(0.0, 4.0, {"C1": (1.0, 100), "C2": (0.5, 100),
                                         "C3": (0.0, 100), "C9": (0.0, 100)})
    r = ra.decide_a2(_results(pairs))
    assert r["cells_median"]["C1"] == r["floor_25pct"] == 1.0
    assert r["verdict"] == "SUPPORTED-directional"


def test_c9_near_zero_and_cancellation_fail_identity():
    # per-token cancellation: mean delta 0 but tokens differ from clean
    pairs = _strong_pairs()
    pairs["p0"]["clean_host"] = [_tok(0.5, 0), _tok(-0.5, 1)]
    pairs["p0"]["cells"]["C9"] = {"tokens": [_tok(0.5, 0), _tok(0.7, 1),
                                            _tok(-0.7, 2)], "frames": 100}
    # adjust: mean(C9 tokens)= (0.5+0.7-0.7)/3 != clean mean 0 -> also mean fails;
    # use cancelling set with same mean 0 but different tokens:
    pairs["p0"]["cells"]["C9"] = {"tokens": [_tok(0.9, 0), _tok(-0.9, 1),
                                            _tok(0.5, 2), _tok(-0.5, 3)], "frames": 100}
    pairs["p0"]["clean_host"] = [_tok(0.5, 0), _tok(-0.5, 1)]
    r = ra.decide_a2(_results(pairs))
    assert r["c9_identity"]["max_abs_delta"] == 0.0  # means cancel exactly
    assert r["c9_identity"]["exact_zero"] is False   # per-token gate catches it
    assert r["verdict"] == "INCONCLUSIVE"
    # near-zero single-token deviation also fails exactness
    pairs2 = _strong_pairs()
    pairs2["p1"]["cells"]["C9"] = {"tokens": [_tok(1e-12)], "frames": 100}
    r2 = ra.decide_a2(_results(pairs2))
    assert r2["c9_identity"]["exact_zero"] is False


def test_cap_boundary_and_other_cells():
    pairs = _strong_pairs()
    for p in pairs.values():
        p["cells"]["C1"] = {"tokens": [_tok(2.0)], "frames": 239}  # below cap: kept
        p["cells"]["C3"] = {"tokens": [_tok(0.0)], "frames": 240}  # cap counted
    r = ra.decide_a2(_results(pairs))
    assert r["cells_median"]["C1"] == 2.0
    assert r["cap_excluded"]["C3"] == 15


def test_cell_dir_parsing():
    assert ra.expected_cell_dir("A2-C1-L12-a1.0") == "C1"
    assert ra.expected_cell_dir("A2-C2-L12-a0.5") == "C2"
    assert ra.expected_cell_dir("A2-C9-L12-a0.0") == "C9"
    assert ra.expected_cell_dir("A3-C1-L12-a1.0") is None     # A3 dirs refused
    assert ra.expected_cell_dir("A2-C1-L12-a0.5") is None     # alpha mismatch
    assert ra.expected_cell_dir("A2-C4-L12-a0.5") is None     # unknown cell here
    assert ra.expected_cell_dir("A2-C10-L0-a1.0") is None

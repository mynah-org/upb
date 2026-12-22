"""Pure tests for the Track C A3 decision module (DESIGN_A3 sec.8).

Covers experiments/prosody/a3_decide.py (pure stdlib) and the pure
cell-dir mapping helpers of reviews/20261222_a3impl/readout_a3.py
(worker deps deferred inside main(), so the module imports on the dev
machine). No torch, no GPU, no worker.

Run on the dev machine:
    python3 -m pytest -q tests/test_a3_decide.py tests/test_a3_steering.py
"""
import importlib.util
import json
from pathlib import Path

import pytest

from experiments.prosody.a3_decide import decide

REPO = Path(__file__).resolve().parents[1]

# SUPPORTED-like defaults: C1 median 1.2 = 30% of the 4.0 clean gap,
# S = 1.2-0.2 = 1.0, dose 0.6 < 1.2, nulls |0.1| <= 0.3, C5 > 0,
# A = 1.4-1.2-0.2 = 0 with C6-C1 = 0.2 > 0 (additive).
DEFAULT_DELTAS = {
    "C1": 1.2, "C2": 0.6, "C3": 0.2, "C4": 0.1, "C5": 1.0, "C6": 1.4,
    "C7": 0.1, "C8": 0.0, "C9": 0.0, "C10": -0.1, "C11": -0.5, "C12": 1.0,
}


def _tok(score, j=0):
    return {"filename": "x", "j": j, "status": "ok",
            "probe_frozen_score": float(score)}


def make_results(n=15, gap=4.0, deltas=None, omit=(), patch_status="applied",
                 c9_status="null_alpha0", frames=100, frames_by=None,
                 status_by=None):
    """Synthetic gate0a-style results dict with 1 token/pair (all token
    collapsing conventions coincide) unless a test overrides tokens."""
    deltas = {**DEFAULT_DELTAS, **(deltas or {})}
    frames_by = frames_by or {}
    status_by = status_by or {}
    pairs = {}
    for i in range(n):
        base = f"pair{i:02d}"
        gap_i = gap[i] if isinstance(gap, (list, tuple)) else gap
        cells = {}
        for cell, dflt in DEFAULT_DELTAS.items():
            if cell in omit:
                continue
            d = deltas[cell]
            d = d[i] if isinstance(d, (list, tuple)) else d
            ref = gap_i if cell == "C11" else 0.0
            status = status_by.get((cell, i),
                                   c9_status if cell == "C9" else patch_status)
            cells[cell] = {
                "tokens": [_tok(ref + d)],
                "patch_status": status,
                "frames": frames_by.get((cell, i), frames),
                "target_filename": base + ("__replace_nasal" if cell == "C11" else "__base"),
            }
        pairs[base] = {
            "target_js": [0],
            "clean_host": [_tok(0.0)],
            "clean_mod": [_tok(gap_i)],
            "cells": cells,
        }
    return {"thresholds": {}, "pairs": pairs}


def _reasons(report):
    return " ".join(report["reasons"])


# --- SUPPORTED / NEGATIVE ----------------------------------------------------

def test_supported_happy_path():
    report = decide(make_results())
    assert report["verdict"] == "SUPPORTED", report["reasons"]
    assert report["cells"]["C1"]["median"] == pytest.approx(1.2)
    assert report["clean_gap"]["median"] == pytest.approx(4.0)
    assert report["specificity"]["S_median"] == pytest.approx(1.0)
    assert report["specificity"]["n"] == 15
    assert report["dose"]["monotone_c2_lt_c1"] is True
    assert report["c5_corroboration"]["corroborates"] is True
    assert report["bootstrap"]["c1_median_ci95"][0] > 0
    assert report["bootstrap"]["specificity_S_ci95"][0] > 0
    assert report["c9_identity"]["exact_zero"] is True
    assert report["c9_identity"]["max_abs_delta"] == 0.0
    assert report["integrity"]["machinery_failed"] is False
    # Additivity: A = 0 within band and paired C6-C1 > 0 -> additive.
    assert report["additivity"]["A_median"] == pytest.approx(0.0)
    assert report["additivity"]["classification"] == "additive"
    json.dumps(report)  # plain JSON-serialisable dict


def test_negative_c1_nonpositive_nulls_intact():
    report = decide(make_results(deltas={
        "C1": -0.2, "C2": -0.5, "C3": 0.0, "C5": 0.0, "C6": -0.2,
        "C7": 0.05, "C10": 0.0}))
    assert report["verdict"] == "NEGATIVE", report["reasons"]
    assert report["cells"]["C1"]["median"] == pytest.approx(-0.2)
    assert report["integrity"]["machinery_failed"] is False


def test_negative_specificity_nonpositive():
    # C1 > 0 but the wrong donor does as well: S <= 0, nulls intact.
    report = decide(make_results(deltas={"C1": 1.2, "C3": 1.4, "C6": 2.6}))
    assert report["verdict"] == "NEGATIVE", report["reasons"]


# --- INCONCLUSIVE branches -----------------------------------------------------

def test_inconclusive_dose_reversal():
    report = decide(make_results(deltas={"C2": 1.5}))  # C2 >= C1
    assert report["verdict"] == "INCONCLUSIVE"
    assert "dose_non_monotone" in _reasons(report)


def test_inconclusive_c7_outside_null_band():
    report = decide(make_results(deltas={"C7": 1.0}))  # |1.0| > 0.25*1.2
    assert report["verdict"] == "INCONCLUSIVE"
    assert "c7_outside_null_band" in _reasons(report)


def test_inconclusive_c10_outside_null_band():
    report = decide(make_results(deltas={"C10": -0.9}))
    assert report["verdict"] == "INCONCLUSIVE"
    assert "c10_outside_null_band" in _reasons(report)


def test_inconclusive_c5_not_corroborating():
    report = decide(make_results(deltas={"C5": 0.0}))
    assert report["verdict"] == "INCONCLUSIVE"
    assert "c5_not_corroborating" in _reasons(report)


def test_inconclusive_ci_contains_zero():
    # C1 median +1.0 (8 of 15 pairs positive) but the pair-bootstrap CI
    # for the median (and S, with C3 == 0) straddles 0.
    c1 = [1.0] * 8 + [-1.0] * 7
    report = decide(make_results(deltas={"C1": c1, "C3": 0.0, "C2": 0.5,
                                         "C5": 0.8, "C6": 1.0}))
    assert report["cells"]["C1"]["median"] == pytest.approx(1.0)
    lo, hi = report["bootstrap"]["c1_median_ci95"]
    assert lo <= 0 <= hi, report["bootstrap"]
    assert report["verdict"] == "INCONCLUSIVE"
    assert "bootstrap_ci_contains_zero" in _reasons(report)


def test_inconclusive_c1_below_quarter_of_clean_gap():
    # Positive, specific, dosed, nulls intact -- but 0.5 < 25% of gap 4.0.
    report = decide(make_results(deltas={"C1": 0.5, "C2": 0.2, "C3": 0.0,
                                         "C5": 0.4, "C6": 0.5, "C7": 0.0,
                                         "C10": 0.0}))
    assert report["verdict"] == "INCONCLUSIVE"
    assert "below_25pct" in _reasons(report)


# --- machinery / integrity -----------------------------------------------------

def test_c9_nonzero_is_machinery_failed():
    report = decide(make_results(deltas={"C9": 0.5}))
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["integrity"]["machinery_failed"] is True
    assert report["c9_identity"]["exact_zero"] is False
    assert report["c9_identity"]["max_abs_delta"] == pytest.approx(0.5)
    assert "c9_identity_nonzero" in _reasons(report)


def test_applied_below_panel_is_machinery_failed():
    results = make_results(status_by={("C1", 3): "parity_inert"})
    report = decide(results)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["integrity"]["machinery_failed"] is True
    assert report["cells"]["C1"]["applied"] == 14
    assert "cell_applied_below_panel:C1:14/15" in _reasons(report)


def test_patched_status_alias_accepted():
    # Task wording "patch_status patched == qualifying pairs": the item
    # mode recorded as status must still read as applied.
    report = decide(make_results(patch_status="patched", c9_status="patched"))
    assert report["verdict"] == "SUPPORTED", report["reasons"]


def test_missing_cell_inconclusive():
    report = decide(make_results(omit=("C7",)))
    assert report["verdict"] == "INCONCLUSIVE"
    assert "missing_cell:C7" in _reasons(report)


def test_n_below_12_inconclusive():
    report = decide(make_results(n=8))
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["n_pairs"] == 8
    assert report["integrity"]["n_floor_ok"] is False
    assert "qualifying_n_below_12" in _reasons(report)


def test_cap_frame_excluded_and_counted():
    results = make_results(frames_by={("C1", 0): 240})
    report = decide(results)
    assert report["cells"]["C1"]["cap_excluded"] == 1
    assert report["cells"]["C1"]["n"] == 14
    assert report["cells"]["C1"]["applied"] == 15  # applied, then excluded
    assert report["per_pair_deltas"]["pair00"]["C1"] is None
    assert report["verdict"] == "SUPPORTED", report["reasons"]


def test_malformed_inputs_never_crash():
    for bad in ({}, {"pairs": {}}, {"pairs": []}, {"pairs": {"p": None}},
                {"pairs": {"p": {"cells": {"C1": None}}}}):
        report = decide(bad)
        assert report["verdict"] == "INCONCLUSIVE"
        json.dumps(report)


# --- additivity classifications --------------------------------------------------

def test_additivity_interference():
    # A = 0.5 - 1.2 - 0.2 = -0.9 < -0.25*1.2.
    report = decide(make_results(deltas={"C6": 0.5}))
    assert report["additivity"]["A_median"] == pytest.approx(-0.9)
    assert report["additivity"]["classification"] == "interference"
    assert report["verdict"] == "SUPPORTED"  # composition does not gate (a)-(f)


def test_additivity_dominance():
    # A ~ 0 (null partner) but paired C6-C1 == 0, not > 0: dominance.
    report = decide(make_results(deltas={"C3": 0.0, "C6": 1.2}))
    assert report["additivity"]["A_median"] == pytest.approx(0.0)
    assert report["additivity"]["classification"] == "dominance"


def test_missing_c6_blocks_composition_not_primary():
    report = decide(make_results(omit=("C6",)))
    assert report["additivity"]["classification"] is None
    assert report["verdict"] == "SUPPORTED", report["reasons"]


# --- token collapsing convention ---------------------------------------------------

def test_token_averaged_per_pair_convention_pinned():
    # Symmetric per-pair token means: clean host tokens {0, 10} (mean 5),
    # C1 tokens {2, 4} (mean 3) -> delta -2.0. (The asymmetric
    # cell-mean minus clean-first-token convention would give +2.0.)
    results = make_results()
    pair = results["pairs"]["pair00"]
    pair["clean_host"] = [_tok(0.0, j=0), _tok(10.0, j=1)]
    pair["cells"]["C1"]["tokens"] = [_tok(2.0, j=0), _tok(4.0, j=1)]
    report = decide(results)
    assert report["per_pair_deltas"]["pair00"]["C1"] == pytest.approx(-2.0)
    # Pooled descriptive median is over per-token deltas, not the mean.
    assert report["cells"]["C1"]["pooled_token_n_descriptive"] >= 16


def test_raw_dirname_cell_keys_normalised():
    results = make_results()
    for entry in results["pairs"].values():
        entry["cells"] = {f"A3-{c}-L12-a1.0": v
                          if c not in ("C2", "C4", "C9", "C10") else v
                          for c, v in entry["cells"].items()}
        # Fix the swapped layers/alphas to their locked dirs.
        cells = entry["cells"]
        cells["A3-C2-L12-a0.5"] = cells.pop("A3-C2-L12-a1.0")
        cells["A3-C4-L12-a0.5"] = cells.pop("A3-C4-L12-a1.0")
        cells["A3-C9-L12-a0.0"] = cells.pop("A3-C9-L12-a1.0")
        cells["A3-C10-L0-a1.0"] = cells.pop("A3-C10-L12-a1.0")
    report = decide(results)
    assert report["verdict"] == "SUPPORTED", report["reasons"]


# --- readout_a3 pure helpers + purity ----------------------------------------------

def _load_readout():
    path = REPO / "reviews/20261222_a3impl/readout_a3.py"
    spec = importlib.util.spec_from_file_location("readout_a3", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # must not run main() at import
    return mod


def test_readout_cell_dir_mapping_fail_closed():
    mod = _load_readout()
    assert mod.expected_cell_dir("A3-C1-L12-a1.0") == "C1"
    assert mod.expected_cell_dir("A3-C9-L12-a0.0") == "C9"
    assert mod.expected_cell_dir("A3-C10-L0-a1.0") == "C10"
    assert mod.expected_cell_dir("A3-C2-L12-a0.5") == "C2"
    # Layer/alpha mismatch, blocked C13, and foreign dirs refuse.
    assert mod.expected_cell_dir("A3-C1-L0-a1.0") is None
    assert mod.expected_cell_dir("A3-C2-L12-a1.0") is None
    assert mod.expected_cell_dir("A3-C13-L12-a1.0") is None
    assert mod.expected_cell_dir("PTPREFILL-GATE0B-L12-a1.0-host") is None
    assert mod.parse_cell_dir("A3-C10-L0-a1.0") == ("C10", 0, 1.0)
    assert callable(mod.main)


def test_a3_decide_is_pure_stdlib():
    src = (REPO / "experiments/prosody/a3_decide.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import numpy", "import torch",
                                    "from numpy", "from torch")), line
    readout_src = (REPO / "reviews/20261222_a3impl/readout_a3.py").read_text(encoding="utf-8")
    assert "import feat_candidates" not in readout_src.split("def main")[0]
    assert "import probe_fit" not in readout_src.split("def main")[0]

"""Pure tests for ES battery v4 helpers (no torch, no audio files).

Covers: frozen length bins, splice/pause/append length contracts, and the
v4 per-bin threshold selection (feasible vs tier-blocked vs control-blocked
vs insufficient-n). Mutation targets: tier gates ignored, control gates
ignored, min-n ignored, bin boundaries off by one.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "es_battery_v4", _REPO / "reviews/20261224_followup/es_battery_v4.py")
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)


def test_length_bin_boundaries():
    assert bt.length_bin(0) == 0
    assert bt.length_bin(130) == 0
    assert bt.length_bin(131) == 1
    assert bt.length_bin(164) == 1
    assert bt.length_bin(165) == 2
    assert bt.length_bin(10**6) == 2


def test_splice_excise_length_and_edges():
    x = np.concatenate([np.ones(1000, dtype=np.float32),
                        np.zeros(500, dtype=np.float32),
                        np.ones(1000, dtype=np.float32)])
    y = bt.splice_excise(x, 1000, 1500, sr=16000, fade_s=0.02)
    # excised 500 samples; fade bounded by excised//2 = 250, overlapped once
    assert len(y) == len(x) - 500 - 250
    assert np.allclose(y[:500], 1.0)
    assert np.allclose(y[-500:], 1.0)


def test_insert_pause():
    x = np.ones(1000, dtype=np.float32)
    y = bt.insert_pause(x, 400, pause_s=0.75, sr=16000)
    assert len(y) == 1000 + 12000
    assert np.all(y[400:400 + 12000] == 0)


def test_append_segment_length():
    x = np.ones(2000, dtype=np.float32)
    y = bt.append_segment(x, np.ones(1000, dtype=np.float32), sr=16000)
    assert len(y) == 3000


def _scores(hi, lo, n=30):
    return [hi] * n, [lo] * n


def test_v4_feasible_separated():
    pos, defect = _scores(0.9, 0.1)
    sel = bt.select_threshold_v4(pos, {"TRUNC_ONLY_30": (defect, 0.05)},
                                 {"PAUSE_INSERT": pos}, recall_min=0.9)
    assert sel["tau"] is not None
    assert sel["recall_at_tau"] == pytest.approx(1.0)


def test_v4_tier_gate_blocks():
    pos, _ = _scores(0.9, 0.1)
    bad_defect = [0.95] * 30  # always predicted complete -> FC=1 at any tau with recall
    sel = bt.select_threshold_v4(pos, {"TRUNC_ONLY_30": (bad_defect, 0.05)},
                                 {"PAUSE_INSERT": pos}, recall_min=0.9)
    assert sel["tau"] is None


def test_v4_control_gate_blocks():
    pos, defect = _scores(0.9, 0.1)
    bad_control = [0.05] * 30  # pause items never predicted complete
    sel = bt.select_threshold_v4(pos, {"TRUNC_ONLY_30": (defect, 0.05)},
                                 {"PAUSE_INSERT": bad_control}, recall_min=0.9)
    assert sel["tau"] is None


def test_v4_insufficient_tier_blocks():
    pos, defect = _scores(0.9, 0.1, n=30)
    sel = bt.select_threshold_v4(pos, {"TRUNC_ONLY_30": (defect[:10], 0.05)},
                                 {"PAUSE_INSERT": pos}, recall_min=0.9)
    assert sel["tau"] is None


def test_v4_zero_gate_blocks():
    pos, defect = _scores(0.9, 0.1)
    zero = [0.99] + [0.0] * 29  # one false-complete on silence over 30 -> FC 0.033 > 0
    sel = bt.select_threshold_v4(
        pos, {"TRUNC_ONLY_30": (defect, 0.05), "ZERO_AUDIO": (zero, 0.0)},
        {"PAUSE_INSERT": pos}, recall_min=0.9)
    assert sel["tau"] is None

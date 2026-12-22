"""Tests for the sec.67 H1 EOS readout decision branches (pure)."""
import importlib.util
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "h1_eos_readout", _REPO / "reviews" / "20261222_neon_h1" / "h1_eos_readout.py")
hr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hr)


def test_decide_branches():
    v, _ = hr.decide(-0.08, [-0.12, -0.04], 0.01)
    assert v == "PROMOTE-CANDIDATE-3000"
    v, _ = hr.decide(-0.08, [-0.12, -0.04], 0.06)
    assert v == "BIAS-TRADEOFF"
    v, _ = hr.decide(-0.01, [-0.03, 0.01], 0.02)
    assert v == "ABANDON-H1-AS-TRAINING-FIX"
    # CI includes 0 -> never PROMOTE even with point delta <= -0.05
    v, _ = hr.decide(-0.08, [-0.12, 0.01], 0.0)
    assert v == "INCONCLUSIVE"
    # PT premature between 0.03 and 0.05 -> no branch fires
    v, _ = hr.decide(-0.08, [-0.12, -0.04], 0.04)
    assert v == "INCONCLUSIVE"
    v, _ = hr.decide(None, None, None)
    assert v == "INCONCLUSIVE"


def test_panel_report_paired_delta():
    def rec(cls, tail=0.5, n=100, ratio=1.0):
        return {"cls": cls, "fired": True, "stop_frame": 50,
                "n_frames": n, "silent_tail_s": tail, "dur_ratio": ratio}
    d3a = {f"f{i}": rec("late") for i in range(10)}
    h1 = {f"f{i}": rec("good") for i in range(10)}
    h1["f0"] = rec("late")
    rep = hr.panel_report(d3a, h1, "late")
    assert rep["n_common_judged"] == 10
    assert rep["d3a_rate"] == 1.0 and rep["h1_rate"] == 0.1
    assert abs(rep["paired_delta"] - (-0.9)) < 1e-9
    assert rep["paired_delta_ci95"][1] < 0

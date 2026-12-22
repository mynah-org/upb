"""Pure tests for the H1 speech-bounds trim builder helpers
(experiments/r9/build_trim_manifests_sb.py): tail-energy guard rule and
fade-out. The trim decision itself is the sec.44 precedent `decide`
(tested with its own suite); here we pin the new H1-specific logic:
guard threshold semantics (loud tail -> verbatim, unknown -> verbatim)
and fade monotonicity/length preservation."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "experiments" / "r9"))
_spec = importlib.util.spec_from_file_location(
    "build_trim_manifests_sb", _REPO / "experiments" / "r9" / "build_trim_manifests_sb.py")
sb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb)


def test_tail_rel_db_values():
    assert sb.tail_rel_db(1.0, 1.0) == 0.0
    assert sb.tail_rel_db(0.1, 1.0) == pytest.approx(-20.0)
    assert sb.tail_rel_db(0.01, 1.0) == pytest.approx(-40.0)
    assert sb.tail_rel_db(None, 1.0) is None
    assert sb.tail_rel_db(0.0, 1.0) is None
    assert sb.tail_rel_db(1.0, 0.0) is None


def test_guard_verbatim_threshold():
    # strictly greater than guard_db -> verbatim; at/below -> trim allowed
    assert sb.guard_verbatim(-19.9, -20.0) is True
    assert sb.guard_verbatim(-20.0, -20.0) is False
    assert sb.guard_verbatim(-40.0, -20.0) is False
    assert sb.guard_verbatim(None, -20.0) is True  # unknown level: fail safe


def test_fade_out_preserves_length_and_fades_tail():
    x = np.full((1000, 2), 10000, dtype=np.int16)
    y = sb.apply_fade_out(x, sr=16000, fade_ms=25.0)  # 400 samples fade
    assert y.shape == x.shape
    assert int(y[0, 0]) == 10000            # head untouched
    assert int(y[599, 0]) == 10000          # before fade window
    assert int(y[-1, 0]) == 0               # raised cosine ends at 0
    mid = int(y[800, 0])
    assert 0 < mid < 10000                  # monotone-ish middle
    assert int(y[999, 0]) < int(y[800, 0]) < int(y[600, 0])


def test_fade_out_disabled_and_short_inputs():
    x = np.full((10, 1), 5000, dtype=np.int16)
    assert sb.apply_fade_out(x, 16000, 0.0) is x
    y = sb.apply_fade_out(x, 16000, 25.0)   # fade longer than signal: capped
    assert y.shape == x.shape
    assert int(y[-1, 0]) == 0


def test_rms_of():
    assert sb.rms_of(None) is None
    assert sb.rms_of(np.zeros((0, 1))) is None
    assert sb.rms_of(np.ones((4, 1))) == pytest.approx(1.0)
    assert sb.rms_of(np.array([[3.0], [4.0]])) == pytest.approx((25 / 2) ** 0.5)

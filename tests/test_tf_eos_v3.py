"""Pure tests for the TF v3 helpers in experiments/r9/next/tf_eos.py
(sec.64c paired Tend vs 0.5*Tend trim + silence continuation).

Mutation target: the failure modes are (a) accepting an unpreregistered
trim fraction or a silence continuation without a frac trim (the cell
would silently not be the paired differential), (b) an off-by-one in
the silence-relative logit indexing (the endpoint would read GT-side
logits), and (c) counting a censored/short run as firing or not firing.
"""
import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "tf_eos", _REPO / "experiments" / "r9" / "next" / "tf_eos.py")
tf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tf)


def test_parse_defaults_off():
    assert tf.parse_tf_v3_flags(["--cfg", "2"]) == (None, 0)
    assert tf.parse_tf_v3_flags(["--trim-content-end", "1"]) == (None, 0)
    assert tf.parse_tf_v3_flags(["--trim-content-end", "0"]) == (None, 0)


def test_parse_valid_cells():
    assert tf.parse_tf_v3_flags(
        ["--trim-frac", "1.0", "--silence-continue", "25"]) == (1.0, 25)
    assert tf.parse_tf_v3_flags(
        ["--trim-frac", "0.5", "--silence-continue", "25"]) == (0.5, 25)
    assert tf.parse_tf_v3_flags(["--trim-frac", "0.5"]) == (0.5, 0)
    assert tf.parse_tf_v3_flags(
        ["--trim-frac", "1.0", "--silence-continue", "0"]) == (1.0, 0)


@pytest.mark.parametrize("rest", [
    ["--trim-frac", "0.75"],
    ["--trim-frac", "0"],
    ["--trim-frac", "abc"],
    ["--trim-frac", "1.0", "--trim-frac", "0.5"],
    ["--silence-continue", "25"],
    ["--trim-content-end", "1", "--silence-continue", "25"],
    ["--trim-frac", "1.0", "--silence-continue", "-1"],
    ["--trim-frac", "1.0", "--silence-continue", "2.5"],
    ["--trim-frac", "1.0", "--trim-content-end", "1"],
])
def test_parse_refusals(rest):
    with pytest.raises(SystemExit):
        tf.parse_tf_v3_flags(rest)


def test_trim_length_hand_values():
    # Tend = 0.5*(2+3)*12.5 = 31.25 frames
    assert tf.trim_length(1.0, 2.0, 3.0) == 31
    assert tf.trim_length(0.5, 2.0, 3.0) == 16
    # Tend = 0.5*(4+4)*12.5 = 50 frames exactly
    assert tf.trim_length(1.0, 4.0, 4.0) == 50
    assert tf.trim_length(0.5, 4.0, 4.0) == 25


def test_silence_endpoint_indexing_and_firing():
    # exact[i] = i-20; trim_len=10 -> silence k at exact[10+k]
    logits = [float(i - 20) for i in range(30)]
    ep = tf.silence_endpoint(logits, 10)
    assert ep["window_censored"] is False
    assert ep["window_fired"] is True  # exact[22]=2 > -1 inside window
    assert ep["logit_silence_k3"] == -7.0   # exact[13]
    assert ep["logit_silence_k6"] == -4.0   # exact[16]
    assert ep["logit_silence_k12"] == 2.0   # exact[22]


def test_silence_endpoint_strict_threshold():
    # logit exactly -1.0 must NOT count as firing (strict > -1)
    logits = [-5.0] * 30
    logits[15] = -1.0
    ep = tf.silence_endpoint(logits, 10)
    assert ep["window_fired"] is False
    logits[16] = -0.999
    assert tf.silence_endpoint(logits, 10)["window_fired"] is True


def test_silence_endpoint_censored_short_run():
    logits = [-5.0] * 15  # ends before trim+13
    ep = tf.silence_endpoint(logits, 10)
    assert ep["window_censored"] is True
    assert ep["window_fired"] is False  # loop-end never counts as firing
    assert ep["logit_silence_k3"] == -5.0   # exact[13] exists
    assert ep["logit_silence_k6"] is None   # exact[16] absent
    assert ep["logit_silence_k12"] is None


def test_silence_endpoint_no_trim_is_null_not_zero():
    ep = tf.silence_endpoint([-5.0] * 30, None)
    assert ep["window_fired"] is None
    assert ep["window_censored"] is None
    assert ep["logit_silence_k3"] is None

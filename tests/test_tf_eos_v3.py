"""Pure tests for the TF v3 helpers in experiments/r9/next/tf_eos.py
(sec.64c paired Tend vs 0.5*Tend trim + silence continuation).

Mutation targets (incl. reviews/20261222_tfrev3 findings):
(a) accepting an unpreregistered trim fraction, a non-25 silence
length, an `=`-form spelling or a loose spelling — the run would
silently not be the paired differential cell; (b) an off-by-one in
the silence-relative logit indexing or window bounds — the endpoint
would read GT-side or free-tail logits; (c) counting a censored or
partial window as firing (F3: window_fired must be None there);
(d) labelling free-tail steps as silence-relative when the fed
silence is shorter than k.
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
    ["--trim-frac", "1"],
    ["--trim-frac", "01"],
    ["--trim-frac", "1e0"],
    ["--trim-frac", "+1.0"],
    ["--trim-frac", "0.50"],
    ["--trim-frac", "1.0", "--trim-frac", "0.5"],
    ["--trim-frac", "1.0", "--silence-continue", "25",
     "--silence-continue", "25"],
    ["--trim-frac=1.0"],
    ["--trim-frac", "1.0", "--silence-continue=25"],
    ["--trim-content-end=1"],
    ["--silence-continue", "25"],
    ["--trim-content-end", "1", "--silence-continue", "25"],
    ["--trim-frac", "1.0", "--silence-continue", "-1"],
    ["--trim-frac", "1.0", "--silence-continue", "2.5"],
    ["--trim-frac", "1.0", "--silence-continue", "3"],
    ["--trim-frac", "1.0", "--silence-continue", "26"],
    ["--trim-frac", "1.0", "--silence-continue", "025"],
    ["--trim-frac", "1.0", "--silence-continue", "+25"],
    ["--trim-frac", "1.0", "--trim-content-end", "1"],
    ["--trim-content-end", "01"],
    ["--trim-content-end", "true"],
    ["--trim-content-end", "1.0"],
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


def test_clip_trim_effective_length():
    assert tf.clip_trim(50, 50) == 50
    assert tf.clip_trim(30, 50) == 30
    assert tf.clip_trim(211, 130) == 130  # smoke pt__9217 overshoot case
    assert tf.clip_trim(131, 128) == 128


def test_silence_endpoint_indexing_and_firing():
    # exact[i] = i-20; trim_len=10, silence 25 -> silence k at exact[10+k]
    logits = [float(i - 20) for i in range(40)]
    ep = tf.silence_endpoint(logits, 10, 25)
    assert ep["window_censored"] is False
    assert ep["window_fired"] is True  # exact[22]=2 > -1 inside window
    assert ep["logit_silence_k3"] == -7.0   # exact[13]
    assert ep["logit_silence_k6"] == -4.0   # exact[16]
    assert ep["logit_silence_k12"] == 2.0   # exact[22]


def test_silence_endpoint_window_bounds_pinned():
    base = [-5.0] * 40
    # only the last window logit (trim+12) fires -> fired
    logits = list(base); logits[22] = 0.0
    assert tf.silence_endpoint(logits, 10, 25)["window_fired"] is True
    # only trim+13 (first post-window logit) fires -> not fired
    logits = list(base); logits[23] = 0.0
    assert tf.silence_endpoint(logits, 10, 25)["window_fired"] is False
    # only trim+0 (last GT-influenced logit) fires -> not fired
    logits = list(base); logits[10] = 0.0
    assert tf.silence_endpoint(logits, 10, 25)["window_fired"] is False
    # only the first silence logit (trim+1) fires -> fired
    logits = list(base); logits[11] = 0.0
    assert tf.silence_endpoint(logits, 10, 25)["window_fired"] is True


def test_silence_endpoint_strict_threshold():
    # logit exactly -1.0 must NOT count as firing (strict > -1)
    logits = [-5.0] * 40
    logits[15] = -1.0
    assert tf.silence_endpoint(logits, 10, 25)["window_fired"] is False
    logits[16] = -0.999
    assert tf.silence_endpoint(logits, 10, 25)["window_fired"] is True


def test_silence_endpoint_censored_short_run_unknown_not_fired():
    logits = [-5.0] * 15  # ends before trim+13
    ep = tf.silence_endpoint(logits, 10, 25)
    assert ep["window_censored"] is True
    assert ep["window_fired"] is None  # unknown, never counts as firing
    assert ep["logit_silence_k3"] == -5.0   # exact[13] exists
    assert ep["logit_silence_k6"] is None   # exact[16] absent
    assert ep["logit_silence_k12"] is None
    # a partial window containing a crossing is still censored/unknown (F3)
    logits[13] = -0.5
    ep = tf.silence_endpoint(logits, 10, 25)
    assert ep["window_censored"] is True
    assert ep["window_fired"] is None


def test_silence_endpoint_exact_boundary_lengths():
    # len == trim+13: full window, k12 present, uncensored
    ep = tf.silence_endpoint([-5.0] * 23, 10, 25)
    assert ep["window_censored"] is False
    assert ep["window_fired"] is False
    assert ep["logit_silence_k12"] == -5.0
    # len == trim+12: 11 window logits, censored, k12 absent
    ep = tf.silence_endpoint([-5.0] * 22, 10, 25)
    assert ep["window_censored"] is True
    assert ep["window_fired"] is None
    assert ep["logit_silence_k12"] is None
    # len == trim+1: empty segment
    ep = tf.silence_endpoint([-5.0] * 11, 10, 25)
    assert ep["window_censored"] is True
    assert ep["window_fired"] is None
    assert ep["logit_silence_k3"] is None


def test_silence_endpoint_short_silence_never_labels_free_tail():
    logits = [float(i - 20) for i in range(40)]
    ep = tf.silence_endpoint(logits, 10, 6)
    assert ep["logit_silence_k3"] == -7.0    # exact[13], silence-fed
    assert ep["logit_silence_k6"] == -4.0    # exact[16], silence-fed
    assert ep["logit_silence_k12"] is None   # exact[22] is free tail here
    assert ep["window_censored"] is True     # 6 silence frames < window 12
    assert ep["window_fired"] is None
    # no silence fed at all: everything null/censored
    ep = tf.silence_endpoint(logits, 10, 0)
    assert ep["window_fired"] is None
    assert ep["logit_silence_k3"] is None


def test_silence_endpoint_no_trim_is_null_not_zero():
    ep = tf.silence_endpoint([-5.0] * 40, None, 25)
    assert ep["window_fired"] is None
    assert ep["window_censored"] is None
    assert ep["logit_silence_k3"] is None

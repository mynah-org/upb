"""Regression cases of the calibrated identity rule used by the readouts (experiments/r9/next/identity_calib.py;
ledger D12-15). The reusable successor lives in STIT (stit.identity) with the same cases."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next"))
import identity_calib as C  # noqa: E402


def tok(post):
    return {"max_post": post, "max_post_floor": 0.001}


def setup_function(_):
    C.ONE_VS_REST, C.FEATURE = False, None


def test_case_a_token_without_the_positive_symbol_is_never_positive():
    """The defect: both symbols below the floor gave a ratio of zero, which passed any threshold below zero."""
    for mode in (False, True):
        C.ONE_VS_REST = mode
        assert C.feature(tok({}), ["q"], ["k"]) == C.NO_EVIDENCE                # deleted / empty window
        assert C.feature(tok({"s": 0.9}), ["q"], ["k"]) == C.NO_EVIDENCE        # another sound entirely
        assert C.feature(tok({"q": 0.0005, "k": 0.0004}), ["q"], ["k"]) == C.NO_EVIDENCE   # under the floor
    assert C.NO_EVIDENCE < -1e6                                                  # below every threshold a calibration can choose
    assert C.feature({"max_post": None}, ["q"], ["k"]) is None                   # no posteriors at all: not read


def test_case_the_two_class_ratio_is_blind_to_a_third_sound_and_one_against_the_rest_is_not():
    as_p = tok({"p": 0.85, "q": 0.05, "k": 0.002})
    assert C.feature(as_p, ["q"], ["k"]) > 0                                     # "q rather than k": accepts a p
    C.ONE_VS_REST = True
    assert C.feature(as_p, ["q"], ["k"]) < 0
    assert C.feature(tok({"q": 0.8, "k": 0.1, "p": 0.05}), ["q"], ["k"]) > 0


def test_the_named_feature_mode_reads_the_field_and_its_sign():
    C.FEATURE = "hf_share_db"
    assert C.feature({"hf_share_db": -3.0}, ["z"], ["s"]) == -3.0
    C.FEATURE = "-hf_share_db"
    assert C.feature({"hf_share_db": -3.0}, ["z"], ["s"]) == 3.0
    assert C.feature({}, ["z"], ["s"]) is None


def test_speaker_halves_are_stable_and_auc_handles_ties():
    assert C.half("kab-01") == C.half("kab-01") and {C.half(f"s{i}") for i in range(40)} == {0, 1}
    assert C.auc([1.0, 1.0], [1.0, 1.0]) == 0.5 and C.auc([2.0], [1.0]) == 1.0 and C.auc([], [1.0]) is None

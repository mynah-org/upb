#!/usr/bin/env python3
"""Pure tests for filter_extract.keep and bootstrap_ci feature/AUC/CI ports (synthetic rows only)."""
import bootstrap_ci as bc
import filter_extract as fe


def test_keep_strata():
    r = {"pair": "ɾ|r", "sym": "ɾ", "intervocalic_within_word": True, "postvocalic_utt": True}
    assert fe.keep(r, "ɾ|r", "intervocalic_within_word")
    assert not fe.keep(r, "β|b", "all")
    assert not fe.keep(r, "ɾ|r", "postnasal_utt")
    assert fe.keep({"pair": "ɾ|r"}, "ɾ|r", "all")


def test_feature_one_vs_rest_and_no_evidence():
    pos_row = {"max_post": {"ɾ": 0.8, "r": 0.1, "a": 0.05}, "max_post_floor": 0.001}
    v = bc.feature(pos_row, ["ɾ"])
    assert abs(v - (2.0794415)) < 1e-6  # log(0.8) - log(0.1)
    below = {"max_post": {"r": 0.9}, "max_post_floor": 0.001}  # POS absent -> below floor
    assert bc.feature(below, ["ɾ"]) == bc.NO_EVIDENCE
    assert bc.feature({"max_post": None}, ["ɾ"]) is None


def test_auc_and_threshold():
    assert bc.auc([3.0, 4.0], [0.0, 1.0]) == 1.0
    assert bc.auc([0.0, 1.0], [3.0, 4.0]) == 0.0
    assert bc.auc([1.0], [1.0]) == 0.5  # tie
    assert bc.best_threshold([2.0, 3.0], [0.0, 1.0]) == 2.0


def test_pct_ci():
    assert bc.pct_ci([float(i) for i in range(100)]) == [2.0, 97.0]
    assert bc.pct_ci([]) == [None, None]


def test_half_rule_matches_identity_calib():
    import hashlib
    for sp in ("de-4542", "es-10827", "x"):
        expect = int(hashlib.sha256(("identity-calib:" + sp).encode()).hexdigest(), 16) % 2
        assert bc.half_of(sp) == expect == fe.half_of(sp)

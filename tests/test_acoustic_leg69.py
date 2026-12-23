"""Pure tests for the sec.69 acoustic-leg decision (decide) and phone-pair
logic (pair_phones with a stub stit) in
reviews/20261223_a2acoustic/acoustic_leg.py.

Mutation targets: calibration sign flips, SUPPORTED gates weakened
(CI side, sign-count threshold), coverage gate bypassed, dose reported
as gated, context damage hidden.
"""
import importlib.util
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "acoustic_leg", _REPO / "reviews" / "20261223_a2acoustic" / "acoustic_leg.py")
al = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(al)


def _rec(M, ctx=-1.0):
    return {"M": M, "context": ctx}


def _pair(ch=-1.0, cm=1.0, c9=-1.0, c2=0.0, c1=1.0, c3=-0.8):
    return {"clean_host": _rec(ch), "clean_mod": _rec(cm), "C9": _rec(c9),
            "C2": _rec(c2), "C1": _rec(c1), "C3": _rec(c3)}


def _records(n=15, **kw):
    return {f"p{i}": _pair(**kw) for i in range(n)}


def test_supported_acoustic():
    r = al.decide(_records())
    assert r["verdict"] == "SUPPORTED-acoustic"
    assert r["calibration"]["mod_positive"] == 15
    assert r["paired"]["C1_minus_C9"]["sign_positive"] == 15
    assert r["dose_monotone_descriptive"] is True


def test_calibration_failure_inconclusive():
    # clean anchors do not separate (mod median negative) -> measurer gate
    r = al.decide(_records(cm=-1.0))
    assert r["verdict"] == "INCONCLUSIVE"
    assert "INCONCLUSIVE-measurer-calibration" in r["reasons"]


def test_coverage_gate():
    recs = _records()
    for i in range(8):
        recs[f"p{i}"]["C1"] = None
    r = al.decide(recs)
    assert r["verdict"] == "INCONCLUSIVE"
    assert "INCONCLUSIVE-coverage" in r["reasons"]


def test_negative_when_c1_equals_c9():
    r = al.decide(_records(c1=-1.0))
    assert r["verdict"] == "NEGATIVE-acoustic"


def test_specificity_failure_not_supported():
    # C3 as strong as C1 -> S ~ 0 -> not SUPPORTED (and not NEGATIVE: C1 effect present)
    r = al.decide(_records(c3=1.0))
    assert r["verdict"] == "INCONCLUSIVE"


def test_pair_phones_single_substitution_and_refusals():
    stit = {"expected_phones": lambda w: list(w),
            "map_phones": lambda ph, voc: {
                "ids": [voc.get(p) for p in ph],
                "unmapped": [p for p in ph if p not in voc],
                "dropped": [], "collapsed": []}}
    voc = {"a": 1, "b": 2, "c": 3}
    got, why = al.pair_phones(stit, voc, "ab", "ac")
    assert got is not None and got[2] == 1 and why is None
    got, why = al.pair_phones(stit, voc, "ab", "abc")
    assert got is None and why == "length_mismatch"
    got, why = al.pair_phones(stit, voc, "ab", "xy")
    assert got is None and why == "unmapped_phones"
    got, why = al.pair_phones(stit, voc, "ab", "ba")
    assert got is None and why == "diff_count_2"


def _c69c(**kw):
    ctl = {"muffled_median": 0.0, "random_median": 0.0}
    nt = {f"p{i}": 0.0 for i in range(15)}
    return al.decide69c(_records(**kw), controls=ctl, nontarget_dM=nt,
                        anchor_in_real_iqr=True)


def test_viterbi_phone_index_convention_regression():
    """Regression for the 2026-12-23 state-encoding bug: STIT
    viterbi_states returns label positions (-1 blank, 0..L-1 phone
    index); consumers must test s == j, not extended-state 2j+1."""
    import numpy as np
    lp = np.zeros((6, 5))  # T=6 frames, vocab 5 (blank=0, never a target)
    lp[1, 2] = 1.0         # frame1: host phone id 2 strong
    lp[2, 2] = 1.0
    lp[4, 3] = 1.0         # frame4: mod phone id 3 strong
    paths = [[-1, 0, 0, 1, 2, -1], [-1, 0, 0, 1, 2, -1]]
    stit = {"viterbi_states": lambda lp_, ids, blank: paths.pop(0)}
    out, why = al.measure_wav(lp, stit, [2, 1, 4], [3, 1, 4], 0, 0)
    assert why is None
    # hostspan for j=0: frames 1,2 -> mean(lp[t,mod=3]-lp[t,host=2]) = -1.0
    assert out["M_hostspan"] == -1.0
    # total-LL path score uses phone-index mapping (blank at -1)
    manual = float(lp[0, 0] + lp[1, 2] + lp[2, 2] + lp[3, 1] + lp[4, 4] + lp[5, 0])
    assert al._path_score(lp, [-1, 0, 0, 1, 2, -1], [2, 1, 4], 0) == manual


def test_sec69c_all_gates_supported():
    r = _c69c()
    assert r["verdict"] == "SUPPORTED-acoustic"
    assert r["calibration"]["G_ac"] == 2.0


def test_sec69c_random_notrun_descriptive_only():
    nt = {f"p{i}": 0.0 for i in range(15)}
    r = al.decide69c(_records(), controls={"muffled_median": 0.0,
                                           "random_median": None},
                     nontarget_dM=nt, anchor_in_real_iqr=True)
    assert r["verdict"] == "INCONCLUSIVE"
    assert "descriptive_pass_random_control_not_run" in r["reasons"]


def test_sec69c_negative_by_equivalence_bound():
    r = _c69c(c1=-1.0)
    assert r["verdict"] == "NEGATIVE-acoustic"
    assert "equivalence_bound_0.20G" in r["reasons"]


def test_sec69c_ci_including_zero_is_not_negative():
    recs = _records()
    for i, p in enumerate(sorted(recs)):
        recs[p]["C1"] = _rec(1.0 if i % 2 == 0 else -3.0)
    r = al.decide69c(recs, controls={"muffled_median": 0.0, "random_median": 0.0},
                     nontarget_dM={f"p{i}": 0.0 for i in range(15)},
                     anchor_in_real_iqr=True)
    assert r["verdict"] == "INCONCLUSIVE"


def test_sec69c_anchor_iqr_gate_and_muffled_control():
    nt = {f"p{i}": 0.0 for i in range(15)}
    r = al.decide69c(_records(), controls={"muffled_median": 0.0,
                                           "random_median": 0.0},
                     nontarget_dM=nt, anchor_in_real_iqr=False)
    assert r["verdict"] == "INCONCLUSIVE"
    assert "INCONCLUSIVE-measurer-calibration" in r["reasons"]
    r = al.decide69c(_records(), controls={"muffled_median": 1.0,
                                           "random_median": 0.0},
                     nontarget_dM=nt, anchor_in_real_iqr=True)
    assert r["verdict"] == "INCONCLUSIVE"
    assert r["gates"]["muffled_control"] is False

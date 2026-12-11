"""Tests of the accessibility verdict rule (experiments/r9/next/access_gate.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next"))
import access_gate as ag  # noqa: E402

C = lambda r, fa: {"recall": r, "false_alarm": fa, "n_marked": 100, "n_plain": 100}     # noqa: E731
DRIFT = {"false_alarm": 0.02, "n_plain": 60, "recall": 0.95, "n_marked": 60}
SIM = {"to_host_prompt": 0.60, "to_donor_speakers": 0.20}


def v(donor=C(0.75, 0.05), host=C(0.72, 0.05), gap_ci=(-0.04, 0.08), ref=C(0.76, 0.05), drift=DRIFT, sim=SIM, **kw):
    return ag.verdict(donor, host, gap_ci=list(gap_ci) if gap_ci else None, reference_donor=ref, drift=drift, similarity=sim, **kw)


def test_accessible_needs_the_whole_interval_below_the_margin():
    assert v()["status"] == "ACCESSIBLE"
    assert v(gap_ci=(-0.05, 0.12))["status"] == "NOT_ESTABLISHED"           # contains zero, but zero is not equivalence
    assert v(host=C(0.40, 0.05), gap_ci=(0.25, 0.45))["status"] == "REDUCED"


def test_a_degraded_donor_is_reported_before_any_gap():
    r = v(donor=C(0.45, 0.05), host=C(0.44, 0.05), gap_ci=(-0.05, 0.06))   # tiny gap, donor collapsed
    assert r["status"] == "DONOR_DEGRADED" and r["donor_drop_vs_reference"] == 0.31
    assert v(ref=None)["status"] == "INCONCLUSIVE"


def test_false_alarm_counts_against_access():
    r = v(donor=C(0.90, 0.40), host=C(0.88, 0.40), ref=C(0.76, 0.05))      # recall high, net 0.50 against a reference of 0.71
    assert r["status"] == "DONOR_DEGRADED"
    assert v(host={"recall": 0.7, "false_alarm": None, "n_marked": 100, "n_plain": 0})["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("drift,sim,word", [
    (None, SIM, "not bounded"), ({**DRIFT, "n_plain": 5}, SIM, "false_alarm not measured"), ({**DRIFT, "false_alarm": 0.3}, SIM, "false alarm on real"),
    ({**DRIFT, "recall": 0.5}, SIM, "recall on real"), (DRIFT, None, "similarity"), (DRIFT, {"to_host_prompt": 0.3, "to_donor_speakers": 0.3}, "not kept"),
])
def test_unvalidated_measurement_is_inconclusive_whatever_the_recall(drift, sim, word):
    r = v(drift=drift, sim=sim)
    assert r["status"] == "INCONCLUSIVE" and any(word in x for x in r["reasons"])


def test_missing_interval_is_inconclusive_and_margins_are_parameters():
    assert v(gap_ci=None)["status"] == "INCONCLUSIVE"
    assert v(gap_ci=(-0.05, 0.12), max_gap=0.15)["status"] == "ACCESSIBLE"


# ---- regressions from the final review (2026-12-11)
def test_no_access_verdict_without_an_acquired_contrast_or_with_marked_plain_twins():
    flat = C(0.06, 0.05)
    assert v(donor=flat, host=flat, ref=flat, gap_ci=(-0.03, 0.03))["status"] == "NOT_ACQUIRED"
    r = v(donor=C(0.65, 0.05), host=C(0.98, 0.45), ref=C(0.66, 0.05), gap_ci=(0.04, 0.095))
    assert r["status"] == "INCONCLUSIVE" and "false alarm above" in r["reasons"][0]


def test_intervals_and_numbers_are_validated():
    assert v(gap_ci=(0.25, 0.05))["status"] == "INCONCLUSIVE"                      # reversed
    assert v(gap_ci=(0.05, 0.08))["status"] == "INCONCLUSIVE"                      # does not contain the point gap (0.03)
    assert v(gap_ci=(float("nan"), 0.05))["status"] == "INCONCLUSIVE"
    assert v(ref={"recall": 0.76, "n_marked": 100})["status"] == "INCONCLUSIVE"    # a reference without a false alarm has no net value
    assert v(donor={**C(0.75, 0.05), "n_plain": 1})["status"] == "INCONCLUSIVE"
    assert v(drift={**DRIFT, "recall": float("nan")})["status"] == "INCONCLUSIVE"
    assert v(sim={"to_host_prompt": 0.15, "to_donor_speakers": 0.05})["status"] == "INCONCLUSIVE"   # a margin over noise is not a kept voice

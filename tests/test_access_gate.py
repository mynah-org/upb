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

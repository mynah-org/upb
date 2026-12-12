"""Cycle verdicts from joint tables (experiments/nc1/verdicts.py): the fail-closed rules, on synthetic tables and on
the stored tables of cycle NC1."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "experiments", "nc1"))
import verdicts as V  # noqa: E402


def row(n=150, marked=0, ident=0, both=0, twin=24, twin_marked=0):
    return {"target_read": n, "target_scored": n, "marked": marked, "decoded_identity": ident, "marked_and_identity": both,
            "twin_read": twin, "twin_scored": twin, "twin_marked": twin_marked, "twin_decoded_twin": twin}


def plan(control="A"):
    return {"capabilities": {"A": {"table": "zx", "contrast": "zˤ|z", "kind": "joint", "acquired_min": 100, "spread": 18, "absent_arm": "B",
                                   "coverage_min": 0.9, "twin_false_alarm_max": 0.15, "twin_preserved_min": 0.75},
                             "B": {"table": "hx", "contrast": "ħ|h|ħ", "kind": "margin", "acquired_min": 0.60, "absent_max": 0.40, "control_arm": control}},
            "arms": {"A": {"has": ["A"]}, "B": {"has": ["B"]}, "AB": {"has": ["A", "B"], "retains": "A"}, "BA": {"has": ["A", "B"], "retains": "B"}}}


def tables(a_margin_marked=10):
    zx = {"systems": {"A": {"zˤ|z": row(marked=135, ident=122, both=110)}, "B": {"zˤ|z": row(marked=5, ident=121, both=5)},
                      "AB": {"zˤ|z": row(marked=112, ident=123, both=89)}, "BA": {"zˤ|z": row(marked=136, ident=129, both=116)}}}
    hx = {"systems": {"A": {"ħ|h|ħ": row(n=72, marked=a_margin_marked, twin=31, twin_marked=2)}, "B": {"ħ|h|ħ": row(n=72, marked=70, twin=31)},
                      "AB": {"ħ|h|ħ": row(n=72, marked=70, twin=31, twin_marked=5)}, "BA": {"ħ|h|ħ": row(n=72, marked=63, twin=31, twin_marked=7)}}}
    return {"zx": zx, "hx": hx}


def test_rules_give_the_expected_verdicts_when_both_evaluators_pass_their_controls():
    out = V.judge(plan(), tables(a_margin_marked=10))          # A-only reads "absent" for B: 10/72 - 2/31 = 0.07
    assert out["evaluators"]["B"]["status"] == "SUPPORTED" and out["evaluators"]["A"]["absent_level"] == 5
    arms = out["arms"]
    assert arms["A"]["A"]["verdict"] == "ACQUIRED" and arms["A"]["B"]["verdict"] == "ABSENT"
    assert arms["B"]["A"]["verdict"] == "ABSENT" and arms["B"]["B"]["verdict"] == "ACQUIRED"
    assert arms["AB"]["A"]["verdict"] == "PARTIAL" and arms["BA"]["B"]["verdict"] == "RETAINED"
    assert arms["BA"]["A"]["verdict"] == "ACQUIRED"


def test_case_evaluator_that_fails_its_control_gives_no_verdict_for_that_capability():
    """Cycle NC1, rule 2: the arm that never saw the capability read 0.70. Every statement about it is UNSUPPORTED,
    including the ones whose numbers look like a success."""
    out = V.judge(plan(), tables(a_margin_marked=67))          # 67/72 - 2/31 = 0.87 > 0.40
    assert out["evaluators"]["B"]["status"] == V.UNSUPPORTED and "never trained" in out["evaluators"]["B"]["reason"]
    assert {arm: v["B"]["verdict"] for arm, v in out["arms"].items()} == {a: V.UNSUPPORTED for a in ("A", "B", "AB", "BA")}
    assert out["arms"]["AB"]["A"]["verdict"] == "PARTIAL"      # the other capability is still judged


def test_no_control_arm_means_unsupported_not_assumed_valid():
    p = plan(control=None)
    assert V.judge(p, tables())["evaluators"]["B"]["status"] == V.UNSUPPORTED
    p2 = plan(); p2["capabilities"]["A"].pop("absent_arm")
    assert V.judge(p2, tables())["evaluators"]["A"]["status"] == V.UNSUPPORTED


def test_case_marking_alone_is_never_a_verdict():
    t = tables()
    t["zx"]["systems"]["AB"]["zˤ|z"]["marked_and_identity"] = None          # a table that holds only the marking
    out = V.judge(plan(), t)
    assert out["arms"]["AB"]["A"]["verdict"] == V.INCONCLUSIVE and "marking alone" in out["arms"]["AB"]["A"]["reason"]
    assert out["arms"]["AB"]["A"]["marked"] == 112


def test_impossible_counts_are_refused():
    for field, bad in (("marked", 151), ("marked_and_identity", 151), ("decoded_identity", 151)):
        t = tables(); t["zx"]["systems"]["A"]["zˤ|z"][field] = bad
        with pytest.raises(ValueError):
            V.judge(plan(), t)
    t = tables(); t["zx"]["systems"]["A"]["zˤ|z"].update({"marked": 50, "marked_and_identity": 60})
    with pytest.raises(ValueError):
        V.judge(plan(), t)


def test_margin_needs_both_denominators():
    assert V.margin(row(n=72, marked=70, twin=0)) is None and V.margin({}) is None
    assert V.margin(row(n=72, marked=36, twin=31, twin_marked=0)) == pytest.approx(0.5)


def test_stored_tables_of_cycle_nc1_reproduce_the_readout():
    d = os.path.join(HERE, "..", "reviews", "20261212_nc1", "tables")
    zx, hx = (os.path.join(d, f"c2_{n}_20261212T155657Z.json") for n in ("zx", "hx"))
    if not (os.path.exists(zx) and os.path.exists(hx)):
        pytest.skip("stored tables not present")
    p = json.load(open(os.path.join(HERE, "..", "experiments", "nc1", "plan_nc1.json"), encoding="utf-8"))
    t = {"zx": json.load(open(zx, encoding="utf-8")), "hx": json.load(open(hx, encoding="utf-8"))}
    with pytest.raises(ValueError):                              # the historical plan has no gates: refused for a new readout
        V.judge(p, t)
    out = V.judge(p, t, legacy_count_only=True)
    assert out["scope"].startswith("COUNT ONLY") and out["schema"] == "upb-cycle-verdicts/2-legacy-count-only"
    assert out["evaluators"]["B"]["status"] == V.UNSUPPORTED and out["evaluators"]["B"]["control_margin"] == pytest.approx(0.7047, abs=1e-3)
    a = {arm: (v["A"]["verdict"], v["A"]["value"]) for arm, v in out["arms"].items() if v["A"]["value"] is not None}
    assert a["A"] == ("ACQUIRED", 110) and a["B"] == ("ABSENT", 5) and a["AB"] == ("PARTIAL", 89)
    assert a["CA"] == ("RETAINED", 130) and a["AR"] == ("RETAINED", 107) and a["BA"] == ("ACQUIRED", 116)


# --- regression cases from the independent code review of 2026-12-13 ------------------------------------------------
def test_case_a_count_below_the_never_trained_arm_is_absent_not_partial():
    """The rule was two-sided: with the never-trained arm at 25, an arm at 0 was 'PARTIAL' or 'present without its rows'."""
    t = tables()
    t["zx"]["systems"]["B"]["zˤ|z"].update({"marked": 30, "marked_and_identity": 25})      # the absent level is 25
    t["zx"]["systems"]["AB"]["zˤ|z"].update({"marked": 2, "marked_and_identity": 0})
    t["zx"]["systems"]["X"] = {"zˤ|z": row(marked=1, ident=100, both=0)}
    p = plan(); p["arms"]["X"] = {"has": []}
    out = V.judge(p, t)
    assert out["arms"]["AB"]["A"]["verdict"] == "FORGOTTEN" and out["arms"]["X"]["A"]["verdict"] == "ABSENT"


def test_case_a_joint_measure_whose_control_arm_reads_present_is_unsupported():
    t = tables()
    t["zx"]["systems"]["B"]["zˤ|z"].update({"marked": 120, "marked_and_identity": 95})     # the never-trained arm reads 95 of a 100 threshold
    out = V.judge(plan(), t)
    assert out["evaluators"]["A"]["status"] == V.UNSUPPORTED
    assert {v["A"]["verdict"] for v in out["arms"].values()} == {V.UNSUPPORTED}


def test_nothing_read_is_no_measurement_and_unknown_kinds_are_refused():
    t = tables()
    t["zx"]["systems"]["AB"]["zˤ|z"] = row(n=0, marked=0, ident=0, both=0)                 # scoring failed: zero tokens
    out = V.judge(plan(), t)
    assert out["arms"]["AB"]["A"]["verdict"] == V.INCONCLUSIVE and out["arms"]["AB"]["A"]["value"] is None
    t["zx"]["systems"]["B"]["zˤ|z"] = row(n=0)                                              # ... and for the control arm
    assert V.judge(plan(), t)["evaluators"]["A"]["status"] == V.UNSUPPORTED
    p = plan(); p["capabilities"]["A"]["kind"] = "Joint"
    with pytest.raises(ValueError):
        V.judge(p, tables())


def test_more_impossible_counts_are_refused_and_a_margin_without_counts_is_none():
    for change in ({"twin_marked": 30}, {"marked": -1}, {"target_scored": 151}, {"marked": 100, "decoded_identity": 50, "marked_and_identity": 60}):
        t = tables(); t["zx"]["systems"]["A"]["zˤ|z"].update(change)
        with pytest.raises(ValueError):
            V.judge(plan(), t)
    r = row(n=72, marked=36, twin=31); r["twin_marked"] = None
    assert V.margin(r) is None


# --- boundary cases named by the follow-up review (each kills a mutation that the tests above let live) --------------
def test_boundaries_of_the_absence_rule_the_control_check_and_the_denominators():
    t = tables()
    t["zx"]["systems"]["B"]["zˤ|z"].update({"marked": 30, "marked_and_identity": 25})      # absent level 25, spread 18
    t["zx"]["systems"]["A"]["zˤ|z"].update({"marked": 2, "marked_and_identity": 0})        # a HAS arm far below the absent level
    assert V.judge(plan(), t)["arms"]["A"]["A"]["verdict"] == "NOT_ACQUIRED"               # (two-sided rule: PARTIAL)
    t = tables()
    t["zx"]["systems"]["B"]["zˤ|z"].update({"marked": 90, "marked_and_identity": 82})      # 82 + 18 == 100: exactly at the threshold
    assert V.judge(plan(), t)["evaluators"]["A"]["status"] == V.UNSUPPORTED
    t["zx"]["systems"]["B"]["zˤ|z"].update({"marked": 90, "marked_and_identity": 81})      # 81 + 18 < 100
    assert V.judge(plan(), t)["evaluators"]["A"]["status"] == "SUPPORTED"
    t = tables()
    t["zx"]["systems"]["AB"]["zˤ|z"].update({"target_scored": 0, "marked": 0, "marked_and_identity": 0})    # read, but nothing scored
    assert V.judge(plan(), t)["arms"]["AB"]["A"]["verdict"] == V.INCONCLUSIVE
    r = row(n=72, twin=31); r["marked"] = None
    assert V.margin(r) is None
    for bad in ({"twin_scored": 30, "twin_read": 24}, {"marked": float("nan")}, {"marked_and_identity": True}):
        t = tables(); t["zx"]["systems"]["A"]["zˤ|z"].update(bad)
        with pytest.raises(ValueError):
            V.judge(plan(), t)
    t = tables(); t["zx"]["systems"]["A"]["zˤ|z"]["some_summary"] = -0.05                 # not a count: allowed
    V.judge(plan(), t)
    for change in ({"spread": -30}, {"acquired_min": 0}):
        p = plan(); p["capabilities"]["A"].update(change)
        with pytest.raises(ValueError):
            V.judge(p, tables())
    p = plan(); p["capabilities"]["B"]["absent_max"] = 0.7
    with pytest.raises(ValueError):
        V.judge(p, tables())


# --- independent adversarial review of 2026-12-13 (finding U-06, U-07) ------------------------------------------------
def test_case_a_joint_count_with_every_twin_marked_or_two_thirds_coverage_is_not_a_success():
    """The reviewer's probe: 100 joint tokens of 100 scored (150 read) and all 24 plain twins marked read ACQUIRED
    and RETAINED. A count is not a verdict without the twin and the coverage."""
    bad_twin = {"target_read": 150, "target_scored": 150, "marked": 120, "decoded_identity": 130, "marked_and_identity": 110,
                "twin_read": 24, "twin_scored": 24, "twin_marked": 24, "twin_decoded_twin": 0}
    t = tables(); t["zx"]["systems"]["A"]["zˤ|z"] = dict(bad_twin); t["zx"]["systems"]["AB"]["zˤ|z"] = dict(bad_twin)
    out = V.judge(plan(), t)["arms"]
    for arm, count_verdict in (("A", "ACQUIRED"), ("AB", "RETAINED")):
        e = out[arm]["A"]
        assert e["verdict"] == V.TWIN_DAMAGED and e["count_verdict"] == count_verdict and e["gates"]["twin_false_alarm"] == 1.0
    low_cov = {**bad_twin, "target_scored": 100, "marked": 100, "decoded_identity": 100, "marked_and_identity": 100, "twin_marked": 0, "twin_decoded_twin": 24}
    t["zx"]["systems"]["A"]["zˤ|z"] = low_cov
    e = V.judge(plan(), t)["arms"]["A"]["A"]
    assert e["verdict"] == V.INCONCLUSIVE and e["count_verdict"] == "ACQUIRED" and e["gates"]["target_coverage"] == pytest.approx(0.6667, abs=1e-3)


def test_case_each_gate_decides_at_its_threshold_and_missing_twin_counts_are_inconclusive():
    def verdict(**change):
        r = {"target_read": 150, "target_scored": 150, "marked": 120, "decoded_identity": 130, "marked_and_identity": 110,
             "twin_read": 100, "twin_scored": 100, "twin_marked": 15, "twin_decoded_twin": 75}
        r.update(change)
        t = tables(); t["zx"]["systems"]["A"]["zˤ|z"] = r
        return V.judge(plan(), t)["arms"]["A"]["A"]["verdict"]
    assert verdict() == "ACQUIRED"                                            # exactly at the three bars
    assert verdict(twin_marked=16) == V.TWIN_DAMAGED and verdict(twin_decoded_twin=74) == V.TWIN_DAMAGED
    assert verdict(target_scored=134, marked=110, decoded_identity=120) == V.INCONCLUSIVE   # 134 / 150 < 0.9
    assert verdict(target_scored=135, marked=110, decoded_identity=120) == "ACQUIRED"
    assert verdict(twin_scored=89, twin_marked=5) == V.INCONCLUSIVE
    for missing in ("twin_marked", "twin_decoded_twin", "twin_scored"):
        assert verdict(**{missing: None}) == V.INCONCLUSIVE, missing
    assert verdict(twin_read=0, twin_scored=0, twin_marked=0, twin_decoded_twin=0) == V.INCONCLUSIVE
    assert verdict(marked_and_identity=60, marked=60, twin_marked=40) == V.TWIN_DAMAGED     # a PARTIAL count with a damaged twin
    assert verdict(marked_and_identity=5, marked=5, twin_marked=40) == "NOT_ACQUIRED"       # nothing acquired: the name stays, the twin's state is beside it
    assert verdict(marked_and_identity=5, marked=5, target_scored=100) == V.INCONCLUSIVE    # but too little measured is never ABSENT / NOT_ACQUIRED


def test_case_a_plan_without_gates_or_with_unusable_thresholds_is_refused():
    for drop in V.GATES:
        p = plan(); del p["capabilities"]["A"][drop]
        with pytest.raises(ValueError):
            V.judge(p, tables())
    for cap, key, bad in (("A", "spread", None), ("A", "spread", -1), ("A", "acquired_min", True), ("A", "acquired_min", 0), ("A", "acquired_min", float("inf")),
                          ("A", "coverage_min", 1.5), ("A", "twin_false_alarm_max", float("nan")), ("A", "twin_preserved_min", "0.7"),
                          ("B", "absent_max", 2.0), ("B", "acquired_min", 3.0), ("B", "absent_max", True), ("B", "acquired_min", None), ("B", "absent_max", -1.5)):
        p = plan(); p["capabilities"][cap][key] = bad
        with pytest.raises(ValueError):
            V.judge(p, tables())
    p = plan(); p["capabilities"]["B"].update(absent_max=0.6, acquired_min=0.6)
    with pytest.raises(ValueError):
        V.judge(p, tables())


# --- verification review of the fixes above (2026-12-13) -----------------------------------------------------------------
def gated(**change):
    r = {"target_read": 150, "target_scored": 150, "marked": 120, "decoded_identity": 130, "marked_and_identity": 110,
         "twin_read": 100, "twin_scored": 100, "twin_marked": 5, "twin_decoded_twin": 90}
    r.update(change)
    return r


def test_case_the_control_arm_must_be_measured_or_the_evaluator_is_unsupported():
    t = tables(); t["zx"]["systems"]["B"]["zˤ|z"] = gated(target_scored=1, marked=0, decoded_identity=0, marked_and_identity=0, twin_scored=1, twin_marked=0, twin_decoded_twin=1)
    out = V.judge(plan(), t)
    assert out["evaluators"]["A"]["status"] == V.UNSUPPORTED and "not measured enough" in out["evaluators"]["A"]["reason"]
    assert all(v["A"]["verdict"] == V.UNSUPPORTED for v in out["arms"].values())
    t["zx"]["systems"]["B"]["zˤ|z"] = gated(marked=5, decoded_identity=121, marked_and_identity=5, twin_scored=None)   # the control's twin not measured
    assert V.judge(plan(), t)["evaluators"]["A"]["status"] == V.UNSUPPORTED


def test_case_gates_that_cannot_refuse_are_refused_and_count_only_mode_is_its_own_schema():
    for key, bad in (("coverage_min", 0), ("coverage_min", 0.0), ("twin_preserved_min", 0), ("twin_false_alarm_max", 1), ("twin_false_alarm_max", 1.0), ("coverage_min", -0.1)):
        p = plan(); p["capabilities"]["A"][key] = bad
        with pytest.raises(ValueError):
            V.judge(p, tables())
    with pytest.raises(ValueError):                                # a plan WITH gates is never judged count-only
        V.judge(plan(), tables(), legacy_count_only=True)
    assert V.judge(plan(), tables())["schema"] == "upb-cycle-verdicts/2"


def test_case_a_damaged_twin_shows_under_every_verdict_name_and_a_leak_stays_a_leak():
    t = tables()
    t["zx"]["systems"]["B"]["zˤ|z"] = gated(marked=5, decoded_identity=121, marked_and_identity=5)                    # the control: absent, twin fine
    t["zx"]["systems"]["A"]["zˤ|z"] = gated(marked=5, decoded_identity=100, marked_and_identity=5, twin_marked=100, twin_decoded_twin=0)
    t["zx"]["systems"]["BA"]["zˤ|z"] = gated(twin_marked=60)
    p = plan(); p["arms"]["X"] = {"has": ["B"]}                                                                     # an arm that should NOT have capability A
    t["zx"]["systems"]["X"] = {"zˤ|z": gated(marked=90, decoded_identity=120, marked_and_identity=80, twin_marked=60)}
    t["hx"]["systems"]["X"] = t["hx"]["systems"]["B"]
    a = V.judge(p, t)["arms"]
    assert (a["A"]["A"]["verdict"], a["A"]["A"]["twin"]) == ("NOT_ACQUIRED", "DAMAGED")                              # nothing acquired AND the twin destroyed: both visible
    assert (a["X"]["A"]["verdict"], a["X"]["A"]["twin"]) == ("PRESENT_WITHOUT_ITS_ROWS", "DAMAGED")                  # a leak is not renamed
    assert (a["BA"]["A"]["verdict"], a["BA"]["A"]["count_verdict"], a["BA"]["A"]["twin"]) == (V.TWIN_DAMAGED, "ACQUIRED", "DAMAGED")
    assert a["B"]["A"]["verdict"] == "ABSENT" and a["B"]["A"]["twin"] == "OK"


def test_case_twin_rates_use_their_own_denominators():
    """twin false alarm over SCORED twins, twin preservation over READ twins, twin coverage scored / read."""
    def v(**c):
        t = tables(); t["zx"]["systems"]["A"]["zˤ|z"] = gated(**c)
        e = V.judge(plan(), t)["arms"]["A"]["A"]
        return e["verdict"], e["gates"]
    verdict, g = v(twin_read=100, twin_scored=90, twin_marked=13, twin_decoded_twin=75)
    assert verdict == "ACQUIRED" and g["twin_coverage"] == 0.9 and g["twin_false_alarm"] == pytest.approx(13 / 90, abs=1e-4) and g["twin_preserved"] == 0.75
    assert v(twin_read=100, twin_scored=90, twin_marked=14, twin_decoded_twin=75)[0] == V.TWIN_DAMAGED       # 14 / 90 > 0.15 although 14 / 100 is not
    assert v(twin_read=100, twin_scored=89, twin_marked=5, twin_decoded_twin=80)[0] == V.INCONCLUSIVE
    with pytest.raises(ValueError):
        v(twin_read=24, twin_scored=24, twin_decoded_twin=25)


# --- second verification (2026-12-13) ------------------------------------------------------------------------------------
def test_case_count_only_mode_refuses_a_plan_with_any_gate_and_gates_stay_in_range():
    for keep in V.GATES:                                          # a plan with ONE gate is neither gated nor historical
        p = plan(); [p["capabilities"]["A"].pop(g) for g in V.GATES if g != keep]
        with pytest.raises(ValueError):
            V.judge(p, tables(), legacy_count_only=True)
        with pytest.raises(ValueError):
            V.judge(p, tables())
    for key, bad in (("twin_preserved_min", 1.5), ("twin_false_alarm_max", -0.1), ("coverage_min", 1.01)):
        p = plan(); p["capabilities"]["A"][key] = bad
        with pytest.raises(ValueError):
            V.judge(p, tables())
    p = plan(); p["capabilities"]["A"].update(coverage_min=1.0, twin_preserved_min=1.0, twin_false_alarm_max=0.0)   # the strictest usable gates
    t = tables(); t["zx"]["systems"]["A"]["zˤ|z"] = gated(twin_marked=0, twin_decoded_twin=100)
    t["zx"]["systems"]["B"]["zˤ|z"] = gated(marked=5, decoded_identity=121, marked_and_identity=5, twin_marked=0, twin_decoded_twin=100)
    assert V.judge(p, t)["arms"]["A"]["A"]["verdict"] == "ACQUIRED"
    t["zx"]["systems"]["A"]["zˤ|z"] = gated(twin_marked=1, twin_decoded_twin=100)
    assert V.judge(p, t)["arms"]["A"]["A"]["verdict"] == V.TWIN_DAMAGED

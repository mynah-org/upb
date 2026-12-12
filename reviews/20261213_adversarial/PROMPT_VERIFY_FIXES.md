You are an independent reviewer (role: Neon, high effort). Verify corrections made in response to YOUR OWN adversarial review of 12 December (findings U-06, U-07, U-08, U-17, U-18, U-20, U-22, U-23, U-25, N-5 in the research repository; M-01, M-08, M-09, M-10, M-15, N-6 in the runtime repository). Assume each correction is wrong or incomplete until the code shows otherwise; a correction that changes the behaviour of already released models, or that collapses a meaningful distinction to make a test pass, is a defect.

Parts:
A. experiments/nc1/verdicts.py (full text + tests): joint verdicts now need three gates in the plan (coverage, twin false alarm, twin preservation); plan thresholds validated; a count-only legacy mode reproduces the historical cycle.
B. experiments/nc1/fetch.sh (full text + tests): a directory already present is verified against its list, or against the peer when it has none.
C. standalone/run_train.sh + guards.sh (diff + tests): the default donor set is verified against a receipt with both manifest hashes; abbreviations of --steps / --save-every / --resume are refused.
D. Trainer, on a BRANCH not yet pinned to any stage (upbn/argcheck.py full text, the diff of upbn/acquire3.py, tests): finite float arguments; segment exclusion where an item WITHOUT a length mark excludes every length (as every past holdout relied on: z excludes z and zː) and an item WITH the mark excludes exactly the long segment; resume must use the manifests the run started with, by role; twin pairs always parsed strictly. The owner's instruction for the exclusion: exact phonetic segment exclusion including phonemic length and gemination, without collapsing meaningful length distinctions.
E. Runtime repository (diff + tests): manifest readers fail closed on a present-but-unreadable manifest while an ABSENT manifest and an ABSENT language list keep their released meaning; the G2P comparison wrapper accepts keep_stress; words_of refuses an unknown table version; a Swahili word with no syllable nucleus loses the stress marks it came with; CI triggers on the phoneme lab.

Questions, per part:
1. Is the finding closed? Give the concrete input that still gets through if not.
2. New defects introduced (for A: can a gate be satisfied vacuously — zero twin tokens, coverage computed on the wrong denominator, a verdict that should be TWIN_DAMAGED read as NOT_ACQUIRED and vice versa; is INCONCLUSIVE applied to absent verdicts correct; can `legacy_count_only` leak into a new readout; for B: races, the grep-based list comparison with file names containing regex or whitespace characters, a manifest with CRLF, an empty manifest, the peer's directory holding MORE files than the local one, locally added files that shadow a transfer file; for D: is "every length" for an unmarked item the right default for gemination written as a doubled segment versus a length mark, what about half-long marks and non-ASCII length variants, does the normalisation applied to the item equal the one applied to the row tokens, can the manifest check be bypassed by an old-format record; for E: does any released model folder take a different path now — enumerate the cases absent file / file without the key / key present — and is `trained is None` versus `[]` really what the callers pass).
3. Tests: mutations of each changed function that the tests let live; tests that cannot fail.
4. For D only: is anything here a change of TRAINING BEHAVIOUR for a run that used valid arguments (it must not be), and what would you require before this branch becomes a pinned trainer revision?
5. Verdict per part: GO / GO WITH CHANGES / NO-GO, with the minimal changes.
Give a table (part, item, status, severity, concrete input, minimal fix).

===== FILE experiments/nc1/verdicts.py =====
#!/usr/bin/env python3
"""Verdicts of an acquisition / retention cycle from its joint tables, by rules given as data (pure Python).

Why a tool: the verdicts of cycle NC1 were first worked out by hand from the tables. The rules below are the ones
written before the readouts (docs/NEXT_CYCLE.md); encoding them makes three mistakes impossible:
- a capability whose evaluator FAILED ITS OWN CONTROL (the arm that never saw it is not "absent") gets no verdict:
  every statement about it is UNSUPPORTED (fail-closed), whatever its numbers look like;
- a retention or acquisition verdict needs the JOINT count (marked AND identity); a table that holds only the
  marking is INCONCLUSIVE, never a success;
- a deleted or unread token is never counted as marked or identified: the counts are taken from the table's own
  fields and must not exceed the tokens read.

Since 2026-12-13 (schema upb-cycle-verdicts/2; independent adversarial review, finding U-06) a JOINT capability
also needs three gates, given in the plan and checked for every arm — a count alone was a verdict before, so an arm
that marked every plain twin, or one whose probe scored two thirds of its tokens, could read ACQUIRED:
- "coverage_min": target_scored / target_read AND twin_scored / twin_read must reach it, else INCONCLUSIVE
  (whatever the count says, absent included: too little was measured);
- "twin_false_alarm_max": twin_marked / twin_scored must not exceed it;
- "twin_preserved_min": twin_decoded_twin / twin_read must reach it;
  a count that would read ACQUIRED, RETAINED, PARTIAL or PRESENT_WITHOUT_ITS_ROWS with a twin gate failed reads
  TWIN_DAMAGED (the count verdict is kept beside it as "count_verdict"); twin counts missing = INCONCLUSIVE.
A plan without the three gates is refused. The verdicts of cycle NC1 were computed before the gates existed: they
are reproduced only with legacy_count_only=True (command line: --legacy-count-only), and the output then says
"scope": "COUNT ONLY" — it must not be used for a new readout.
Every threshold of a plan must be a finite number (not a boolean); margins lie in [-1, 1], shares in [0, 1].

Tables are the JSON files written by experiments/r9/next/joint_table.py (systems -> contrast -> counts).
Plan (JSON):
  {"capabilities": {
     "A": {"table": "zx", "contrast": "zˤ|z", "kind": "joint", "acquired_min": 100, "spread": 18,
           "coverage_min": 0.9, "twin_false_alarm_max": 0.15, "twin_preserved_min": 0.75,
           "absent_arm": "B", "parent": "parent"},
     "B": {"table": "hx", "contrast": "ħ|h|ħ", "kind": "margin", "acquired_min": 0.60, "absent_max": 0.40,
           "control_arm": "A"}},
   "arms": {"A": {"has": ["A"]}, "B": {"has": ["B"]}, "AB": {"has": ["A", "B"], "retains": "A"}, ...}}
usage: verdicts.py [--legacy-count-only] PLAN.json OUT.json NAME=TABLE.json [NAME=TABLE.json ...]"""
import json
import math
import sys

COUNT_KEYS = ("target_read", "target_scored", "marked", "decoded_identity", "marked_and_identity", "twin_read", "twin_scored", "twin_marked", "twin_decoded_twin")

UNSUPPORTED, INCONCLUSIVE, TWIN_DAMAGED = "UNSUPPORTED", "INCONCLUSIVE", "TWIN_DAMAGED"
GATES = ("coverage_min", "twin_false_alarm_max", "twin_preserved_min")


def _num(cap: dict, key: str, lo=None, hi=None, strict_lo=False):
    """A plan threshold: present, a finite number that is not a boolean, inside its range. Else ValueError."""
    v = cap.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"plan threshold {key} = {v!r} is not a finite number")
    if (lo is not None and (v <= lo if strict_lo else v < lo)) or (hi is not None and v > hi):
        raise ValueError(f"plan threshold {key} = {v!r} is outside its range")
    return v


def check_capability(cap: dict, legacy_count_only: bool = False) -> None:
    """Refuse a capability whose rules are not usable numbers (pure)."""
    if cap.get("kind") not in ("joint", "margin"):
        raise ValueError(f"unknown capability kind {cap.get('kind')!r} (joint, margin)")
    if cap["kind"] == "joint":
        _num(cap, "spread", lo=0)
        _num(cap, "acquired_min", lo=0, strict_lo=True)
        missing = [g for g in GATES if g not in cap]
        if missing and not legacy_count_only:
            raise ValueError(f"a joint capability needs {missing}: a joint count alone is not a verdict")
        for g in GATES:
            if g in cap:
                _num(cap, g, lo=0, hi=1)
    else:
        a, b = _num(cap, "absent_max", lo=-1, hi=1), _num(cap, "acquired_min", lo=-1, hi=1)
        if not a < b:
            raise ValueError("a margin capability needs absent_max < acquired_min")


def twin_gates(cap: dict, row: dict):
    """-> (state, detail) for a joint capability's row: "ok", "inconclusive" (too little measured, or the twin not
    measured) or "damaged" (false alarm above the ceiling, or the plain twin not preserved). Pure."""
    def share(a, b):
        return None if not row.get(b) or row.get(a) is None else row[a] / row[b]
    cov_t, cov_w = share("target_scored", "target_read"), share("twin_scored", "twin_read")
    fa, kept = share("twin_marked", "twin_scored"), share("twin_decoded_twin", "twin_read")
    detail = {"target_coverage": cov_t, "twin_coverage": cov_w, "twin_false_alarm": fa, "twin_preserved": kept}
    detail = {k: (None if v is None else round(v, 4)) for k, v in detail.items()}
    if cov_t is None or cov_t < cap["coverage_min"]:
        return "inconclusive", {**detail, "reason": "alignment coverage of the target under the floor"}
    if cov_w is None or fa is None or kept is None:
        return "inconclusive", {**detail, "reason": "the plain twin was not measured"}
    if cov_w < cap["coverage_min"]:
        return "inconclusive", {**detail, "reason": "alignment coverage of the twin under the floor"}
    if fa > cap["twin_false_alarm_max"]:
        return "damaged", {**detail, "reason": "the plain twin is judged marked above the ceiling"}
    if kept < cap["twin_preserved_min"]:
        return "damaged", {**detail, "reason": "the plain twin is not decoded as itself often enough"}
    return "ok", detail


def counts(table: dict, arm: str, contrast: str):
    """The contrast's counts for one arm, or None. Refuses counts that cannot be right (pure)."""
    row = ((table.get("systems") or {}).get(arm) or {}).get(contrast)
    if row is None:
        return None
    def above(a, b, what):
        if row.get(a) is not None and row.get(b) is not None and row[a] > row[b]:
            raise ValueError(f"{arm} {contrast}: {a} = {row[a]} exceeds {b} = {row[b]} ({what})")

    for k in COUNT_KEYS:                           # the COUNTS only: other fields of a row may be any number
        v = row.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{arm} {contrast}: {k} = {v!r} is not a count")
    above("target_scored", "target_read", "the probe cannot score more tokens than were read")
    above("marked", "target_scored", "marked tokens are scored tokens")
    above("marked_and_identity", "target_scored", "joint tokens are scored tokens")
    above("marked_and_identity", "marked", "joint tokens are marked tokens")
    above("marked_and_identity", "decoded_identity", "joint tokens are identified tokens")
    above("decoded_identity", "target_read", "identified tokens are read tokens")
    above("twin_scored", "twin_read", "the probe cannot score more twin tokens than were read")
    above("twin_marked", "twin_scored", "marked twin tokens are scored twin tokens")
    return row


def margin(row: dict):
    """Marked recall minus the twin's false-alarm rate, or None when either denominator is empty (pure)."""
    if not row or not row.get("target_scored") or not row.get("twin_scored") or row.get("marked") is None or row.get("twin_marked") is None:
        return None
    return row["marked"] / row["target_scored"] - row["twin_marked"] / row["twin_scored"]


def evaluator_status(cap: dict, tables: dict) -> dict:
    """Is the capability's measure usable? A 'margin' capability must show its control arm (never trained on it)
    BELOW the absence ceiling; a 'joint' capability must have joint counts in the table for its absent arm."""
    t = tables.get(cap["table"])
    if t is None:
        return {"status": UNSUPPORTED, "reason": f"table {cap['table']} not given"}
    if cap["kind"] == "margin":
        ctrl = cap.get("control_arm")
        m = margin(counts(t, ctrl, cap["contrast"])) if ctrl else None
        if m is None:
            return {"status": UNSUPPORTED, "reason": "no control arm measured: the measure was never shown to read 'absent'"}
        if m > cap["absent_max"]:
            return {"status": UNSUPPORTED, "control_arm": ctrl, "control_margin": round(m, 4),
                    "reason": f"the control arm, which never trained the capability, reads {m:.2f} (ceiling for 'absent': {cap['absent_max']})"}
        return {"status": "SUPPORTED", "control_arm": ctrl, "control_margin": round(m, 4)}
    row = counts(t, cap.get("absent_arm"), cap["contrast"]) if cap.get("absent_arm") else None
    v = value(cap, row)
    if v is None:
        return {"status": UNSUPPORTED, "reason": "no joint count (or no scored token) for the arm that never trained the capability"}
    if v + cap["spread"] >= cap["acquired_min"]:      # the control must read ABSENT, as for a margin capability
        return {"status": UNSUPPORTED, "absent_arm": cap["absent_arm"], "absent_level": v,
                "reason": f"the arm that never trained the capability reads {v}, within {cap['spread']} of the acquisition threshold {cap['acquired_min']}"}
    return {"status": "SUPPORTED", "absent_arm": cap["absent_arm"], "absent_level": v}


def value(cap: dict, row: dict):
    if row is None:
        return None
    if cap["kind"] == "margin":
        return margin(row)
    if not row.get("target_read") or not row.get("target_scored"):
        return None                                # nothing read or scored: no measurement, never a zero
    return row.get("marked_and_identity")          # joint only: marking alone is not a value of this capability


def judge(plan: dict, tables: dict, legacy_count_only: bool = False) -> dict:
    out = {"schema": "upb-cycle-verdicts/2", "evaluators": {}, "arms": {},
           "scope": "COUNT ONLY: twin false alarm, twin preservation and coverage are NOT gated (historical plan)" if legacy_count_only
           else "joint verdicts gated on coverage, twin false alarm and twin preservation"}
    for name, cap in plan["capabilities"].items():
        check_capability(cap, legacy_count_only)
        out["evaluators"][name] = evaluator_status(cap, tables)
    for arm, spec in plan["arms"].items():
        res = {}
        for name, cap in plan["capabilities"].items():
            ev = out["evaluators"][name]
            t = tables.get(cap["table"])
            row = counts(t, arm, cap["contrast"]) if t else None
            v = value(cap, row)
            entry = {"value": None if v is None else round(v, 4)}
            if row is not None and cap["kind"] == "joint":
                entry["marked"] = row.get("marked")
            if ev["status"] != "SUPPORTED":
                entry["verdict"] = UNSUPPORTED
            elif v is None:
                entry["verdict"] = INCONCLUSIVE
                entry["reason"] = "arm not in the table" if row is None else \
                    ("no token scored on one side of the pair" if cap["kind"] == "margin" else "no joint count or no scored token (marking alone is not a verdict)")
            elif cap["kind"] == "joint":
                absent = ev["absent_level"]
                if spec.get("retains") == name:
                    entry["verdict"] = "RETAINED" if v >= cap["acquired_min"] else "FORGOTTEN" if v <= absent + cap["spread"] else "PARTIAL"
                elif name in spec.get("has", ()):
                    entry["verdict"] = "ACQUIRED" if v >= cap["acquired_min"] else "NOT_ACQUIRED" if v <= absent + cap["spread"] else "PARTIAL"
                else:
                    entry["verdict"] = "ABSENT" if v <= absent + cap["spread"] else "PRESENT_WITHOUT_ITS_ROWS"
                if all(g in cap for g in GATES):                # absent only under legacy_count_only (checked above)
                    state, detail = twin_gates(cap, row)
                    entry["gates"] = detail
                    if state == "inconclusive":
                        entry["count_verdict"], entry["verdict"] = entry["verdict"], INCONCLUSIVE
                    elif state == "damaged" and entry["verdict"] in ("ACQUIRED", "RETAINED", "PARTIAL", "PRESENT_WITHOUT_ITS_ROWS"):
                        entry["count_verdict"], entry["verdict"] = entry["verdict"], TWIN_DAMAGED
            else:
                if name in spec.get("has", ()) or spec.get("retains") == name:
                    entry["verdict"] = ("RETAINED" if spec.get("retains") == name else "ACQUIRED") if v >= cap["acquired_min"] else \
                        ("FORGOTTEN" if spec.get("retains") == name else "NOT_ACQUIRED") if v <= cap["absent_max"] else "PARTIAL"
                else:
                    entry["verdict"] = "ABSENT" if v <= cap["absent_max"] else "PRESENT_WITHOUT_ITS_ROWS"
            res[name] = entry
        out["arms"][arm] = res
    return out


def main(argv):
    legacy = "--legacy-count-only" in argv
    argv = [x for x in argv if x != "--legacy-count-only"]
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    plan = json.load(open(argv[0], encoding="utf-8"))
    tables = {x.split("=", 1)[0]: json.load(open(x.split("=", 1)[1], encoding="utf-8")) for x in argv[2:]}
    out = judge(plan, tables, legacy_count_only=legacy)
    print(f"scope: {out['scope']}")
    json.dump(out, open(argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, ev in out["evaluators"].items():
        print(f"evaluator of {name}: {ev['status']}" + (f" — {ev['reason']}" if ev.get("reason") else ""))
    for arm, res in out["arms"].items():
        print(f"{arm:10} " + "   ".join(f"{k}: {v['verdict']} ({v['value']})" for k, v in res.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

===== FILE tests/test_nc1_verdicts.py =====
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
    assert out["scope"].startswith("COUNT ONLY") and out["schema"] == "upb-cycle-verdicts/2"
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
    assert verdict(marked_and_identity=5, marked=5, twin_marked=40) == "NOT_ACQUIRED"       # nothing acquired: the twin gate does not rename a failure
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

===== FILE experiments/nc1/fetch.sh =====
# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
# The transfer goes into a temporary directory beside the destination and is moved into place only when (a) both
# ends of the pipe succeeded, (b) the tree holds regular files and directories only, and (c) the list of files with
# the SHA-256 of each one equals the list computed on the peer. The verified list is kept beside the directory
# (NAME.fetch_manifest.sha256). Anything else is an error: the partial directory is set aside as
# .fetch_failed_NAME.<time>.<pid>.<id> and nothing is published. A peer that cannot be reached is an error, not
# "not ready".
# Third review (2026-12-13): the earlier byte total went through awk's default number format, and under `set -e` a
# failed pipe ended the caller before the partial directory was set aside. Fourth review: two calls for the same
# directory could nest one copy inside the other (the move is now a rename(2), which fails on an existing
# non-empty directory; the copy that lost is kept as .fetch_duplicate_*); links and special files were neither
# compared nor safe (refused); a file name sha256sum has to escape (backslash, newline) is refused, not skipped.
# Adversarial review of 2026-12-13: a directory already here with a results.json was taken as verified. It now is
# only if it still equals its verified list; without a list the peer is asked (generated here = the peer lacks it).
# No step can end a caller that runs with errexit, nounset or pipefail: every command that may fail is the
# condition of an `if` or the left side of `||`, and no variable is read unset.
upb_fetch_sums() {            # DIR -> sorted "sha256  ./path" lines of every file under DIR, then a marker line
  ( cd "$1" && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END )
}
upb_fetch_missing() {         # LIST_FILE SUMS_TEXT -> 0 every line of the list is among the sums; 1 some are not (first three printed); 2 error
  local out rc=0
  out=$(grep -aFxv -f <(printf '%s\n' "$2") "$1") || rc=$?      # grep: 0 = lines selected (missing ones), 1 = none, 2 = error
  if [[ "$rc" == 1 ]]; then return 0; fi
  if [[ "$rc" == 0 ]]; then printf '%s\n' "$out" | head -3 | tr '\n' ' '; return 1; fi
  return 2
}
upb_fetch() {
  local arm=${1:-} name=${2:-} dst tmp rc ps sums_r sums_l why so odd esc nl nr stamp
  if [[ -z "${X:-}" || -z "${UPB_PEER_SSH:-}" ]]; then echo "fetch error: X and UPB_PEER_SSH must be set" >&2; return 2; fi
  local LC_ALL=C
  so=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
  # names start with a letter or a digit: "..", "." and a leading "-" (an option for tar) are not names
  if ! [[ "$arm" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
  dst="$X/$arm/$name"
  local man="$X/$arm/$name.fetch_manifest.sha256" here=0 miss
  if [[ -s "$dst/results.json" ]]; then here=1; fi
  if (( here )) && [[ -s "$man" ]]; then
    # fetched and verified before: every file of its list must still be here with the same checksum (files added
    # here later, e.g. by the scorer, are not part of the transfer)
    sums_l=$(upb_fetch_sums "$dst") || sums_l=""
    rc=0; miss=$(upb_fetch_missing "$man" "$sums_l") || rc=$?
    if [[ "$sums_l" == *$'\n'UPBSUM-END && "$rc" == 0 ]]; then return 0; fi
    echo "fetch error: $arm/$name no longer equals its verified list $man (first differences: $miss)" >&2; return 2
  fi
  rc=0; ssh "${so[@]}" "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json" || rc=$?
  if (( here )); then
    # here without a verified list: generated here (the peer does not have it), or a transfer from before the lists
    # existed, or an interrupted one. Only the peer can tell; an unreachable peer is not a yes.
    if [[ "$rc" == 1 ]]; then return 0; fi
    if [[ "$rc" != 0 ]]; then echo "fetch error: $arm/$name is here without a verified list and the peer cannot be asked (ssh exit $rc)" >&2; return 2; fi
    sums_r=$(ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END") || sums_r=""
    sums_r=$(printf '%s\n' "$sums_r" | grep -aE '^(.?[0-9a-f]{64}  .+|UPBSUM-END)$') || sums_r=""
    sums_l=$(upb_fetch_sums "$dst") || sums_l=""
    if [[ "$sums_r" != *$'\n'UPBSUM-END || "$sums_l" != *$'\n'UPBSUM-END ]]; then echo "fetch error: $arm/$name: the list of checksums could not be computed on one side" >&2; return 2; fi
    if ! printf '%s\n' "$sums_r" | grep -av '^UPBSUM-END$' > "$man.pending.$$"; then echo "fetch error: $arm/$name: its list could not be written" >&2; return 2; fi
    rc=0; miss=$(upb_fetch_missing "$man.pending.$$" "$sums_l") || rc=$?
    if [[ "$rc" != 0 ]]; then rm -f "$man.pending.$$"; echo "fetch error: $arm/$name is here but differs from the peer's (first differences: $(printf '%s' "$miss" | tr '\n' ' ')); it is left in place: set it aside by hand and fetch again" >&2; return 2; fi
    if ! mv "$man.pending.$$" "$man"; then echo "fetch error: $arm/$name equals the peer's but its list could not be written" >&2; return 2; fi
    return 0
  fi
  if [[ "$rc" == 1 ]]; then return 1; fi
  if [[ "$rc" != 0 ]]; then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
  if ! mkdir -p "$X/$arm" || ! tmp=$(mktemp -d "$X/$arm/.fetch_$name.XXXXXX"); then echo "fetch error: no temporary directory under $X/$arm" >&2; return 2; fi
  stamp="$(date -u +%Y%m%dT%H%M%SZ).$$.${tmp##*.}"; why=""; nl="?"; nr="?"
  if ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - -- $name" | tar xf - -C "$tmp"; then ps=("${PIPESTATUS[@]}"); else ps=("${PIPESTATUS[@]}"); fi
  odd=$(find "$tmp" -mindepth 1 ! -type f ! -type d -print 2> /dev/null | head -3 | tr '\n' ' ') || odd="(the transferred tree could not be listed)"
  esc=$(find "$tmp" -mindepth 1 \( -name '*\\*' -o -name '*
*' \) -print 2> /dev/null | head -c 200) || esc="(the transferred tree could not be listed)"
  if [[ "${ps[0]}" != 0 || "${ps[1]}" != 0 ]]; then why="the transfer did not complete (ssh exit ${ps[0]}, tar exit ${ps[1]})"
  elif [[ -n "$odd" ]]; then why="links or special files are not transferable: $odd"
  elif [[ -n "$esc" ]]; then why="a file name with a backslash or a newline is not transferable"
  elif [[ ! -s "$tmp/$name/results.json" ]]; then why="the transferred directory has no results.json"
  else
    sums_r=$(ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END") || sums_r=""
    sums_l=$(upb_fetch_sums "$tmp/$name") || sums_l=""
    # only checksum lines and the marker count (a login banner is not part of the list); the marker proves the list is whole
    sums_r=$(printf '%s\n' "$sums_r" | grep -aE '^(.?[0-9a-f]{64}  .+|UPBSUM-END)$') || sums_r=""
    nl=$(printf '%s\n' "$sums_l" | grep -ac '^[0-9a-f]') || true
    nr=$(printf '%s\n' "$sums_r" | grep -ac '^[0-9a-f]') || true
    if [[ "$sums_r" != *$'\n'UPBSUM-END || "$sums_l" != *$'\n'UPBSUM-END ]]; then why="the list of checksums could not be computed on one side"
    elif printf '%s\n' "$sums_l" "$sums_r" | grep -aqv -e '^[0-9a-f]' -e '^UPBSUM-END$'; then why="a file name that sha256sum has to escape (backslash, newline) is not transferable"
    elif [[ "$sums_r" != "$sums_l" ]]; then why="files or checksums differ from the peer's (${nl:-?} files here, ${nr:-?} on the peer)"
    fi
  fi
  if [[ -z "$why" ]]; then
    if [[ -s "$dst/results.json" ]]; then                     # another call published it meanwhile: this copy is kept aside, never merged
      mv "$tmp" "$X/$arm/.fetch_duplicate_$name.$stamp" || true; return 0
    fi
    if [[ -e "$dst" || -L "$dst" ]] && ! mv "$dst" "$dst.partial_$stamp"; then why="an unfinished $dst could not be set aside"
    elif ! printf '%s\n' "$sums_l" | grep -av '^UPBSUM-END$' > "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp"; then why="the manifest could not be written"
    # rename(2) fails when the destination exists and is not empty: a concurrent call is never nested inside it
    elif ! "${UPB_PY:-python3}" -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$tmp/$name" "$dst" 2> /dev/null; then
      rm -f "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp" || true
      if [[ -s "$dst/results.json" ]]; then mv "$tmp" "$X/$arm/.fetch_duplicate_$name.$stamp" || true; return 0; fi
      why="the verified directory could not be moved into place"
    elif ! mv "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp" "$X/$arm/$name.fetch_manifest.sha256"; then
      echo "fetch error: $arm/$name is in place but its manifest could not be written" >&2; rmdir "$tmp" || true; return 2
    else
      rmdir "$tmp" || true
      echo "fetched $arm $name (${nl:-?} files, checksums equal to the peer's)" || true
      return 0
    fi
  fi
  echo "fetch error: $arm/$name: $why" >&2 || true
  mv "$tmp" "$X/$arm/.fetch_failed_$name.$stamp" || true
  return 2
}

===== DIFF tests/test_nc1_fetch.py (new cases) =====
diff --git a/tests/test_nc1_fetch.py b/tests/test_nc1_fetch.py
index a7b6696..80719dc 100644
--- a/tests/test_nc1_fetch.py
+++ b/tests/test_nc1_fetch.py
@@ -169,3 +169,41 @@ def test_a_dangling_link_in_place_of_the_destination_is_set_aside(tmp_path):
     (x / "A").mkdir(); os.symlink(str(tmp_path / "nowhere"), x / "A/g")
     r, x = fetch(tmp_path)
     assert "RC=0" in r.stdout and (x / "A/g/results.json").is_file() and not (x / "A/g").is_symlink(), r.stdout + r.stderr
+
+
+# --- independent adversarial review of 2026-12-13 (U-22) ---------------------------------------------------------------
+def test_case_a_directory_already_here_is_not_verified_by_its_results_file_alone(tmp_path):
+    """The reviewer's probe: a directory holding only an INCOMPLETE results.json, no list, peer unreachable -> 0."""
+    peer, x, _ = world(tmp_path)
+    (x / "A/g").mkdir(parents=True); (x / "A/g/results.json").write_text('{"status": "INCOMPLETE"}')
+    r, x = fetch(tmp_path, mode="unreachable")
+    assert "RC=2" in r.stdout and "without a verified list" in r.stderr, r.stdout + r.stderr
+    r, x = fetch(tmp_path)                                                   # the peer answers: this is not its directory
+    assert "RC=2" in r.stdout and "differs from the peer" in r.stderr and (x / "A/g/results.json").read_text() == '{"status": "INCOMPLETE"}'
+    assert not (x / "A/g.fetch_manifest.sha256").exists()
+
+
+def test_a_directory_generated_here_or_equal_to_the_peer_is_accepted_and_a_legacy_one_gets_its_list(tmp_path):
+    peer, x, _ = world(tmp_path)
+    (x / "A/local_gen").mkdir(parents=True); (x / "A/local_gen/results.json").write_text("{}")
+    r, x = fetch(tmp_path, name="local_gen")                                 # the peer does not have it: generated here
+    assert "RC=0" in r.stdout and not (x / "A/local_gen.fetch_manifest.sha256").exists()
+    import shutil
+    shutil.copytree(peer / "upb-runtime/exp/nc1/A/g", x / "A/g")             # a transfer from before the lists existed
+    (x / "A/g/probe_input.json").write_text("{}")                            # plus a file the scorer added here
+    r, x = fetch(tmp_path)
+    assert "RC=0" in r.stdout and len((x / "A/g.fetch_manifest.sha256").read_text().splitlines()) == 3, r.stdout + r.stderr
+    r, x = fetch(tmp_path, mode="unreachable")                               # with its list it needs the peer no more
+    assert "RC=0" in r.stdout
+
+
+def test_a_fetched_directory_that_changed_afterwards_is_refused(tmp_path):
+    r, x = fetch(tmp_path)
+    assert "RC=0" in r.stdout
+    (x / "A/g/extra_from_the_scorer.json").write_text("{}")
+    assert "RC=0" in fetch(tmp_path, mode="unreachable")[0].stdout          # added files are not part of the transfer
+    (x / "A/g/a.wav").write_bytes(b"\xff" + (x / "A/g/a.wav").read_bytes()[1:])
+    r, x = fetch(tmp_path, mode="unreachable")
+    assert "RC=2" in r.stdout and "no longer equals its verified list" in r.stderr
+    (x / "A/g/a.wav").unlink()
+    assert "RC=2" in fetch(tmp_path)[0].stdout

===== DIFF standalone/ and its tests since the fourth review =====
diff --git a/standalone/guards.sh b/standalone/guards.sh
index 6051b83..bc9be79 100644
--- a/standalone/guards.sh
+++ b/standalone/guards.sh
@@ -110,7 +110,9 @@ upb_guard_args() {
     for f in "${forbidden[@]}"; do
       if [[ "$f" == "$name"* ]]; then echo "refused: the option $name is set by the launcher (or abbreviates $f)" >&2; return 4; fi
     done
-    if [[ "--steps" == "$name"* && "$name" != --steps ]]; then echo "refused: $name abbreviates --steps (write it in full: the gate reads it)" >&2; return 4; fi
+    for full in --steps --save-every --resume; do      # options the LAUNCHER reads: an abbreviation the trainer accepts would be invisible to it
+      if [[ "$full" == "$name"* && "$name" != "$full" ]]; then echo "refused: $name abbreviates $full (write it in full: the launcher reads it)" >&2; return 4; fi
+    done
   done
 }
 
diff --git a/standalone/receipts/kab_default.json b/standalone/receipts/kab_default.json
new file mode 100644
index 0000000..f85bea6
--- /dev/null
+++ b/standalone/receipts/kab_default.json
@@ -0,0 +1,11 @@
+{"manifest_sha256": "856925b3c9565dce729891c2b7e574988caa65c7fc8e4d2b67261c6b1252bc0f",
+ "dev_manifest_sha256": "181f2da228537a893af6b6a1300dc0db86824a206b4af20272cf518ce27ee9cd",
+ "language": "kab",
+ "source": "Mozilla Common Voice 17.0 Kabyle (field source=cv17-train / cv17 splits in the manifests)",
+ "licence": "CC0-1.0 (Common Voice audio and text)",
+ "licence_status": "RECORDED",
+ "use": "research training only; no checkpoint or audio release",
+ "speaker_disjoint_train_eval": "enforced by the trainer (train / dev speaker overlap is a hard error)",
+ "labels": "regression/kab_acq/kab_g2p.py rule G2P (own code); spirantisation-flagged tokens are not scored by the probes",
+ "not_verified_here": "the Common Voice release tarball hash (audio was fetched 2026-12-03, see data/kab_raw/fetch_audio.log)",
+ "note": "Receipt of the DEFAULT donor set of the standalone launcher (the campaign's Kabyle manifests, identical on both workers on 2026-12-12 by these hashes). It replaces, for new runs, experiments/r9/v3/DONOR_RECEIPT.json, which has no manifest hash and is kept as the record copied into earlier runs."}
diff --git a/standalone/run_train.sh b/standalone/run_train.sh
index 9d51b7b..105a2b1 100755
--- a/standalone/run_train.sh
+++ b/standalone/run_train.sh
@@ -26,6 +26,9 @@ if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train h
 # independent review: a missing or wrong receipt must not depend on machine state, nor leave gate and budget records)
 if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
   upb_guard_donor "$UPB_DONOR_MANIFEST" "$UPB_DONOR_RECEIPT" "$RUN/guards" "$UPB_DONOR_DEV_MANIFEST" "$UPB_DONOR_LANGUAGE" || exit 4
+else      # the DEFAULT donor set has a receipt too, and it is verified like any other (adversarial review of 2026-12-13:
+  # the default path copied a record without a manifest hash and verified nothing)
+  upb_guard_donor "$UPB_STAGE/run/kab1b/kab_train.jsonl" "$UPB_REPO/standalone/receipts/kab_default.json" "$RUN/guards" "$UPB_STAGE/run/kab1b/kab_eval.jsonl" kab || exit 4
 fi
 upb_guard_gate "$RUN/guards" "$STEPS" || exit 4          # more than a bounded smoke needs a passing ledger gate
 test -s "$PARENT"; upb_need_free 25
@@ -46,7 +49,7 @@ sha256sum "$UPB_REPO"/upbn/*.py "$UPB_CPE_ROOT"/neon_cpe/*.py "$UPB_CPE_ROOT"/bi
   "$DONOR_DEV" "$REPLAY" "$UPB_STAGE/data/mls23clean/dev.jsonl" "$UPB_FOUNDATION/model.safetensors" > "$H"
 PV="$RUN/standalone_provenance.txt"; [[ -e "$PV" ]] && PV="$RUN/standalone_provenance.resume_$(date -u +%Y%m%dT%H%M%SZ).txt"      # a resume never rewrites the first record
 { echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$PV"
-[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/experiments/r9/v3/DONOR_RECEIPT.json}" "$RUN/DONOR_RECEIPT.json"
+[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/standalone/receipts/kab_default.json}" "$RUN/DONOR_RECEIPT.json"
 exec "$UPB_PY" "$UPB_REPO/upbn/acquire3.py" --parent "$PARENT" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
   --donor-manifest "$DONOR" --donor-dev-manifest "$DONOR_DEV" --donor-language "$DONOR_LANG" \
   --replay-manifest "$REPLAY" --replay-dev-manifest "$UPB_STAGE/data/mls23clean/dev.jsonl" --out "$RUN/train" "$@"
diff --git a/tests/test_standalone_guards.py b/tests/test_standalone_guards.py
index c61cbca..ed362f9 100644
--- a/tests/test_standalone_guards.py
+++ b/tests/test_standalone_guards.py
@@ -186,7 +186,13 @@ def launcher(tmp_path, *args, env=None):
         (cfg_root / "standalone").mkdir(parents=True); (cfg_root / "config").mkdir()
         for f in ("run_train.sh", "guards.sh", "env.sh"):
             (cfg_root / "standalone" / f).write_text(open(os.path.join(ROOT, "standalone", f)).read())
-        rt = tmp_path / "rt"; rt.mkdir()
+        rt = tmp_path / "rt"; (rt / "run" / "kab1b").mkdir(parents=True)
+        (rt / "run" / "kab1b" / "kab_train.jsonl").write_text('{"filename": "kab__t"}\n'); (rt / "run" / "kab1b" / "kab_eval.jsonl").write_text('{"filename": "kab__e"}\n')
+        (cfg_root / "standalone" / "receipts").mkdir()                        # the default donor set's receipt, for THESE two files
+        (cfg_root / "standalone" / "receipts" / "kab_default.json").write_text(json.dumps({
+            "manifest_sha256": hashlib.sha256((rt / "run" / "kab1b" / "kab_train.jsonl").read_bytes()).hexdigest(),
+            "dev_manifest_sha256": hashlib.sha256((rt / "run" / "kab1b" / "kab_eval.jsonl").read_bytes()).hexdigest(),
+            "language": "kab", "source": "S", "licence": "CC0-1.0", "licence_status": "RECORDED"}))
         (cfg_root / "config" / "local.env").write_text("\n".join(f"{k}={v}" for k, v in {
             "UPB_PY": sys.executable, "UPB_RUNTIME": rt, "UPB_FOUNDATION": rt, "UPB_HF_HOME": rt, "UPB_POCKET_ROOT": rt, "UPB_PHONEME_ROOT": rt,
             "UPB_STAGE": rt, "UPB_STIT_HISTORICAL": rt, "UPB_MIN_FREE_GB": 0}.items()) + "\n")
@@ -269,3 +275,33 @@ def test_case_every_option_the_launcher_sets_is_forbidden_to_the_caller(tmp_path
     for opt in ("--pocket-root", "--donor-dev-manifest", "--replay-dev-manifest"):
         rc, err = launcher(tmp_path, "--steps", "6", opt, "/elsewhere")
         assert rc == 4 and "set by the launcher" in err, opt
+
+
+# --- independent adversarial review of 2026-12-13 (U-23, U-25) ---------------------------------------------------------
+def test_case_the_default_donor_set_is_verified_against_its_receipt_too(tmp_path):
+    """The default (Kabyle) path copied a record without a manifest hash and checked nothing."""
+    rc, err = launcher(tmp_path, "--steps", "1000")                           # baseline: the default set passes its receipt, the gate refuses
+    assert rc == 4 and "no valid receipt" not in err and ("must name its stage" in err or "needs a passing ledger gate" in err)
+    (tmp_path / "rt" / "run" / "kab1b" / "kab_train.jsonl").write_text('{"filename": "kab__changed"}\n')
+    rc, err = launcher(tmp_path, "--steps", "6", env={"UPB_STAGE_ESTIMATE_H": "0.05"})
+    assert rc == 4 and "no valid receipt" in err and "another file" in err
+    (tmp_path / "rt" / "run" / "kab1b" / "kab_train.jsonl").write_text('{"filename": "kab__t"}\n')
+    (tmp_path / "rt" / "run" / "kab1b" / "kab_eval.jsonl").write_text('{"filename": "kab__other_dev"}\n')
+    rc, err = launcher(tmp_path, "--steps", "6", env={"UPB_STAGE_ESTIMATE_H": "0.05"})
+    assert rc == 4 and "dev_manifest_sha256" in err
+
+
+def test_the_repository_receipt_of_the_default_donor_set_has_the_full_schema():
+    r = json.load(open(os.path.join(ROOT, "standalone", "receipts", "kab_default.json"), encoding="utf-8"))
+    for k in ("manifest_sha256", "dev_manifest_sha256"):
+        assert len(r[k]) == 64 and set(r[k]) <= set("0123456789abcdef")
+    assert r["language"] == "kab" and r["licence_status"] in ("RECORDED", "VERIFIED") and r["source"].strip() and r["licence"].strip()
+
+
+def test_case_abbreviations_of_options_the_launcher_reads_are_refused(tmp_path):
+    """argparse accepts --save for --save-every and --resu for --resume; the launcher read only the full spellings."""
+    for args, full in ((("--save", "7"), "--save-every"), (("--save-e=7",), "--save-every"), (("--resu", "c.pt"), "--resume"), (("--res=c.pt",), "--resume"), (("--ste", "5"), "--steps")):
+        rc, err = launcher(tmp_path, "--steps", "6", *args)
+        assert rc == 4 and f"abbreviates {full}" in err, (args, err)
+    rc, err = launcher(tmp_path, "--steps", "6", "--save-every", "3", env={"UPB_STAGE_ESTIMATE_H": "0.05"})   # the full spelling is not refused by this guard
+    assert "abbreviates" not in err

===== FILE standalone/run_train.sh =====
#!/usr/bin/env bash
# Acquisition training (acquisition trainer upbn/acquire3.py as it is in THIS checkout: revision 6 since 2026-12-12,
# which reproduces revision 5 bit for bit when its added options are off) with the configured paths.
# The same data, receipt and options contract as the campaign's run_acq3_train.sh; code and commit are recorded.
# usage: run_train.sh RUN_DIR PARENT_CHECKPOINT [acquire3 options...]     (RUN_DIR must not hold a finished run)
set -euo pipefail
. "$(dirname "$0")/env.sh"
RUN=${1:?}; PARENT=${2:?}; shift 2
. "$UPB_REPO/standalone/guards.sh"
# ORDER: every check that needs no machine state comes first (arguments, step count, donor settings, finished run,
# gate), then free space and the budget guard. A refusal therefore never depends on the disk or the peer.
upb_guard_args "$@" || exit 4                             # nothing the launcher sets may be overridden by the caller
if [[ -n "${UPB_DONOR_MANIFEST:-}${UPB_DONOR_DEV_MANIFEST:-}${UPB_DONOR_LANGUAGE:-}${UPB_DONOR_RECEIPT:-}" ]]; then      # all of them or none
  [[ -n "${UPB_DONOR_MANIFEST:-}" && -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" && -n "${UPB_DONOR_RECEIPT:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST, UPB_DONOR_DEV_MANIFEST, UPB_DONOR_LANGUAGE and UPB_DONOR_RECEIPT go together" >&2; exit 4; }
fi
# number of steps and checkpoint schedule of this call (the trainer's defaults: 1,000 steps, saves at 250, 500, 1000)
STEPS=1000; HAS_SAVE=0; args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in --steps) STEPS=${args[i+1]:-} ;; --steps=*) STEPS=${args[i]#--steps=} ;; --save-every|--save-every=*) HAS_SAVE=1 ;; esac
done
RESUME=0; for x in "$@"; do [[ "$x" == --resume || "$x" == --resume=* ]] && RESUME=1; done
# without --resume a directory that already holds a result is never written again (a stopped run also writes one):
# checked BEFORE the guards, which write their records into the run directory
if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train holds a finished or stopped run (use --resume to continue it)" >&2; exit 6; fi
# the licence receipt of a donor set other than the default one: before the gate, the disk and the budget (third
# independent review: a missing or wrong receipt must not depend on machine state, nor leave gate and budget records)
if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
  upb_guard_donor "$UPB_DONOR_MANIFEST" "$UPB_DONOR_RECEIPT" "$RUN/guards" "$UPB_DONOR_DEV_MANIFEST" "$UPB_DONOR_LANGUAGE" || exit 4
else      # the DEFAULT donor set has a receipt too, and it is verified like any other (adversarial review of 2026-12-13:
  # the default path copied a record without a manifest hash and verified nothing)
  upb_guard_donor "$UPB_STAGE/run/kab1b/kab_train.jsonl" "$UPB_REPO/standalone/receipts/kab_default.json" "$RUN/guards" "$UPB_STAGE/run/kab1b/kab_eval.jsonl" kab || exit 4
fi
upb_guard_gate "$RUN/guards" "$STEPS" || exit 4          # more than a bounded smoke needs a passing ledger gate
test -s "$PARENT"; upb_need_free 25
upb_guard_budget "$RUN/guards" || exit 4                 # every GPU stage goes through the budget guard
# bounded retention by default: ONE full checkpoint, the final one, and none at step 0, unless the caller asks for
# a schedule (a long run that needs recovery points); after its evaluations the arm is reduced to a snapshot with
# standalone/retain.py
(( HAS_SAVE )) || set -- "$@" --save-every "$STEPS" --no-initial-save
REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl
# donor data: the Kabyle set of the campaign by default; another donor set (supervised track) through
# UPB_DONOR_MANIFEST / UPB_DONOR_DEV_MANIFEST / UPB_DONOR_LANGUAGE, and then ONLY with its receipt (UPB_DONOR_RECEIPT)
DONOR=${UPB_DONOR_MANIFEST:-$UPB_STAGE/run/kab1b/kab_train.jsonl}; DONOR_DEV=${UPB_DONOR_DEV_MANIFEST:-$UPB_STAGE/run/kab1b/kab_eval.jsonl}; DONOR_LANG=${UPB_DONOR_LANGUAGE:-kab}
test -s "$DONOR"; test -s "$DONOR_DEV"
"$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$UPB_STAGE/data/r9pool7s/POOL_ADMISSION.json"
mkdir -p "$RUN"
H="$RUN/source_hashes.sha256"; [[ -e "$H" ]] && H="$RUN/source_hashes.resume_$(date -u +%Y%m%dT%H%M%SZ).sha256"
sha256sum "$UPB_REPO"/upbn/*.py "$UPB_CPE_ROOT"/neon_cpe/*.py "$UPB_CPE_ROOT"/bin/train_cpe_distill.py "$PARENT" "$DONOR" \
  "$DONOR_DEV" "$REPLAY" "$UPB_STAGE/data/mls23clean/dev.jsonl" "$UPB_FOUNDATION/model.safetensors" > "$H"
PV="$RUN/standalone_provenance.txt"; [[ -e "$PV" ]] && PV="$RUN/standalone_provenance.resume_$(date -u +%Y%m%dT%H%M%SZ).txt"      # a resume never rewrites the first record
{ echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$PV"
[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/standalone/receipts/kab_default.json}" "$RUN/DONOR_RECEIPT.json"
exec "$UPB_PY" "$UPB_REPO/upbn/acquire3.py" --parent "$PARENT" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
  --donor-manifest "$DONOR" --donor-dev-manifest "$DONOR_DEV" --donor-language "$DONOR_LANG" \
  --replay-manifest "$REPLAY" --replay-dev-manifest "$UPB_STAGE/data/mls23clean/dev.jsonl" --out "$RUN/train" "$@"

===== BRANCH trainer-rev7: upbn/argcheck.py, tests, and the diff of upbn/acquire3.py =====
"""Pure checks of the acquisition trainer's arguments (no torch): finite numbers, exact segment exclusion, and the
manifest record a resume must match. Trainer revision 7 (independent adversarial review of 2026-12-13: U-08, U-18,
U-20, N-5). Kept apart from the trainer so that they are tested on any machine."""
from __future__ import annotations

import math

LENGTH = "ː"
MANIFEST_ROLES = ("donor_manifest", "donor_dev_manifest", "replay_manifest", "replay_dev_manifest")


def non_finite(namespace) -> list:
    """Names of float arguments that are NaN or infinite. `x < 0` and `x > 0` are both false for NaN, so a NaN
    weight passed every range check and silently switched its term off."""
    return sorted(k for k, v in vars(namespace).items() if isinstance(v, float) and not math.isfinite(v))


def exclusion_sets(spec: str, key) -> tuple:
    """--exclude-donor-segments as two sets of base keys (`key` = the trainer's normalisation of one item):
    an item WITHOUT a length mark excludes the segment at every length (z excludes z and zː: an emphatic or any
    other segment is held out together with its geminate, as every holdout so far relied on); an item WITH the
    length mark excludes exactly the long segment and leaves the short one (a quantity holdout).
    -> (any_length, exact_long). Length is never stripped from an item that carries it."""
    any_length, exact_long = set(), set()
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        k = key(item)
        if not k or not k.replace(LENGTH, ""):
            raise ValueError(f"--exclude-donor-segments: {item!r} is not a segment")
        (exact_long if LENGTH in k else any_length).add(k)
    return any_length, exact_long


def is_excluded(token_keys, sets) -> bool:
    """Does a row with these segment keys (length marks kept) contain an excluded segment?"""
    any_length, exact_long = sets
    return any(k in exact_long or k.replace(LENGTH, "") in any_length for k in token_keys)


def manifest_problem(stored: dict | None, current: dict) -> str | None:
    """Why a resume must be refused, or None. `current` = {role: (path, sha256)} of the four manifests given now;
    `stored` = what the run being continued recorded: {"by_role": {role: sha256}} since revision 7, or the older
    {path: sha256} record (compared as the multiset of hashes: the paths of an old record carry no role)."""
    if not stored:
        return "--resume: the run being continued recorded no manifest hashes; it cannot be shown to use the same data"
    if isinstance(stored.get("by_role"), dict):
        diff = [r for r in MANIFEST_ROLES if stored["by_role"].get(r) != current[r][1]]
        return f"--resume: manifests differ from the run being continued: {diff}" if diff else None
    old = sorted(v for v in stored.values() if isinstance(v, str))
    new = sorted(sha for _, sha in current.values())
    return None if old == new else "--resume: the manifests' contents differ from the run being continued"

----- tests/test_argcheck.py -----
"""Pure argument checks of the acquisition trainer (upbn/argcheck.py; trainer revision 7)."""
import argparse
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from upbn import argcheck as AC  # noqa: E402


def key(item):
    return item.replace("ˈ", "")          # stands for the trainer's normalisation: stress removed, length KEPT


def test_case_an_item_with_a_length_mark_excludes_the_long_segment_and_only_it():
    """The reviewer's probe: excluding "aː" excluded nothing (length was stripped from the rows, not from the item)."""
    sets = AC.exclusion_sets("aː", key)
    assert sets == (set(), {"aː"})
    assert AC.is_excluded(["b", "aː", "b", "a"], sets) and not AC.is_excluded(["b", "a", "b", "a"], sets)


def test_an_item_without_a_length_mark_excludes_every_length_as_every_holdout_so_far_did():
    sets = AC.exclusion_sets("zˤ, sˤ", key)
    assert sets == ({"zˤ", "sˤ"}, set())
    assert AC.is_excluded(["a", "zˤ"], sets) and AC.is_excluded(["a", "zˤː"], sets) and AC.is_excluded(["sˤː"], sets)
    assert not AC.is_excluded(["z", "s", "zː", "a"], sets)             # the plain twins and their geminates stay


def test_short_and_long_can_be_held_out_apart_and_together():
    both = AC.exclusion_sets("tː,d", key)
    assert AC.is_excluded(["tː"], both) and not AC.is_excluded(["t"], both) and AC.is_excluded(["dː"], both) and AC.is_excluded(["d"], both)
    assert AC.exclusion_sets("", key) == (set(), set()) and not AC.is_excluded(["a"], (set(), set()))
    for bad in ("ː", "ˈ"):
        with pytest.raises(ValueError):
            AC.exclusion_sets(bad, key)


def test_case_nan_and_infinite_arguments_are_named():
    a = argparse.Namespace(twin_keep_weight=float("nan"), ema_decay=float("nan"), twin_weight=1.0, history_noise=float("inf"), clip=-float("inf"), steps=1000, twin_pairs="q:k", lr=None)
    assert AC.non_finite(a) == ["clip", "ema_decay", "history_noise", "twin_keep_weight"]
    assert AC.non_finite(argparse.Namespace(x=0.0, y=-1.5, n=3, s="nan")) == []


def test_case_a_resume_must_use_the_manifests_the_run_started_with():
    now = {r: (f"/data/{r}.jsonl", f"{i}" * 64) for i, r in enumerate(AC.MANIFEST_ROLES)}
    by_role = {"by_role": {r: sha for r, (_, sha) in now.items()}}
    assert AC.manifest_problem(by_role, now) is None
    swapped = {**now, "donor_manifest": ("/data/other.jsonl", "9" * 64)}
    assert "donor_manifest" in AC.manifest_problem(by_role, swapped)
    roles_swapped = {**now, "donor_manifest": now["replay_manifest"], "replay_manifest": now["donor_manifest"]}
    assert "donor_manifest" in AC.manifest_problem(by_role, roles_swapped)          # the same files in other roles is another run
    old = {p: sha for p, sha in now.values()}                                        # a record of revision 6 and before: path -> hash
    assert AC.manifest_problem(old, now) is None
    assert AC.manifest_problem(old, {r: (p + ".moved", sha) for r, (p, sha) in now.items()}) is None   # moved, same contents
    assert AC.manifest_problem(old, swapped) is not None
    assert AC.manifest_problem(None, now) is not None and AC.manifest_problem({}, now) is not None

----- diff upbn/acquire3.py -----
diff --git a/upbn/acquire3.py b/upbn/acquire3.py
index 5db4086..396bb09 100644
--- a/upbn/acquire3.py
+++ b/upbn/acquire3.py
@@ -40,6 +40,7 @@ import torch
 HERE = Path(__file__).resolve().parent
 sys.path.insert(0, str(HERE.parent))
 
+from upbn import argcheck as AC  # noqa: E402
 from upbn import objective3 as O  # noqa: E402
 from upbn import phonetics_v2 as v2  # noqa: E402
 from upbn import schema_v3 as v3  # noqa: E402
@@ -377,8 +378,13 @@ def fresh_encoder(cfg_json: dict, state: dict | None = None):
 def main(argv=None) -> int:
     a = parse(argv)
     device = torch.device(a.device)
+    bad = AC.non_finite(a)
+    if bad:                                                    # NaN passes `< 0` and `> 0` alike: it switched a term off without a word
+        raise SystemExit(f"arguments that are not finite numbers: {bad}")
     if a.history_noise < 0:
         raise SystemExit("--history-noise must be >= 0")
+    if a.twin_pairs.strip():
+        parse_pairs(a.twin_pairs, "--twin-pairs")              # always, not only with a retention term
     if not a.resume and a.out.exists() and any(a.out.iterdir()):
         # a finished run, or the partial output of a run that died: a fresh start there would append to its logs and
         # keep its checkpoints next to the new ones. Continue it with --resume or use a new directory.
@@ -437,6 +443,7 @@ def main(argv=None) -> int:
     if ck.get("schema") != T.CHECKPOINT_SCHEMA:
         raise SystemExit(f"{src} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
     parent_sha = T.sha256(a.parent)
+    manifests_now = {r: (getattr(a, r), T.sha256(getattr(a, r))) for r in AC.MANIFEST_ROLES}
     if a.resume:
         was = ck.get("parent") or {}
         if was.get("sha256") != parent_sha or was.get("weights") != a.parent_weights:
@@ -450,6 +457,9 @@ def main(argv=None) -> int:
             raise SystemExit(f"--resume: options differ from the run being continued (stored, given): {diff}")
         if contrast_history_problem(ck["config"], a):
             raise SystemExit(contrast_history_problem(ck["config"], a))
+        mp = AC.manifest_problem(ck["config"].get("manifests_sha256"), manifests_now)
+        if mp:                                                 # the data of a resumed run is the data it started with
+            raise SystemExit(mp)
         if int(ck["step"]) > last_step:
             raise SystemExit(f"--resume: the checkpoint is at step {ck['step']}, beyond the last step {last_step}")
     model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
@@ -464,11 +474,14 @@ def main(argv=None) -> int:
 
     donor_raw = [r for r in read_manifest(a.donor_manifest, 0, []) if str(r.get("language")) == a.donor_language]
     donor_dev_raw = [r for r in read_manifest(a.donor_dev_manifest, 0, []) if str(r.get("language")) == a.donor_language]
-    excl = {v2.base_segment_key(v2.normalize_ipa(s.strip(), seg_cfg)) for s in a.exclude_donor_segments.split(",") if s.strip()}
+    try:
+        excl_sets = AC.exclusion_sets(a.exclude_donor_segments, lambda item: v2.base_segment_key(v2.normalize_ipa(item, seg_cfg)))
+    except ValueError as exc:
+        raise SystemExit(str(exc))
+    excl = sorted(excl_sets[0] | excl_sets[1])
     removed = 0
     if excl:
-        keep_rows = [r for r in donor_raw if not any(v2.base_segment_key(t.text).replace("ː", "") in excl
-                                                    for t in v2.segment_utterance(r["ipa"], seg_cfg))]
+        keep_rows = [r for r in donor_raw if not AC.is_excluded([v2.base_segment_key(t.text) for t in v2.segment_utterance(r["ipa"], seg_cfg)], excl_sets)]
         removed, donor_raw = len(donor_raw) - len(keep_rows), keep_rows
     order_key = lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest()  # noqa: E731
     if a.max_donor_rows:
@@ -523,7 +536,7 @@ def main(argv=None) -> int:
             if not atomic_added:
                 raise SystemExit("--atomic-add-donor-segments: the parent's vocabulary already holds every donor segment; nothing to add")
     if enc.arm == "atomic_fixed":
-        bad = atomic_extension_problems(a.atomic_add_donor_segments, bool(a.resume), ck["config"] if a.resume else None, set(enc.seg_to_id), donor_keys, excl, v2.base_segment_key)
+        bad = atomic_extension_problems(a.atomic_add_donor_segments, bool(a.resume), ck["config"] if a.resume else None, set(enc.seg_to_id), donor_keys, set(excl), v2.base_segment_key)
         if bad:
             raise SystemExit("atomic vocabulary: " + "; ".join(bad))
 
@@ -556,7 +569,7 @@ def main(argv=None) -> int:
     donor_dev, _ = cache(donor_dev_raw[:a.max_dev_rows or 200])
     replay, _ = cache(replay_raw)
     replay_dev, _ = cache(replay_dev_raw[:a.max_dev_rows] if a.max_dev_rows else replay_dev_raw)
-    pairs = dict(x.split(":") for x in a.twin_pairs.split(",") if x.strip())
+    pairs = parse_pairs(a.twin_pairs, "--twin-pairs") if a.twin_pairs.strip() else {}
     feat = {"segments": 0, "unknown_symbol": 0, "atomic_unknown": 0, "atomic_fallback_base": 0, "unknown_language_rows": 0}
 
     def pack_of(ipa: str, lang: str | None) -> dict:
@@ -658,7 +671,7 @@ def main(argv=None) -> int:
         "trainable_encoder_parameters": sum(p.numel() for p in encoder_params), "featurization": feat,
         "languages": list(enc.cfg.languages), "twin_pairs": pairs,
         **({"retain_pairs_parsed": retain_pairs, "retain_rows": len(retain_rows)} if a.retain_weight > 0 else {}),
-        "manifests_sha256": {str(p): T.sha256(p) for p in (a.donor_manifest, a.donor_dev_manifest, a.replay_manifest, a.replay_dev_manifest)},
+        "manifests_sha256": {**{str(p): sha for p, sha in manifests_now.values()}, "by_role": {r: sha for r, (p, sha) in manifests_now.items()}},
     })
     write_json(a.out / "config.json", config)
     t0 = time.time()

===== RUNTIME REPOSITORY: diff of the fix branch against its main =====
diff --git a/.github/workflows/hybrid-tests.yml b/.github/workflows/hybrid-tests.yml
index 66174d5..251be14 100644
--- a/.github/workflows/hybrid-tests.yml
+++ b/.github/workflows/hybrid-tests.yml
@@ -3,11 +3,11 @@
 name: hybrid-tests
 on:
   push:
-    paths: ["hybrid/**", "frankenstein/frankenstein_s2s/**", "frankenstein/e1/tools_bench.py",
+    paths: ["hybrid/**", "labs/phoneme_tts/**", "frankenstein/frankenstein_s2s/**", "frankenstein/e1/tools_bench.py",
             "labs/multilingual/scripts/agentbench/**", "v2/src/mynah_v2/agent/**", "pyproject.toml", "uv.lock",
             "scripts/check_env.py", ".github/workflows/hybrid-tests.yml"]
   pull_request:
-    paths: ["hybrid/**", "pyproject.toml", "uv.lock", "scripts/check_env.py", ".github/workflows/hybrid-tests.yml"]
+    paths: ["hybrid/**", "labs/phoneme_tts/**", "pyproject.toml", "uv.lock", "scripts/check_env.py", ".github/workflows/hybrid-tests.yml"]
 jobs:
   unit:
     runs-on: ubuntu-latest
diff --git a/hybrid/tests/test_g2p_versions.py b/hybrid/tests/test_g2p_versions.py
index c7c519e..9fb038f 100644
--- a/hybrid/tests/test_g2p_versions.py
+++ b/hybrid/tests/test_g2p_versions.py
@@ -227,3 +227,54 @@ def test_word_pairs_counts_what_it_cannot_compare():
     st = {}
     assert G.word_pairs(al, ipa, st) == [("x", "X")]
     assert st == {"entries": 3, "compared": 1, "missing_path": 1, "word_count_mismatch": 1, "words": 1}
+
+
+# --- independent adversarial review of 2026-12-13 (M-01, M-08, M-09, M-10, N-6) ----------------------------------------
+def test_case_a_manifest_that_cannot_be_read_is_an_error_and_an_absent_one_is_the_released_default(tmp_path):
+    """A corrupt manifest was read as "v1 tables, no stress"; a JSON list crashed keep_stress with an AttributeError
+    and read as v1 for the tables. Both served a model with a front end it was not trained with, silently."""
+    from hybrid.tts.phonemes.server import manifest_g2p_tables, manifest_keep_stress, read_manifest
+    assert read_manifest(str(tmp_path)) == {} and manifest_keep_stress(str(tmp_path)) is False        # no manifest: legacy folder
+    for text in ("{corrupt json", "[1, 2, 3]", '"v2"', "null", ""):
+        (tmp_path / "manifest.json").write_text(text)
+        for fn in (manifest_g2p_tables, manifest_keep_stress, read_manifest):
+            with pytest.raises(ValueError):
+                fn(str(tmp_path))
+    (tmp_path / "manifest.json").write_text(json.dumps({"keep_stress": "yes"}))
+    with pytest.raises(ValueError):
+        manifest_keep_stress(str(tmp_path))
+    (tmp_path / "manifest.json").write_text(json.dumps({"keep_stress": True, "g2p_tables": "v2"}))
+    assert manifest_keep_stress(str(tmp_path)) is True and manifest_g2p_tables(str(tmp_path)) == "v2"
+
+
+def test_case_an_empty_language_list_is_not_a_licence_to_serve_every_language():
+    from hybrid.tts.phonemes.server import check_manifest
+    check_manifest(["xx", "zz"], None)                      # the model declares no list (legacy folder): nothing to check
+    check_manifest(["zu"], ["zu", "sw"])
+    for trained in ([], (), "zu", {}):
+        with pytest.raises(ValueError):
+            check_manifest(["xx"], trained)
+    with pytest.raises(ValueError):
+        check_manifest(["xx", "zu"], ["zu"])
+
+
+def test_case_the_rewrites_path_of_the_comparison_tool_accepts_keep_stress(tmp_path):
+    """backend_for_map(..., rewrites_json=...) wrapped phonemize without keep_stress: every call crashed."""
+    import rule_g2p as G
+    rw = tmp_path / "rw.json"; rw.write_text(json.dumps([["n", "ŋ"]]))
+    csvp = LAB / "g2p" / "v2" / "zu.csv"
+    plain, rewritten = G.backend_for_map(csvp), G.backend_for_map(csvp, rewrites_json=str(rw))
+    a, b = G.ours_of(["abantu"], plain), G.ours_of(["abantu"], rewritten)
+    assert "n" in a[0] and b == [x.replace("n", "ŋ") for x in a] and b != a
+    assert rewritten.phonemize(["abantu"], keep_stress=True) == [x.replace("n", "ŋ") for x in plain.phonemize(["abantu"], keep_stress=True)]
+
+
+def test_case_words_of_refuses_an_unknown_table_version_like_the_backends_do():
+    assert IW.words_of("a/b", "sw", "v1") == ["a/b"] and IW.words_of("a/b", "sw", None) == ["a/b"]
+    with pytest.raises(ValueError):
+        IW.words_of("a/b", "sw", "v99")
+
+
+def test_case_a_word_without_a_syllable_loses_the_stress_marks_it_came_with():
+    assert IW.swahili_penultimate_stress("ˈstr") == "str"
+    assert "ˈ" in IW.swahili_penultimate_stress("mtoto") and IW.swahili_penultimate_stress("mtoto").replace("ˈ", "") == "mtoto"
diff --git a/hybrid/tts/phonemes/server.py b/hybrid/tts/phonemes/server.py
index 671f645..108cc26 100644
--- a/hybrid/tts/phonemes/server.py
+++ b/hybrid/tts/phonemes/server.py
@@ -72,34 +72,52 @@ def rss_gb(key="VmRSS"):
 
 
 def check_manifest(langs, trained) -> None:
-    """A served language the model was not trained on is a start error, never a warning (it would be read as noise)."""
-    trained = set(trained or [])
-    extra = sorted(set(langs) - trained) if trained else []
+    """A served language the model was not trained on is a start error, never a warning (it would be read as noise).
+    ``trained`` is the manifest's language list. None = the model declares none (a folder from before manifests
+    listed languages): nothing can be checked and nothing is refused, as before. A list that is PRESENT but empty
+    is a broken manifest, not a licence to serve every language (it used to be read as one)."""
+    if trained is None:
+        return
+    if isinstance(trained, (str, bytes)) or not isinstance(trained, (list, tuple, set, frozenset)) or not trained:
+        raise ValueError(f"the phoneme model's manifest lists no usable languages ({trained!r}): it cannot be served")
+    trained = set(trained)
+    extra = sorted(set(langs) - trained)
     if extra:
         raise ValueError(f"languages {extra} are not in the phoneme model's manifest {sorted(trained)}: "
                          "drop them from --phoneme-langs")
 
 
-def manifest_keep_stress(model_dir: str) -> bool:
-    """Whether a frozen model was trained on IPA with word stress (its manifest.json "keep_stress", default no)."""
+def read_manifest(model_dir: str) -> dict:
+    """A frozen model's manifest.json. An ABSENT file is {} (folders from before manifests: the released defaults
+    apply). A file that is there but unreadable, not JSON or not an object is an ERROR: it used to be read as
+    "v1 tables, no stress" (or to crash with an AttributeError on a JSON list), which serves a v2 or stressed model
+    with the wrong front end without a word."""
     m = _P(model_dir) / "manifest.json"
+    if not m.exists():
+        return {}
     try:
-        return bool(json.loads(m.read_text()).get("keep_stress", False)) if m.exists() else False
-    except (OSError, ValueError):
-        return False
+        data = json.loads(m.read_text(encoding="utf-8"))
+    except (OSError, ValueError) as exc:
+        raise ValueError(f"{m} cannot be read as JSON ({type(exc).__name__}): the model's front end is unknown") from exc
+    if not isinstance(data, dict):
+        raise ValueError(f"{m} is not a JSON object: the model's front end is unknown")
+    return data
+
+
+def manifest_keep_stress(model_dir: str) -> bool:
+    """Whether a frozen model was trained on IPA with word stress (its manifest.json "keep_stress", default no)."""
+    v = read_manifest(model_dir).get("keep_stress", False)
+    if not isinstance(v, bool):
+        raise ValueError(f"manifest.json: keep_stress must be true or false, not {v!r}")
+    return v
 
 
 def manifest_g2p_tables(model_dir: str) -> str:
-    """The rule-table version a frozen model was trained on (its manifest.json "g2p_tables"; v1 when absent, as for
-    every released model, or when the manifest is missing or unreadable). A version this engine does not know is an
-    error (a model is never served with other tables than its own)."""
+    """The rule-table version a frozen model was trained on (its manifest.json "g2p_tables"; v1 when the key or the
+    whole file is absent, as for every released model). A manifest that cannot be read, or a version this engine
+    does not know, is an error (a model is never served with other tables than its own)."""
     from hybrid.tts.phonemes.frontend import g2p_tables_of
-    m = _P(model_dir) / "manifest.json"
-    try:
-        data = json.loads(m.read_text()) if m.exists() else {}
-    except (OSError, ValueError):
-        data = {}
-    return g2p_tables_of(data if isinstance(data, dict) else {})
+    return g2p_tables_of(read_manifest(model_dir))
 
 
 def main():  # pragma: no cover - model process
diff --git a/labs/phoneme_tts/ipa_words.py b/labs/phoneme_tts/ipa_words.py
index f40ae2f..0afa598 100644
--- a/labs/phoneme_tts/ipa_words.py
+++ b/labs/phoneme_tts/ipa_words.py
@@ -82,7 +82,7 @@ def swahili_penultimate_stress(ipa: str) -> str:
 
     nuclei = [i for i, atom in enumerate(atoms) if is_nucleus(atom)]
     if not nuclei:
-        return ipa
+        return "".join(atoms)                          # no syllable to stress: the word WITHOUT the marks it came with
     target = nuclei[-2] if len(nuclei) > 1 else nuclei[-1]
     onset = target
     while onset > 0 and not is_nucleus(atoms[onset - 1]):
@@ -229,7 +229,10 @@ def words_of(text: str, lang: str | None = None, g2p_tables: str | None = None)
     v1 (default): exactly the split the released models were trained with. v2: boundaries resolved before the G2P
     (split_token_v2: punctuation inside a token separates words, quotes are quotes, Hausa 'y kept)."""
     import unicodedata
-    if (g2p_tables or DEFAULT_G2P_TABLES) == "v2":
+    version = g2p_tables or DEFAULT_G2P_TABLES
+    if version not in G2P_TABLES:                      # as RuleG2P does: an unknown version is never read as v1
+        raise ValueError(f"unknown G2P table version {version!r}; known: {list(G2P_TABLES)}")
+    if version == "v2":
         return [w for tok in text.split() for w in split_token_v2(tok, lang)]
     out = []
     for w in text.split():
diff --git a/labs/phoneme_tts/rule_g2p.py b/labs/phoneme_tts/rule_g2p.py
index 51c2c97..e69b314 100644
--- a/labs/phoneme_tts/rule_g2p.py
+++ b/labs/phoneme_tts/rule_g2p.py
@@ -105,8 +105,8 @@ def backend_for_map(map_path, rewrites_json: str = ""):
         extra = json.loads(Path(rewrites_json).read_text())
         base = be.phonemize
 
-        def phonemize(words, separator=None, strip=True):
-            out = base(words)
+        def phonemize(words, separator=None, strip=True, keep_stress=False):     # the signature RuleG2P.phonemize has: callers pass keep_stress
+            out = base(words, keep_stress=keep_stress)
             for a, b in extra:
                 out = [x.replace(a, b) for x in out]
             return out

===== RUNTIME REPOSITORY: hybrid/tts/phonemes/server.py (full, after the change) =====
#!/usr/bin/env python3
"""A phoneme-input Pocket TTS (labs/phoneme_tts frozen model) as a JSON-lines talker process, tensor-batched across
sessions and streaming.

Same wire protocol as pocket_server.py / africa_batch_server.py (procs.PocketProc + PhonemeTalker):

stdin   voice {id, lang, voice} / say {ss, sid, lang, voice, text, epoch} / cancel {ss, epoch} / mem / close / quit
stdout  ready / voice / audio {ss, sid, sr, pcm16} / done / cancelled / error / mem / bye

Continuous batching (default, ``--batching continuous``): ``--batch-size`` slots step together; a ``say`` job takes a
free slot at the next chunk boundary (every ``--emit-ms``) while the others keep speaking, so nobody waits for a batch
to finish (batch.ContinuousPhonemeTTS). Each slot keeps its session, language, IPA and voice; a ``cancel`` stops that
session's rows between two steps. ``--batching batch``: the earlier fixed batches (jobs arriving during a batch wait).

Text -> IPA: phoneme_frontend.PhonemeFrontend (= labs/phoneme_tts/ipa_words.py, the training conversion), G2P per
language from the profile (eu: espeak-ng; africa: espeak-ng for sw/am, our rule tables, labs/phoneme_tts/g2p, for the others) or --g2p.
Needs phonemizer + libespeak-ng (GPL-3.0, installed by the user in this process's environment, never bundled).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[3]))   # run by path in its own Python: find the repo
from hybrid.tts.phonemes.batch import DEFAULTS, collect_batch                    # noqa: E402
from hybrid.tts.phonemes.frontend import PhonemeFrontend, parse_g2p, served      # noqa: E402

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")


def parse_voices(items: list) -> dict:
    """["it=/v/it.wav", "default=/v/x.wav"] -> {lang: path} (pure)."""
    out = {}
    for x in items or []:
        k, sep, v = x.partition("=")
        if not sep or not k or not v:
            raise ValueError(f"bad --voice {x!r}: expected LANG=reference.wav (or default=...)")
        out[k.strip()] = v.strip()
    return out


def resolve_voice(voice: str, lang: str, voices: dict, exists=os.path.exists) -> str:
    """The reference recording for a session: its own voice if it is an audio file, else the language's default
    (--voice LANG=...), else --voice default=... . Kyutai predefined voices (native:...) are states of the released
    weights and do not fit these models: they fall back to the defaults too (pure with the given ``exists``)."""
    v = (voice or "").strip()
    if v and not v.startswith("native:") and v.lower().endswith(AUDIO_EXT) and exists(v):
        return v
    for key in (lang, "default"):
        if voices.get(key):
            return voices[key]
    raise ValueError(f"no voice for {lang!r}: the session gave {voice!r}; pass --voice {lang}=reference.wav or "
                     f"--voice default=reference.wav")


def rss_gb(key="VmRSS"):
    try:
        for line in open("/proc/self/status"):
            if line.startswith(key + ":"):
                return round(int(line.split()[1]) / 2 ** 20, 3)
    except OSError:
        pass
    return -1.0


def check_manifest(langs, trained) -> None:
    """A served language the model was not trained on is a start error, never a warning (it would be read as noise).
    ``trained`` is the manifest's language list. None = the model declares none (a folder from before manifests
    listed languages): nothing can be checked and nothing is refused, as before. A list that is PRESENT but empty
    is a broken manifest, not a licence to serve every language (it used to be read as one)."""
    if trained is None:
        return
    if isinstance(trained, (str, bytes)) or not isinstance(trained, (list, tuple, set, frozenset)) or not trained:
        raise ValueError(f"the phoneme model's manifest lists no usable languages ({trained!r}): it cannot be served")
    trained = set(trained)
    extra = sorted(set(langs) - trained)
    if extra:
        raise ValueError(f"languages {extra} are not in the phoneme model's manifest {sorted(trained)}: "
                         "drop them from --phoneme-langs")


def read_manifest(model_dir: str) -> dict:
    """A frozen model's manifest.json. An ABSENT file is {} (folders from before manifests: the released defaults
    apply). A file that is there but unreadable, not JSON or not an object is an ERROR: it used to be read as
    "v1 tables, no stress" (or to crash with an AttributeError on a JSON list), which serves a v2 or stressed model
    with the wrong front end without a word."""
    m = _P(model_dir) / "manifest.json"
    if not m.exists():
        return {}
    try:
        data = json.loads(m.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{m} cannot be read as JSON ({type(exc).__name__}): the model's front end is unknown") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{m} is not a JSON object: the model's front end is unknown")
    return data


def manifest_keep_stress(model_dir: str) -> bool:
    """Whether a frozen model was trained on IPA with word stress (its manifest.json "keep_stress", default no)."""
    v = read_manifest(model_dir).get("keep_stress", False)
    if not isinstance(v, bool):
        raise ValueError(f"manifest.json: keep_stress must be true or false, not {v!r}")
    return v


def manifest_g2p_tables(model_dir: str) -> str:
    """The rule-table version a frozen model was trained on (its manifest.json "g2p_tables"; v1 when the key or the
    whole file is absent, as for every released model). A manifest that cannot be read, or a version this engine
    does not know, is an error (a model is never served with other tables than its own)."""
    from hybrid.tts.phonemes.frontend import g2p_tables_of
    return g2p_tables_of(read_manifest(model_dir))


def main():  # pragma: no cover - model process
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="frozen model folder (model.safetensors, model.yaml, manifest.json)")
    ap.add_argument("--profile", default="eu", choices=["eu", "africa"])
    ap.add_argument("--tokenizer", default="", help="IPA tokenizer (default: in the folder or named by smoke.yaml)")
    ap.add_argument("--n-bins", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--langs", default="", help="served codes (default: every language of the profile)")
    ap.add_argument("--g2p", default="", help="LANG=espeak|rules|<registered> overrides, comma-separated")
    ap.add_argument("--voice", action="append", default=[], help="LANG=reference.wav or default=reference.wav")
    ap.add_argument("--temperature", type=float, default=DEFAULTS["temp"])
    ap.add_argument("--cfg", type=float, default=DEFAULTS["cfg"], help="classifier-free guidance (1 = off)")
    ap.add_argument("--eos-threshold", type=float, default=DEFAULTS["eos_threshold"])
    ap.add_argument("--eos-countdown", type=int, default=DEFAULTS["eos_countdown"])
    ap.add_argument("--max-frames", type=int, default=DEFAULTS["max_frames"])
    ap.add_argument("--voice-sec", type=float, default=DEFAULTS["voice_sec"])
    ap.add_argument("--batch-size", type=int, default=8, help="slots (rows that speak at once)")
    ap.add_argument("--batching", default="continuous", choices=["continuous", "batch"])
    ap.add_argument("--kv-capacity", type=int, default=768, help="continuous: FlowLM positions held (rebased when full)")
    ap.add_argument("--graphs", default="on", choices=["on", "off"], help="continuous: the decode step as a CUDA graph")
    ap.add_argument("--precision", default="w4", choices=["w4", "w8", "bf16", "fp32"],
                    help="continuous: transformer weights int4 (w4, default) / int8 (w8) with bf16 activations and KV, "
                         "or bf16, or fp32 as trained")
    ap.add_argument("--batch-wait-ms", type=float, default=12.0)
    ap.add_argument("--emit-ms", type=float, default=160.0)
    ap.add_argument("--lead-s", type=float, default=2.0,
                    help="continuous: pause stepping while every live row has this much audio ahead of real time "
                         "(the GPU is shared with the ears and the LLM; 0 = always step)")
    ap.add_argument("--espeak-require", action="store_true", help=argparse.SUPPRESS)   # the default now; kept for old command lines
    ap.add_argument("--espeak-any", action="store_true",
                    help="start with another espeak-ng than the training one (1.51): its IPA may differ (warns)")
    ap.add_argument("--keep-stress", action="store_true",
                    help="IPA with word stress (ˈ ˌ); default: the model folder's manifest.json \"keep_stress\"")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    lock = threading.Lock()

    def emit(o):
        with lock:
            out.write(json.dumps(o, ensure_ascii=False) + "\n")
            out.flush()

    try:
        g2p = parse_g2p(a.g2p, a.profile)
        langs = served(a.langs, g2p)
        g2p = {c: g2p[c] for c in langs}
        voices = parse_voices(a.voice)
        espeak = {}
        if "espeak" in g2p.values():
            from hybrid.tts.phonemes.frontend import setup_espeak
            espeak = setup_espeak(require=not a.espeak_any)
        keep_stress = a.keep_stress or manifest_keep_stress(a.model)
        g2p_tables = manifest_g2p_tables(a.model)
        front = PhonemeFrontend(g2p, keep_stress=keep_stress, g2p_tables=g2p_tables)
        for c in langs:                                   # load every G2P now: a missing package fails at start
            front.backend(c)
        import numpy as np
        import torch
        from hybrid.tts.phonemes.batch import PhonemeBatchTTS
        if a.threads:
            torch.set_num_threads(a.threads)
        dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
        sr_probe = 24000
        emit_frames = max(1, int(round(a.emit_ms / 1000 * 12.5)))
        tts = PhonemeBatchTTS.load(a.model, device=dev, tokenizer=a.tokenizer, n_bins=a.n_bins,
                                   temp=a.temperature, cfg=a.cfg, eos_threshold=a.eos_threshold,
                                   eos_countdown=a.eos_countdown, max_frames=a.max_frames, voice_sec=a.voice_sec,
                                   emit_frames=emit_frames)
        sr = tts.sr or sr_probe
        check_manifest(langs, tts.info.get("languages"))
    except Exception as e:  # noqa: BLE001 - a clean startup error, never a hung wait_ready
        emit({"ev": "error", "op": "load", "error": f"{type(e).__name__}: {str(e)[:400]}"})
        return

    def mem():
        d = {"rss_gb": rss_gb(), "rss_peak_gb": rss_gb("VmHWM"), "tensor_batch": True, "batch_size": a.batch_size}
        if dev != "cpu":
            d.update(cuda_allocated_gb=round(torch.cuda.memory_allocated() / 2 ** 30, 3),
                     cuda_reserved_gb=round(torch.cuda.memory_reserved() / 2 ** 30, 3),
                     cuda_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
        return d

    emit({"ev": "ready", "backend": "phoneme-pocket", "profile": a.profile, "device": dev, "sr": sr,
          "languages": list(langs), "g2p": g2p, "g2p_tables": g2p_tables, "espeak": espeak, **tts.info,
          "sampler": {"temp": a.temperature, "cfg": a.cfg, "eos_threshold": a.eos_threshold,
                      "eos_countdown": a.eos_countdown, "max_frames": a.max_frames, "voice_sec": a.voice_sec},
          "batch_size": a.batch_size, **mem()})
    jobs: queue.Queue = queue.Queue()
    floor: dict = {}

    def reader():
        for line in sys.stdin:
            try:
                c = json.loads(line)
            except ValueError:
                continue
            op = c.get("op")
            if op == "cancel":                            # applied at once, also to a running batch
                ss = c["ss"]
                floor[ss] = max(floor.get(ss, 0), int(c["epoch"]))
                emit({"ev": "cancelled", "ss": ss, "epoch": c["epoch"]})
                continue
            if op == "close":
                continue
            if op == "quit":
                jobs.put({"op": "quit"})
                return
            jobs.put(c)
        jobs.put({"op": "quit"})                          # stdin closed (the server is gone): exit

    threading.Thread(target=reader, daemon=True).start()
    if a.batching == "continuous":
        return serve_continuous(a, tts, front, g2p, langs, voices, sr, jobs, floor, emit, mem)
    pushback = None
    while True:
        c, pushback = (pushback, None) if pushback is not None else (jobs.get(), None)
        op = c.get("op")
        if op == "quit":
            break
        if op == "mem":
            emit({"ev": "mem", "id": c.get("id"), **mem()})
            continue
        if op == "voice":
            try:
                if c["lang"] not in g2p:
                    raise ValueError(f"language {c['lang']!r} not served (served: {list(langs)})")
                t0 = time.monotonic()
                tts.voice_latents(resolve_voice(c.get("voice", ""), c["lang"], voices))
                emit({"ev": "voice", "id": c.get("id"), "lang": c["lang"], "sr": sr,
                      "load_s": round(time.monotonic() - t0, 3), **mem()})
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "voice", "id": c.get("id"), "error": f"{type(e).__name__}: {e}"})
            continue
        if op != "say":
            emit({"ev": "error", "op": op, "error": f"unknown op {op!r}"})
            continue
        batch, pushback = collect_batch(c, lambda t: jobs.get(timeout=t), a.batch_size, a.batch_wait_ms / 1000.0,
                                        time.monotonic)
        items, meta = [], []
        for x in batch:
            ss = x["ss"]
            if int(x["epoch"]) < floor.get(ss, 0):
                emit({"ev": "cancelled", "ss": ss, "sid": x["sid"]})
                continue
            try:
                if x["lang"] not in g2p:
                    raise ValueError(f"language {x['lang']!r} not served (served: {list(langs)})")
                ipa = front.ipa(x.get("text", ""), x["lang"])
                if not ipa:                               # punctuation / symbols only: nothing to say
                    emit({"ev": "done", "ss": ss, "sid": x["sid"], "audio_s": 0.0, "gen_s": 0.0, "batch_n": 0})
                    continue
                lat = tts.voice_latents(resolve_voice(x.get("voice", ""), x["lang"], voices))
                items.append((ipa, lat))
                meta.append(x)
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "say", "ss": ss, "sid": x.get("sid"),
                      "error": f"{type(e).__name__}: {str(e)[:300]}"})
        if not items:
            continue
        t0 = time.monotonic()
        first = [None] * len(items)
        n = [0] * len(items)
        emit_n = max(1, int(sr * a.emit_ms / 1000))
        acc = [[] for _ in items]

        def flush(b):
            if not acc[b]:
                return
            pcm = np.concatenate(acc[b])
            acc[b] = []
            emit({"ev": "audio", "ss": meta[b]["ss"], "sid": meta[b]["sid"], "sr": sr,
                  "pcm16": base64.b64encode((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()).decode()})

        def stop(b):
            return int(meta[b]["epoch"]) < floor.get(meta[b]["ss"], 0)
        try:
            for ev, b, x in tts.stream(items, stop=stop):
                if ev == "audio":
                    if stop(b):
                        continue
                    if first[b] is None:
                        first[b] = time.monotonic() - t0
                    acc[b].append(x)
                    n[b] += len(x)
                    if sum(len(y) for y in acc[b]) >= emit_n:
                        flush(b)
                elif ev == "end":
                    m = meta[b]
                    if x.get("stopped") or stop(b):
                        acc[b] = []
                        emit({"ev": "cancelled", "ss": m["ss"], "sid": m["sid"]})
                        continue
                    flush(b)
                    emit({"ev": "done", "ss": m["ss"], "sid": m["sid"],
                          "first_audio_ms": round(first[b] * 1e3, 1) if first[b] is not None else None,
                          "audio_s": round(n[b] / sr, 3), "gen_s": round(time.monotonic() - t0, 3),
                          "batch_n": len(items), "frames": x.get("frames"),
                          **({"max_frames": True} if x.get("max_frames") else {})})
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            for m in meta:
                emit({"ev": "error", "op": "say", "ss": m.get("ss"), "sid": m.get("sid"),
                      "error": f"{type(e).__name__}: {str(e)[:300]}"})
    try:
        emit({"ev": "bye", **mem()})
    except BrokenPipeError:
        pass


def serve_continuous(a, tts, front, g2p, langs, voices, sr, jobs, floor, emit, mem):  # pragma: no cover - model
    """The talker loop with continuous batching: commands are taken between steps, jobs join free slots."""
    import collections
    import numpy as np
    from hybrid.tts.phonemes.batch import ContinuousPhonemeTTS
    ct = ContinuousPhonemeTTS(tts, slots=a.batch_size, capacity=a.kv_capacity, graphs=a.graphs == "on",
                              precision=a.precision)
    waiting: collections.deque = collections.deque()      # (meta, ipa, voice latents), first come first served
    live: dict = {}                                       # (ss, sid) -> {"m", "t0", "first", "n", "acc"}
    emit_n = max(1, int(sr * a.emit_ms / 1000))

    def cancelled(m) -> bool:
        return int(m["epoch"]) < floor.get(m["ss"], 0)

    def take(c) -> bool:                                  # False on quit
        op = c.get("op")
        if op == "quit":
            return False
        if op == "mem":
            emit({"ev": "mem", "id": c.get("id"), "slots_busy": sum(1 for k in ct.keys if k is not None),
                  "waiting": len(waiting), **mem()})
        elif op == "voice":
            try:
                if c["lang"] not in g2p:
                    raise ValueError(f"language {c['lang']!r} not served (served: {list(langs)})")
                t0 = time.monotonic()
                tts.voice_latents(resolve_voice(c.get("voice", ""), c["lang"], voices))
                emit({"ev": "voice", "id": c.get("id"), "lang": c["lang"], "sr": sr,
                      "load_s": round(time.monotonic() - t0, 3), **mem()})
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "voice", "id": c.get("id"), "error": f"{type(e).__name__}: {e}"})
        elif op == "say":
            ss = c["ss"]
            try:
                if cancelled(c):
                    emit({"ev": "cancelled", "ss": ss, "sid": c["sid"]})
                    return True
                if c["lang"] not in g2p:
                    raise ValueError(f"language {c['lang']!r} not served (served: {list(langs)})")
                ipa = front.ipa(c.get("text", ""), c["lang"])
                if not ipa:                               # punctuation / symbols only: nothing to say
                    emit({"ev": "done", "ss": ss, "sid": c["sid"], "audio_s": 0.0, "gen_s": 0.0, "batch_n": 0})
                    return True
                lat = tts.voice_latents(resolve_voice(c.get("voice", ""), c["lang"], voices))
                waiting.append((dict(c, t_arr=time.monotonic()), ipa, lat))
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "say", "ss": ss, "sid": c.get("sid"),
                      "error": f"{type(e).__name__}: {str(e)[:300]}"})
        else:
            emit({"ev": "error", "op": op, "error": f"unknown op {op!r}"})
        return True

    def flush(k):
        r = live[k]
        if r["acc"]:
            pcm = np.concatenate(r["acc"])
            r["acc"] = []
            emit({"ev": "audio", "ss": r["m"]["ss"], "sid": r["m"]["sid"], "sr": sr,
                  "pcm16": base64.b64encode((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()).decode()})

    while True:
        idle = not ct.busy() and not waiting
        try:
            c = jobs.get() if idle else jobs.get_nowait()
            while True:
                if not take(c):
                    emit({"ev": "bye", **mem()})
                    return
                c = jobs.get_nowait()
        except queue.Empty:
            pass
        while waiting and cancelled(waiting[0][0]):       # cancelled before it started
            m = waiting.popleft()[0]
            emit({"ev": "cancelled", "ss": m["ss"], "sid": m["sid"]})
        try:
            while waiting and ct.can_admit():
                m, ipa, lat = waiting.popleft()
                k = (m["ss"], m["sid"])
                live[k] = {"m": m, "first": None, "n": 0, "acc": []}   # in live first: a crash below fails it too
                try:
                    ct.admit(k, ipa, lat)
                except ValueError as e:                   # this request alone cannot fit: fail it, keep the rest
                    live.pop(k)
                    emit({"ev": "error", "op": "say", "ss": m["ss"], "sid": m["sid"], "error": str(e)[:300]})
            stopping = False
            for k, r in live.items():
                if cancelled(r["m"]):
                    ct.stop(k)
                    stopping = True
            if a.lead_s > 0 and live and not stopping and not (waiting and ct.can_admit()):
                now = time.monotonic()               # audio ahead of playback, the least served row first
                ahead = min((r["n"] / sr - (now - r["t0a"])) if r.get("t0a") else 0.0 for r in live.values())
                if ahead > a.lead_s:
                    time.sleep(min(0.02, ahead - a.lead_s))
                    continue
            for k, ev, x in ct.step():
                r = live.get(k)
                if r is None:
                    continue
                m = r["m"]
                if ev == "audio":
                    if cancelled(m):
                        continue
                    if r["first"] is None:
                        r["first"] = time.monotonic() - m["t_arr"]
                        r["t0a"] = time.monotonic()
                    r["acc"].append(x)
                    r["n"] += len(x)
                    if sum(len(y) for y in r["acc"]) >= emit_n:
                        flush(k)
                else:
                    live.pop(k)
                    if x.get("stopped") or cancelled(m):
                        emit({"ev": "cancelled", "ss": m["ss"], "sid": m["sid"]})
                        continue
                    if r["acc"]:
                        flush_done(r, emit, sr)
                    emit({"ev": "done", "ss": m["ss"], "sid": m["sid"],
                          "first_audio_ms": round(r["first"] * 1e3, 1) if r["first"] is not None else None,
                          "audio_s": round(r["n"] / sr, 3), "gen_s": round(time.monotonic() - m["t_arr"], 3),
                          "batch_n": len(live) + 1, "frames": x.get("frames"),
                          **({"max_frames": True} if x.get("max_frames") else {})})
        except Exception as e:  # noqa: BLE001 - fail the rows in flight, keep serving
            import traceback
            traceback.print_exc()
            for k, r in list(live.items()):
                emit({"ev": "error", "op": "say", "ss": r["m"]["ss"], "sid": r["m"]["sid"],
                      "error": f"{type(e).__name__}: {str(e)[:300]}"})
            live.clear()
            ct = ContinuousPhonemeTTS(tts, slots=a.batch_size, capacity=a.kv_capacity, graphs=a.graphs == "on",
                              precision=a.precision)


def flush_done(r, emit, sr):  # pragma: no cover - model
    """The rest of a finished row's audio."""
    import numpy as np
    pcm = np.concatenate(r["acc"])
    r["acc"] = []
    emit({"ev": "audio", "ss": r["m"]["ss"], "sid": r["m"]["sid"], "sr": sr,
          "pcm16": base64.b64encode((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()).decode()})


if __name__ == "__main__":
    main()


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker.
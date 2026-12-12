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
  a count that would read ACQUIRED, RETAINED or PARTIAL with a twin gate failed reads
  TWIN_DAMAGED (the count verdict is kept beside it as "count_verdict"); twin counts missing = INCONCLUSIVE.
  Every joint entry also carries "twin": OK / DAMAGED / NOT_MEASURED, printed beside the verdict, so that an arm
  that is ABSENT, NOT_ACQUIRED, FORGOTTEN or PRESENT_WITHOUT_ITS_ROWS with a damaged twin shows it under its own name.
  The control arm (absent_arm) must pass the coverage gate too, or the evaluator is UNSUPPORTED. The gates must be
  able to refuse: coverage_min > 0, twin_preserved_min > 0, twin_false_alarm_max < 1.
A plan without the three gates is refused. The verdicts of cycle NC1 were computed before the gates existed: they
are reproduced only with legacy_count_only=True (command line: --legacy-count-only), and the output then says
"scope": "COUNT ONLY" under its own schema (upb-cycle-verdicts/2-legacy-count-only) — it must not be used for a new
readout, and it refuses a plan that has gates.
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
        if legacy_count_only and len(missing) != len(GATES):       # ANY gate present, also a plan that has only some of them
            raise ValueError("count-only mode is for the historical plan WITHOUT gates: a plan that has any is judged with all of them")
        if not missing:                                 # a gate that cannot refuse anything is not a gate
            _num(cap, "coverage_min", lo=0, hi=1, strict_lo=True)
            _num(cap, "twin_preserved_min", lo=0, hi=1, strict_lo=True)
            if not _num(cap, "twin_false_alarm_max", lo=0, hi=1) < 1:
                raise ValueError("plan threshold twin_false_alarm_max must be below 1")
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
    above("twin_decoded_twin", "twin_read", "twin tokens decoded as the twin are read twin tokens")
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
    if all(g in cap for g in GATES):                   # the control arm is a measurement too: unmeasured is not "absent"
        state, detail = twin_gates(cap, row)
        if state == "inconclusive":
            return {"status": UNSUPPORTED, "absent_arm": cap["absent_arm"], "absent_level": v, "gates": detail,
                    "reason": f"the arm that never trained the capability was not measured enough ({detail['reason']})"}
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
    out = {"schema": "upb-cycle-verdicts/2-legacy-count-only" if legacy_count_only else "upb-cycle-verdicts/2", "evaluators": {}, "arms": {},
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
                    entry["twin"] = {"ok": "OK", "damaged": "DAMAGED", "inconclusive": "NOT_MEASURED"}[state]
                    if state == "inconclusive":
                        entry["count_verdict"], entry["verdict"] = entry["verdict"], INCONCLUSIVE
                    elif state == "damaged" and entry["verdict"] in ("ACQUIRED", "RETAINED", "PARTIAL"):
                        entry["count_verdict"], entry["verdict"] = entry["verdict"], TWIN_DAMAGED
                    # ABSENT / NOT_ACQUIRED / FORGOTTEN / PRESENT_WITHOUT_ITS_ROWS keep their name (a leak must stay a
                    # leak, an absence an absence): the twin's state is in "twin" and is printed beside every verdict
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
        print(f"{arm:10} " + "   ".join(f"{k}: {v['verdict']} ({v['value']})" + (f" twin {v['twin']}" if "twin" in v else "") for k, v in res.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

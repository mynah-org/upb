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

Tables are the JSON files written by experiments/r9/next/joint_table.py (systems -> contrast -> counts).
Plan (JSON):
  {"capabilities": {
     "A": {"table": "zx", "contrast": "zˤ|z", "kind": "joint", "acquired_min": 100, "spread": 18,
           "absent_arm": "B", "parent": "parent"},
     "B": {"table": "hx", "contrast": "ħ|h|ħ", "kind": "margin", "acquired_min": 0.60, "absent_max": 0.40,
           "control_arm": "A"}},
   "arms": {"A": {"has": ["A"]}, "B": {"has": ["B"]}, "AB": {"has": ["A", "B"], "retains": "A"}, ...}}
usage: verdicts.py PLAN.json OUT.json NAME=TABLE.json [NAME=TABLE.json ...]"""
import json
import math
import sys

COUNT_KEYS = ("target_read", "target_scored", "marked", "decoded_identity", "marked_and_identity", "twin_read", "twin_scored", "twin_marked", "twin_decoded_twin")

UNSUPPORTED, INCONCLUSIVE = "UNSUPPORTED", "INCONCLUSIVE"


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
    if cap.get("kind") not in ("joint", "margin"):
        raise ValueError(f"unknown capability kind {cap.get('kind')!r} (joint, margin)")
    if cap["kind"] == "joint" and not (cap.get("spread", -1) >= 0 and cap.get("acquired_min", 0) > 0):
        raise ValueError("a joint capability needs spread >= 0 and acquired_min > 0")
    if cap["kind"] == "margin" and not cap.get("absent_max", 1) < cap.get("acquired_min", 0):
        raise ValueError("a margin capability needs absent_max < acquired_min")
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


def judge(plan: dict, tables: dict) -> dict:
    out = {"schema": "upb-cycle-verdicts/1", "evaluators": {}, "arms": {}}
    for name, cap in plan["capabilities"].items():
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
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    plan = json.load(open(argv[0], encoding="utf-8"))
    tables = {x.split("=", 1)[0]: json.load(open(x.split("=", 1)[1], encoding="utf-8")) for x in argv[2:]}
    out = judge(plan, tables)
    json.dump(out, open(argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, ev in out["evaluators"].items():
        print(f"evaluator of {name}: {ev['status']}" + (f" — {ev['reason']}" if ev.get("reason") else ""))
    for arm, res in out["arms"].items():
        print(f"{arm:10} " + "   ".join(f"{k}: {v['verdict']} ({v['value']})" for k, v in res.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""Are the entries of a queue specification final? Reads the output of experiments/r9/qstat.py on standard input
("STATUS ID DETAIL ..." per line) and a specification (experiments/nc1/entries.py format).

usage: qstat.py QUEUE | queue_final.py SPEC.json [--print-not-passed]
       queue_final.py SPEC.json --expected          (no input: the generations the specification makes, "ARM PANEL" per line)
exit 0  every entry of the specification is in the listing with a final status
     1  at least one is not final yet (PENDING, RUNNING, ..., or BLOCKED on a dependency that may still pass)
     2  the listing is empty, the specification has no entry, or an entry of the specification is not in the
        listing (the listing cannot be trusted, or the chain was never queued): a caller that waits must NOT read
        this as "finished"
A BLOCKED entry is final only when one of its dependencies is final and did not pass: the worker turns a
dependency block back into PENDING when the dependency passes, so "blocked" alone is not an end.
With --print-not-passed the final entries whose status is not PASS are printed (one id and status per line)."""
import json
import sys

FINAL = {"PASS", "FAIL", "FAILED", "INCONCLUSIVE", "SKIPPED", "COMPLETE_HISTORY"}
GEN_STEPS = {"gen": 2, "read": 2, "gen-lang": 2, "preserve": None}       # index of the panel name in args; preserve -> "pv"


def state(spec: dict, listing: str):
    """-> (code, statuses {id: status or None})."""
    seen = {}
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            seen[parts[1]] = parts[0]
    pre = f"SA-{spec['tag']}-"
    deps = {pre + e["id"]: [d if d.startswith("SA-") else pre + d for d in e.get("depends", [])] for e in spec["entries"]}
    st = {i: seen.get(i) for i in deps}
    if not seen or not deps or any(v is None for v in st.values()):
        return 2, st

    def is_final(i, depth=0):
        v = seen.get(i)
        if v in FINAL:
            return True
        if v == "BLOCKED" and depth < 50:          # final only if a dependency ended without passing (it can never be released)
            return any(seen.get(d) != "PASS" and is_final(d, depth + 1) for d in deps.get(i, []))
        return False
    return (0 if all(is_final(i) for i in deps) else 1), st


def expected(spec: dict) -> list:
    """[(arm, panel)] of the generations a specification makes (panel "pv" for the parent-language step)."""
    out = []
    for e in spec["entries"]:
        if e.get("step") in GEN_STEPS:
            k = GEN_STEPS[e["step"]]
            out.append((str(e["args"][0]), "pv" if k is None else str(e["args"][k])))
    return out


def main(argv):
    show, exp = "--print-not-passed" in argv, "--expected" in argv
    argv = [a for a in argv if a not in ("--print-not-passed", "--expected")]
    if len(argv) != 1:
        print(__doc__, file=sys.stderr); return 2
    spec = json.load(open(argv[0], encoding="utf-8"))
    if exp:
        for arm, pn in expected(spec):
            print(arm, pn)
        return 0
    code, st = state(spec, sys.stdin.read())
    if show:
        for i, v in st.items():
            if v != "PASS":
                print(i, v)
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

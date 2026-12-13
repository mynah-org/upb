#!/usr/bin/env python3
"""Are the entries of a queue specification final? Reads the output of experiments/r9/qstat.py on standard input
("STATUS ID ..." per line) and a specification (experiments/nc1/entries.py format).

usage: qstat.py QUEUE | queue_final.py SPEC.json [--print-not-passed]
exit 0  every entry of the specification is in the listing with a final status
     1  at least one is not final yet (PENDING, RUNNING, ...)
     2  the listing is empty or an entry of the specification is not in it (the listing cannot be trusted, or the
        chain was never queued): a caller that waits must NOT read this as "finished"
With --print-not-passed the final entries whose status is not PASS are printed (one id and status per line)."""
import json
import sys

FINAL = {"PASS", "FAIL", "FAILED", "INCONCLUSIVE", "SKIPPED", "BLOCKED"}


def state(spec: dict, listing: str):
    """-> (code, statuses {id: status or None})."""
    seen = {}
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            seen[parts[1]] = parts[0]
    ids = [f"SA-{spec['tag']}-{e['id']}" for e in spec["entries"]]
    st = {i: seen.get(i) for i in ids}
    if not seen or any(v is None for v in st.values()):
        return 2, st
    return (0 if all(v in FINAL for v in st.values()) else 1), st


def main(argv):
    show = "--print-not-passed" in argv
    argv = [a for a in argv if a != "--print-not-passed"]
    if len(argv) != 1:
        print(__doc__, file=sys.stderr); return 2
    code, st = state(json.load(open(argv[0], encoding="utf-8")), sys.stdin.read())
    if show:
        for i, v in st.items():
            if v != "PASS":
                print(i, v)
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

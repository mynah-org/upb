#!/usr/bin/env python3
"""What a queue worker of the given source WOULD do with a queue, without touching it (read-only on the queue file):
the entries the dependency reconciliation would block or re-open, and then every entry that would become admissible
and START, in order, assuming each started entry ends in a status its dependents do not accept (worst case for
further blocks) or accept (worst case for further starts).

Written after the deployment of safeguards v2 on worker 1 (2026-12-10): the first dry run listed the reconciliation
only, and a historical entry that ACCEPTS blocked dependencies became admissible once they were blocked, and ran
(a two-second CPU script that refused to overwrite its output). A dry run must list starts, not only status changes.

usage: qdryrun.py WORKER_SOURCE.py QUEUE.json [QUEUE.json ...]   exit 0; prints one JSON object per queue"""
import copy
import importlib.util
import json
import sys


def simulate(qw, queue):
    queue = copy.deepcopy(queue)
    blocked, reopened, would_start = [], [], []
    for outcome in ("FAILED", "PASS"):                      # two worst cases for what a started entry ends with
        q = copy.deepcopy(queue)
        starts = []
        for _ in range(len(q) + 1):
            b, u = qw.apply_reconciliation(q)
            if outcome == "FAILED":
                blocked += [e["id"] for e in b if e["id"] not in blocked]
                reopened += [e["id"] for e in u if e["id"] not in reopened]
            entry, hard = qw.admission(q)
            for e, _reason in hard:
                e["status"] = "BLOCKED"
            if entry is None:
                if not hard:
                    break
                continue
            starts.append(entry["id"])
            entry["status"] = outcome
            if outcome == "FAILED":
                entry["taxonomy"] = "TECHNICAL_FAILURE"
        would_start += [i for i in starts if i not in would_start]
    return {"would_block": blocked, "would_reopen": reopened, "would_start": would_start}


def main(argv):
    spec = importlib.util.spec_from_file_location("queue_worker_under_test", argv[0])
    qw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qw)
    for path in argv[1:]:
        queue = qw.entries_of(json.load(open(path)))
        res = simulate(qw, queue)
        res.update({"queue": path, "running_now": [e["id"] for e in queue if e.get("status") == "RUNNING"],
                    "pending_now": sum(e.get("status") == "PENDING" for e in queue)})
        print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""What a queue worker of the given source WOULD do with a queue, without touching it (read-only on the queue file).

1. `may_start`: every entry that could start under SOME combination of outcomes of the entries before it (an
   over-approximation computed to a fixed point, not a sample of worlds): a waiting entry may end in any outcome
   the worker can give it if it may start, stays as it is if it is HELD, and may be BLOCKED if a dependency may end
   in a status it does not accept. `requires` items are followed with the worker's own rule on every artifact state
   the simulated producer may end with (READY only with an `expect` spec, else UNVERIFIED; INCOMPLETE / NONE for the
   failures); a requirement pinned to a run id or result digest of a producer that has not run can only be satisfied
   by the recorded run. An entry absent from `may_start` cannot be launched by this worker source on this queue
   without a human or a gate changing the queue; HELD entries are listed apart (`held`) with what releasing each one
   could start (`may_start_if_released`).
2. `worlds`: the concrete sequence of starts, blocks and re-opens when EVERY started entry ends the same way, for
   each outcome the worker can produce (PASS, FAIL, INCONCLUSIVE, FAILED technical, BLOCKED by its preflight).
3. `would_block` / `would_reopen` / `would_start`: union over the worlds (the fields of the first version).

Written after the deployment of safeguards v2 on worker 1 (2026-12-10: a historical entry that ACCEPTS blocked
dependencies became admissible once they were blocked, and ran). Version 2 after the operations review (LO-05:
only two outcomes were simulated; LO-06: requires transitions were not).

usage: qdryrun.py WORKER_SOURCE.py QUEUE.json [QUEUE.json ...]   exit 0; prints one JSON object per queue"""
import copy
import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path

OUTCOMES = {  # outcome -> fields the worker writes
    "PASS": {"status": "PASS", "taxonomy": "PASS"},
    "FAIL": {"status": "FAIL", "taxonomy": "FAIL"},
    "INCONCLUSIVE": {"status": "INCONCLUSIVE", "taxonomy": "INCONCLUSIVE"},
    "FAILED": {"status": "FAILED", "taxonomy": "TECHNICAL_FAILURE", "raw_status": "NO_RESULT"},
    "BLOCKED": {"status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "PREFLIGHT_FAILED", "artifact_state": "NONE"},
}


def artifact_states(entry, outcome):
    if outcome == "PASS":
        return {"READY"} if entry.get("expect") else {"UNVERIFIED"}
    if outcome == "BLOCKED":
        return {"NONE"}
    return {"UNVERIFIED", "INCOMPLETE"} if entry.get("expect") else {"UNVERIFIED"}


def world(qw, queue, outcome):
    q = copy.deepcopy(queue)
    starts, blocked, reopened = [], [], []
    for _ in range(2 * len(q) + 2):
        if hasattr(qw, "quarantine_malformed"):
            qw.quarantine_malformed(q)
        b, u = qw.apply_reconciliation(q)
        blocked += [e["id"] for e in b if e["id"] not in blocked]
        reopened += [e["id"] for e in u if e["id"] not in reopened]
        entry, hard = qw.admission(q)
        for e, _reason in hard:
            e["status"] = "BLOCKED"
            blocked += [e["id"]] if e["id"] not in blocked else []
        if entry is None:
            if not hard:
                break
            continue
        starts.append(entry["id"])
        entry.update(OUTCOMES[outcome])
        entry["run_id"] = f"SIMULATED-{entry['id']}"
        entry["artifact_state"] = sorted(artifact_states(entry, outcome))[0]
    return {"starts": starts, "blocks": blocked, "reopens": reopened}


def may_start(qw, queue, released=()):
    """Fixed point: ids that may start, and for every id the set of statuses it may end in."""
    waiting = set(qw.WAITING)
    queue = copy.deepcopy(queue)
    if hasattr(qw, "quarantine_malformed"):
        qw.quarantine_malformed(queue)                          # as the worker does first: a later duplicate never shadows the entry that runs
    bad = {id(x) for _, x, _ in qw.malformed_entries(queue)} if hasattr(qw, "malformed_entries") else set()
    entries = [e for e in queue if isinstance(e, dict) and isinstance(e.get("id"), str) and isinstance(e.get("status"), str) and id(e) not in bad]
    by_id = {e["id"]: e for e in entries}
    status = {i: ("PENDING" if i in released and e["status"] == "HELD" else e["status"]) for i, e in by_id.items()}
    ends = {i: ({s} if s not in ("PENDING", "RUNNING") else set()) for i, s in status.items()}       # HELD stays HELD
    states = {i: ({e.get("artifact_state") or "UNKNOWN"} if status[i] not in waiting else set()) for i, e in by_id.items()}
    for i, s in status.items():
        if s == "RUNNING":
            ends[i] |= set(OUTCOMES); states[i] |= set().union(*(artifact_states(by_id[i], o) for o in OUTCOMES))
    can = set()

    def req_ok(r):
        r = {"id": r} if isinstance(r, str) else r
        if r.get("queue"):
            return True                                         # another queue: not simulated here, assumed satisfiable
        p = r.get("id")
        if p not in by_id:
            return False
        if r.get("run_id") or r.get("result_sha256"):           # only the recorded run can match a pin
            e = by_id[p]
            if status[p] == "RUNNING":                          # the run in progress keeps its id; its result digest is not known yet: it may match
                return not r.get("run_id") or e.get("run_id") in (None, r["run_id"])
            return status[p] not in waiting and (not r.get("run_id") or e.get("run_id") == r["run_id"]) and (not r.get("result_sha256") or e.get("result_sha256") == r["result_sha256"])
        allow = r.get("artifact_state", "READY")
        allow = {allow} if isinstance(allow, str) else set(allow)
        return bool(states[p] & allow & {"READY"})              # a non-READY state is accepted only with a run-id pin

    for _ in range(2 * len(by_id) + 2):
        changed = False
        for i, e in by_id.items():
            if status[i] != "PENDING" and not (status[i] == "BLOCKED" and e.get("blocked_origin") == "dependency"):
                continue
            deps = e.get("depends", [])
            allow = set(e.get("allow_dependency_status", qw.DEFAULT_ALLOW))
            final = lambda d: ends[d] - waiting                 # noqa: E731
            # the worker's hard admission blocks: a dependency or a required producer that does not exist, a requirement
            # that can never be met. The entry may then end BLOCKED, and whatever accepts BLOCKED behind it may start.
            reqs = [({"id": r} if isinstance(r, str) else r) for r in e.get("requires", [])]
            hard = any(d not in by_id for d in deps) or any(not r.get("queue") and r.get("id") not in by_id for r in reqs) or (
                all(d in by_id and final(d) & allow for d in deps) and any(not req_ok(r) for r in reqs))
            if hard and "BLOCKED" not in ends[i]:
                ends[i].add("BLOCKED"); changed = True
            if all(d in by_id for d in deps) and all(final(d) & allow for d in deps) and all(req_ok(r) for r in e.get("requires", [])):
                if i not in can:
                    can.add(i); changed = True
                    ends[i] |= set(OUTCOMES); states[i] |= set().union(*(artifact_states(e, o) for o in OUTCOMES))
            if any(d in by_id and (final(d) - allow) for d in deps) and "BLOCKED" not in ends[i]:
                ends[i].add("BLOCKED"); changed = True
        if not changed:
            break
    return [e["id"] for e in entries if e["id"] in can]


def simulate(qw, queue):
    worlds = {o: world(qw, queue, o) for o in OUTCOMES}
    union = lambda k: [i for o in OUTCOMES for i in worlds[o][k]]   # noqa: E731
    dedup = lambda xs: list(dict.fromkeys(xs))                      # noqa: E731
    base = may_start(qw, queue)
    held = [e["id"] for e in queue if isinstance(e, dict) and e.get("status") == "HELD"]
    return {"may_start": base, "held": held, "declared_cpu_only": [e["id"] for e in queue if isinstance(e, dict) and e.get("gpu") is False and e.get("status") in ("PENDING", "HELD")], "may_start_if_released": {h: [i for i in may_start(qw, queue, released=(h,)) if i not in base] for h in held},
            "malformed": [[pos, reason] for pos, _x, reason in qw.malformed_entries(queue)] if hasattr(qw, "malformed_entries") else None,
            "worlds": worlds, "would_block": dedup(union("blocks")), "would_reopen": dedup(union("reopens")), "would_start": dedup(union("starts"))}


def main(argv):
    if len(argv) < 2:
        print("usage: qdryrun.py WORKER_SOURCE.py QUEUE.json [QUEUE.json ...]", file=sys.stderr)
        return 2
    if not Path(argv[0]).is_file():
        print(f"qdryrun: worker source not found: {argv[0]!r}", file=sys.stderr)
        return 2
    # spec_from_file_location infers the loader from the suffix: an extensionless
    # worker copy yields spec=None, and module_from_spec(None) dies with
    # AttributeError ('NoneType' object has no attribute 'loader'). Fall back
    # to an explicit SourceFileLoader so any readable source file loads.
    spec = importlib.util.spec_from_file_location("queue_worker_under_test", argv[0])
    if spec is None or spec.loader is None:
        loader = importlib.machinery.SourceFileLoader("queue_worker_under_test", argv[0])
        spec = importlib.util.spec_from_file_location("queue_worker_under_test", argv[0], loader=loader)
    if spec is None or spec.loader is None:
        print(f"qdryrun: cannot load worker source {argv[0]!r}", file=sys.stderr)
        return 2
    qw = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = qw
    spec.loader.exec_module(qw)
    for path in argv[1:]:
        queue = qw.entries_of(json.load(open(path)))
        res = simulate(qw, queue)
        res.update({"queue": path, "worker_safeguards": getattr(qw, "SAFEGUARDS", None),
                    "running_now": [e["id"] for e in queue if isinstance(e, dict) and e.get("status") == "RUNNING"],
                    "pending_now": sum(isinstance(e, dict) and e.get("status") == "PENDING" for e in queue)})
        print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

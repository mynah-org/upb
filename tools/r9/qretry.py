#!/usr/bin/env python3
"""Bounded retry of a queue entry that died of an infrastructure cause (worker lock convention). The previous
outcome is kept in the entry's `history`; at most 2 retries per entry. usage: qretry.py QUEUE.json REASON ID [ID...]"""
import fcntl
import json
import os
import sys

rest, override = sys.argv[3:], None
if rest[:1] == ["--override-verdict"]:
    if len(rest) < 3:                                           # the reason AND at least one id: an id is never read as the reason
        sys.exit("usage: --override-verdict REASON ID [ID ...]")
    override, rest = rest[1], rest[2:]
    if not override.strip():
        sys.exit("--override-verdict needs a reason")
path, reason, ids = sys.argv[1], sys.argv[2], set(rest)
path = os.path.realpath(path)          # one lock file per queue, whatever spelling of the path is given (the worker resolves it too)
with open(path + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(path))
    done = []
    for e in q:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str):
            continue                                # a malformed item is the worker's to quarantine; it is never edited here
        if e["id"] not in ids:
            continue
        if e["status"] in ("PENDING", "RUNNING", "PASS", "HELD"):
            # HELD is a decision (audit hold, serial order), not an outcome: a retry must never release it
            sys.exit(f"{e['id']} is {e['status']}: not retried")
        # a crash (FAILED) whose taxonomy, when recorded, is technical; or a non-verdict status recorded as a technical failure
        technical = (e["status"] == "FAILED" and e.get("taxonomy") in (None, "TECHNICAL_FAILURE")) or (e["status"] in ("INCONCLUSIVE", "FAILED") and e.get("taxonomy") == "TECHNICAL_FAILURE")
        if not technical and override is None:
            # a verdict (FAIL, INCONCLUSIVE with its own taxonomy), a failed preflight or gate, a missing requirement, or an
            # entry blocked behind a dependency (retry the dependency: the worker re-opens this one) is not an accident
            sys.exit(f"{e['id']} is {e['status']} / {e.get('taxonomy')} / {e.get('raw_status')}: a verdict or a block, not a technical failure; "
                     "not retried (state --override-verdict REASON before the ids to record a decision)")
        hist = e.setdefault("history", [])
        if len(hist) >= 2:
            sys.exit(f"{e['id']} already retried twice")
        keep = ("status", "run_id", "returncode", "raw_status", "started_at", "finished_at", "taxonomy")
        more = ("result_sha256", "artifact_state", "killed", "verified", "verify_report", "preflight_rc", "source_identity_rc", "error", "note",
                "blocked_reason", "blocked_origin", "blocked_kind", "blocked_by", "blocked_at")
        hist.append({**{k: e.get(k) for k in keep}, **{k: e[k] for k in more if k in e}, "retry_reason": reason, **({"override_verdict": override} if override else {})})   # the whole previous outcome
        for k in keep[1:] + more:
            e.pop(k, None)
        gate = e.pop("gate", None)
        if gate and gate.startswith("released_by_gate:"):
            # an entry of a serial lane goes back behind its gate, which releases it when the machine is free;
            # PENDING here could start it next to a job of another lane
            e["status"], e["held_reason"] = "HELD", gate.split(":", 1)[1]
        else:
            e["status"] = "PENDING"
        done.append(e["id"])
    if set(done) != ids:
        sys.exit(f"unknown ids {sorted(ids - set(done))}")
    tmp = path + ".qretry.tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)
    print("retry", done)

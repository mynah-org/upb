#!/usr/bin/env python3
"""GPU-hour guard of the corrected campaign (ceiling authorised by the owner). Before a stage is released on this
worker: wall time already spent by campaign entries on THIS queue (finished ones in full, a running one so far)
+ the same for the peer worker's queue files as last synchronised + the estimate of the stage about to start must
not exceed the ceiling. Wall time of a queue entry is used as GPU time (one job per machine): an upper bound.

usage: budget_guard.py OUT.json CEILING_H STAGE_ESTIMATE_H ID_PREFIXES(comma) QUEUE.json [PEER_QUEUE.json ...]   exit 0 / 4"""
import datetime as dt
import json
import os
import sys


def hours(queue_path, prefixes, now):
    total, rows = 0.0, {}
    try:
        q = json.load(open(queue_path))
    except Exception:
        return None, {}
    for e in q:
        if not e["id"].startswith(prefixes) or not e.get("started_at"):
            continue
        t0 = dt.datetime.fromisoformat(e["started_at"])
        t1 = dt.datetime.fromisoformat(e["finished_at"]) if e.get("finished_at") else now
        h = max((t1 - t0).total_seconds(), 0.0) / 3600
        rows[e["id"]] = round(h, 3)
        total += h
        for old in e.get("history", []):                    # earlier attempts of a retried entry count too
            if old.get("started_at") and old.get("finished_at"):
                total += max((dt.datetime.fromisoformat(old["finished_at"]) - dt.datetime.fromisoformat(old["started_at"])).total_seconds(), 0.0) / 3600
    return total, rows


def main(argv):
    out, ceiling, estimate, prefixes, queues = argv[0], float(argv[1]), float(argv[2]), tuple(argv[3].split(",")), argv[4:]
    now = dt.datetime.now(dt.timezone.utc)
    used, per, unreadable = 0.0, {}, []
    for qp in queues:
        h, rows = hours(qp, prefixes, now)
        if h is None:
            unreadable.append(qp); continue
        per[qp] = {"hours": round(h, 3), "entries": len(rows)}
        used += h
    ok = not unreadable[:1] or len(unreadable) < len(queues)   # the local queue (first) must be readable
    ok = ok and queues and queues[0] not in unreadable and used + estimate <= ceiling
    res = {"schema": "upb-budget-guard/1", "status": "COMPLETE" if ok else "FAILED", "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "ceiling_h": ceiling, "used_h": round(used, 3), "stage_estimate_h": estimate, "remaining_after_stage_h": round(ceiling - used - estimate, 3),
           "queues": per, "unreadable": unreadable, "prefixes": list(prefixes)}
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    print(json.dumps(res, indent=1))
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

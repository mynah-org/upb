#!/usr/bin/env python3
"""GPU-hour guard of the corrected campaign (ceiling authorised by the owner). Before a stage is released on this
worker: wall time already spent by campaign entries on THIS queue (finished ones in full, a running one so far)
+ the same for the peer worker's queue files as last synchronised + the estimate of the stage about to start must
not exceed the ceiling. Wall time of a queue entry is used as GPU time (one job per machine): an upper bound.

The ceiling on the command line is the one authorised when the entry was queued. A later owner authorisation is a
file next to the ledger, `audit/budget_ceiling.json` ({"ceiling_h": H, "authorised": "who, when"}), read by every
guard on that worker: queued gate jobs are not edited. With that file a margin (`peer_margin_h`, default 0.5) is
added to the hours used, for the part of the peer's running job that its last synchronised queue file cannot show.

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
        if not isinstance(e, dict) or not str(e.get("id", "")).startswith(prefixes):
            continue
        if not e.get("started_at"):
            e = {**e, "started_at": now.isoformat(), "finished_at": now.isoformat()}     # not running now: only its earlier attempts count
        t0 = dt.datetime.fromisoformat(e["started_at"])
        t1 = dt.datetime.fromisoformat(e["finished_at"]) if e.get("finished_at") else now
        h = max((t1 - t0).total_seconds(), 0.0) / 3600
        rows[e["id"]] = round(h, 3)
        total += h
        for cut in e.get("interruptions", []):              # attempts cut by a power loss / dead worker (qrecover.py): started_at .. at
            try:
                t1 = dt.datetime.strptime(cut["at"], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
                total += max((t1 - dt.datetime.fromisoformat(cut["started_at"])).total_seconds(), 0.0) / 3600
            except Exception:
                pass
        for old in e.get("history", []):                    # earlier attempts of a retried entry count too
            if old.get("started_at") and old.get("finished_at"):
                total += max((dt.datetime.fromisoformat(old["finished_at"]) - dt.datetime.fromisoformat(old["started_at"])).total_seconds(), 0.0) / 3600
    return total, rows


def authorised_ceiling(path, command_ceiling):
    """(ceiling, margin, record): the file's ceiling when it is a valid authorisation, else the command's."""
    try:
        a = json.load(open(path))
        ceiling, who = float(a["ceiling_h"]), str(a["authorised"])
        margin = float(a.get("peer_margin_h", 0.5))
        import math
        if not who.strip() or not math.isfinite(ceiling) or not 0 < ceiling <= 500 or not math.isfinite(margin) or margin < 0:
            raise ValueError("empty authorisation, or a ceiling / margin that is not a finite sensible number")
        return ceiling, margin, {"file": path, "ceiling_h": ceiling, "authorised": who}
    except FileNotFoundError:
        return command_ceiling, 0.0, None
    except Exception as exc:                                  # an unreadable authorisation never raises the ceiling
        return command_ceiling, 0.0, {"file": path, "ignored": f"{type(exc).__name__}: {exc}"}


def main(argv, ceiling_file=None):
    out, ceiling, estimate, prefixes, queues = argv[0], float(argv[1]), float(argv[2]), tuple(argv[3].split(",")), argv[4:]
    now = dt.datetime.now(dt.timezone.utc)
    command_ceiling = ceiling
    ceiling_file = ceiling_file or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audit", "budget_ceiling.json")
    ceiling, margin, authorisation = authorised_ceiling(ceiling_file, ceiling)
    used, per, unreadable = margin, {}, []
    stale = {}
    for n, qp in enumerate(queues):
        # a peer snapshot carries the time it was taken (night_keeper.sh writes snapshot_at.txt beside it): while it is
        # older than 20 minutes the peer may have been running all that time unseen, and that time is charged
        stamp = os.path.join(os.path.dirname(qp), "snapshot_at.txt")
        if n > 0 and os.path.exists(stamp):
            try:
                age = (now.timestamp() - float(open(stamp).read().split()[0])) / 3600
                if age > 20 / 60:
                    stale[qp] = round(age, 3); used += age
            except Exception:
                stale[qp] = "unreadable stamp"
        h, rows = hours(qp, prefixes, now)
        if h is None:
            unreadable.append(qp); continue
        per[qp] = {"hours": round(h, 3), "entries": len(rows)}
        used += h
    ok = not unreadable[:1] or len(unreadable) < len(queues)   # the local queue (first) must be readable
    ok = ok and queues and queues[0] not in unreadable and used + estimate <= ceiling
    if authorisation and "ceiling_h" in authorisation and unreadable:
        ok = False                                            # the extended budget is shared: every queue must be readable
    res = {"schema": "upb-budget-guard/1", "status": "COMPLETE" if ok else "FAILED", "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "ceiling_h": ceiling, "ceiling_h_on_command": command_ceiling, "authorisation": authorisation, "peer_margin_h": margin, "used_h": round(used, 3), "stage_estimate_h": estimate, "remaining_after_stage_h": round(ceiling - used - estimate, 3),
           "queues": per, "unreadable": unreadable, "stale_peer_snapshots_charged_h": stale, "prefixes": list(prefixes)}
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    print(json.dumps(res, indent=1))
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

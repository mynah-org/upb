#!/usr/bin/env python3
"""GPU-hour guard of the corrected campaign (ceiling authorised by the owner). Before a stage is released on this
worker: wall time already spent by campaign entries on THIS queue (finished ones in full, a running one so far)
+ the same for the peer worker's queue files as last synchronised + the estimate of the stage about to start must
not exceed the ceiling. Wall time of a queue entry is used as GPU time (one job per machine): an upper bound.

The ceiling on the command line is the one authorised when the entry was queued. A later owner authorisation is a
file next to the ledger, `audit/budget_ceiling.json` ({"ceiling_h": H, "authorised": "who, when"}), read by every
guard on that worker: queued gate jobs are not edited. With that file a margin (`peer_margin_h`, default 0.5) is
added to the hours used, for the part of the peer's running job that its last synchronised queue file cannot show.

Fail closed (review of 2026-12-10, findings 4 and 8): every queue named must be readable, with readable timestamps;
a peer queue must carry its snapshot time (`snapshot_at.txt` beside it); an authorisation file that exists must be
valid. A peer's RUNNING entry is counted up to the snapshot time, and the time since a snapshot older than 20
minutes is charged once on top (before, a stale snapshot with a running entry was charged twice). Only a RUNNING
entry is counted "so far": any other entry with a start and no end is reported (`started_without_finish`), its open
attempt is not guessed. Not solved here, stated: two machines that pass their gates inside one synchronisation
interval do not see each other's new stage (the margin covers a running job, not a newly released stage).

usage: budget_guard.py OUT.json CEILING_H STAGE_ESTIMATE_H ID_PREFIXES(comma) QUEUE.json [PEER_QUEUE.json ...]   exit 0 / 4"""
import datetime as dt
import json
import math
import os
import sys


def stamp(text):
    """A queue timestamp as an aware UTC time (a naive one is UTC, as the workers write; `Z` is accepted)."""
    t = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def hours(queue_path, prefixes, now, open_end=None):
    """(attempts, odd) where attempts maps (id, started_at_iso) -> hours for
    dedup across queue files (proposal change): the same attempt appearing
    in a merged local ledger and a peer snapshot must be charged once.
    History attempts are keyed (id + "/history/<idx>", started_at).
    Interruptions are keyed (id + "/cut/<started_at>")."""
    attempts, odd = {}, []
    open_end = open_end or now
    try:
        q = json.load(open(queue_path))
        if not isinstance(q, list):
            return None, []                              # an object or a string is not a queue, and NOT zero hours
        for e in q:
            if not isinstance(e, dict):
                return None, []                           # corrupt queue elements must never become zero hours
            if not str(e.get("id", "")).startswith(prefixes):
                continue
            if e.get("started_at"):
                t0 = stamp(e["started_at"])
                key = (e["id"], t0.isoformat())
                if e.get("finished_at"):
                    h = max((stamp(e["finished_at"]) - t0).total_seconds(), 0.0) / 3600
                elif e.get("status") == "RUNNING":
                    h = max((open_end - t0).total_seconds(), 0.0) / 3600
                else:
                    odd.append(e["id"]); h = 0.0
                attempts[key] = max(attempts.get(key, 0.0), h)
            for cut in e.get("interruptions", []):
                t1 = dt.datetime.strptime(cut["at"], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
                k2 = (e["id"] + "/cut", stamp(cut["started_at"]).isoformat())
                attempts[k2] = max(attempts.get(k2, 0.0),
                                   max((t1 - stamp(cut["started_at"])).total_seconds(), 0.0) / 3600)
            for idx, old in enumerate(e.get("history", [])):
                if old.get("started_at") and old.get("finished_at"):
                    k3 = (f"{e['id']}/history/{idx}", stamp(old["started_at"]).isoformat())
                    attempts[k3] = max(attempts.get(k3, 0.0), max(
                        (stamp(old["finished_at"]) - stamp(old["started_at"])).total_seconds(), 0.0) / 3600)
                elif old.get("started_at") or old.get("finished_at"):
                    odd.append(f"{e['id']}/history/{idx}")
            if e.get("finished_at") and not e.get("started_at"):
                odd.append(e["id"])
            if e.get("status") == "RUNNING" and not e.get("started_at"):
                odd.append(e["id"])
    except Exception:
        return None, []
    return attempts, odd


def authorised_ceiling(path, command_ceiling):
    """(ceiling, margin, record): the file's ceiling when it is a valid authorisation, else the command's."""
    try:
        a = json.load(open(path))
        if not isinstance(a.get("authorised"), str):
            raise ValueError("authorised must be a non-empty string")
        if isinstance(a.get("ceiling_h"), bool) or isinstance(a.get("peer_margin_h", 0.5), bool):
            raise ValueError("ceiling and margin must not be booleans")
        ceiling, who = float(a["ceiling_h"]), a["authorised"]
        margin = float(a.get("peer_margin_h", 0.5))
        import math
        if not who.strip() or not math.isfinite(ceiling) or not 0 < ceiling <= 500 or not math.isfinite(margin) or margin < 0:
            raise ValueError("empty authorisation, or a ceiling / margin that is not a finite sensible number")
        return ceiling, margin, {"file": path, "ceiling_h": ceiling, "authorised": who}
    except FileNotFoundError:
        return command_ceiling, 0.0, None
    except Exception as exc:                                  # an unreadable authorisation never raises the ceiling
        return command_ceiling, 0.0, {"file": path, "ignored": f"{type(exc).__name__}: {exc}"}


def write_result(out, result):
    """Write a verdict atomically, or emit it without a sidecar when stdout is requested.

    The normal launcher always supplies a real record path.  ``-`` and
    ``/dev/stdout`` are deliberately supported for read-only diagnostics: the
    old ``out + '.tmp'`` path turned ``/dev/stdout`` into the unwritable
    ``/dev/stdout.tmp`` and failed before printing a verdict.
    """
    rendered = json.dumps(result, indent=1)
    if out in ("-", "/dev/stdout"):
        print(rendered)
        return
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write(rendered)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)


def main(argv, ceiling_file=None):
    out, ceiling, estimate, prefixes, queues = argv[0], float(argv[1]), float(argv[2]), tuple(argv[3].split(",")), argv[4:]
    ceiling_file = ceiling_file or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audit", "budget_ceiling.json")
    # ``0`` is the queue launcher's explicit sentinel meaning "use the
    # checked-in owner authorisation".  It is acceptable only when that file
    # exists; without it every command ceiling must be finite and positive.
    command_is_sentinel = ceiling == 0 and os.path.isfile(ceiling_file)
    if (not command_is_sentinel and (not math.isfinite(ceiling) or not 0 < ceiling <= 500)):
        # This validation must happen before an optional authorisation file is
        # consulted; a malformed command-line ceiling must never be replaced by
        # an accidental infinite allowance.
        result = {"schema": "upb-budget-guard/1", "status": "FAILED", "reason": "invalid_command_ceiling",
                  "ceiling_h_on_command": ceiling, "stage_estimate_h": estimate}
        write_result(out, result)
        return 4
    now = dt.datetime.now(dt.timezone.utc)
    command_ceiling = ceiling
    ceiling, margin, authorisation = authorised_ceiling(ceiling_file, ceiling)
    used, per, unreadable = margin, {}, []
    seen_attempts = {}
    stale, odd_all = {}, {}
    for n, qp in enumerate(queues):
        # a peer snapshot carries the time it was taken (night_keeper.sh writes snapshot_at.txt beside it): its RUNNING
        # entry is counted up to that time; while the snapshot is older than 20 minutes the peer may have been running
        # all the time since, unseen, and that time is charged (once)
        open_end = now
        if n > 0:
            try:
                taken = dt.datetime.fromtimestamp(float(open(os.path.join(os.path.dirname(qp), "snapshot_at.txt")).read().split()[0]), dt.timezone.utc)
            except Exception as exc:
                stale[qp] = f"no readable snapshot time ({type(exc).__name__})"
                unreadable.append(qp); continue
            open_end = min(taken, now)
            age = max((now - taken).total_seconds(), 0.0) / 3600
            if age > 20 / 60:
                stale[qp] = round(age, 3); used += age
        attempts, odd = hours(qp, prefixes, now, open_end)
        if attempts is None:
            unreadable.append(qp); continue
        # dedup across queue files: identical (id, started_at) attempts counted once at max hours
        new_attempts = {k: v for k, v in attempts.items()
                        if k not in seen_attempts or v > seen_attempts[k]}
        for k, v in new_attempts.items():
            used += v - seen_attempts.get(k, 0.0)
            seen_attempts[k] = max(seen_attempts.get(k, 0.0), v)
        per[qp] = {"hours": round(sum(attempts.values()), 3),
                   "entries": len({k[0] for k in attempts}),
                   "deduped_attempts": sum(1 for k in attempts if k in seen_attempts and k not in new_attempts)}
        if odd:
            odd_all[qp] = odd
    bad_authorisation = bool(authorisation) and "ceiling_h" not in authorisation      # the file exists and is not a valid authorisation
    sane_estimate = math.isfinite(estimate) and estimate >= 0   # a negative or non-finite estimate would lower or disable the test
    # an entry that started, did not finish and is not RUNNING ran for an unknown time: refuse until a person resolves it
    ok = bool(queues) and not unreadable and not bad_authorisation and not odd_all and sane_estimate and used + estimate <= ceiling
    res = {"schema": "upb-budget-guard/1", "status": "COMPLETE" if ok else "FAILED", "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "ceiling_h": ceiling, "ceiling_h_on_command": command_ceiling, "authorisation": authorisation, "peer_margin_h": margin, "used_h": round(used, 3), "stage_estimate_h": estimate, "remaining_after_stage_h": round(ceiling - used - estimate, 3),
           "queues": per, "unreadable": unreadable, "stale_peer_snapshots_charged_h": stale, "started_without_finish": odd_all, "prefixes": list(prefixes)}
    write_result(out, res)
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

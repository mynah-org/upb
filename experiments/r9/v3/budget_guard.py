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

Cross-file dedup (independent review of 2026-12-27, C1): an attempt is identified by (entry id, started_at) in
every spelling — main record, `history` entry or interruption cut — so the same attempt replicated across queue
files (a merged local ledger overlapping a peer snapshot) is charged once, at the maximum hours recorded for it
in any file. Within one file, durations for the same key SUM: duplicate rows stay visible exactly as before this
change, and two distinct same-second attempts in one file both count. The reported total splits as
`used_h = used_confirmed_h + used_reserved_h + stale_charge_h + margin_h`: confirmed hours (finished records
only) depend solely on recorded timestamps, so they never decrease between COMPLETE snapshots with the same
queue-file set — except via a receipted correction (below). Reserved hours (the RUNNING-to-snapshot excess over
confirmed) and stale charges legitimately move between runs. `queues[].hours` stays the pre-dedup per-file
diagnostic; `deduped_h` is the amount cross-file dedup removed. A stale snapshot is charged once per distinct
`snapshot_at.txt` sidecar, however many named queue files cite it.

Corrections (C2): an append-only `budget_corrections.jsonl` beside the ceiling file (one
{"receipt": "budget-correction/1", "at", "authorised", "entry_id", "attempt_started_at", "field", "old_value",
"new_value", "reason"} object per line) is validated and echoed as `corrections{path, count, last_at, sha256}`;
a malformed line fails the gate (`bad_corrections`). The guard never applies a correction and never edits a
ledger — the receipt is the audit trail for a ledger edit made elsewhere under the queue lock. Coordinator diff
rule: a confirmed decrease is legitimate iff the corrections count grew and the new lines name the decreased
attempt; any other decrease is a reconciliation-required event. A snapshot stamped more than 300 s in the future
fails closed (it would otherwise mask staleness and a dead keeper), as does a duration negative by more than
60 s or an end stamped more than 60 s after the record's `open_end` (reported in `started_without_finish`).

usage: budget_guard.py OUT.json CEILING_H STAGE_ESTIMATE_H ID_PREFIXES(comma) QUEUE.json [PEER_QUEUE.json ...]   exit 0 / 4"""
import datetime as dt
import hashlib
import json
import math
import os
import sys

NEGATIVE_TOLERANCE_S = 60.0        # C5: negative/future durations beyond this fail closed instead of clamping to 0
FUTURE_SNAPSHOT_TOLERANCE_S = 300.0  # C3: a peer snapshot stamped further ahead than this is unreadable
STALE_AFTER_H = 20 / 60            # snapshots older than this are charged their age (once per sidecar, C4)


def stamp(text):
    """A queue timestamp as an aware UTC time (a naive one is UTC, as the workers write; `Z` is accepted)."""
    t = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return t.astimezone(dt.timezone.utc) if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _epoch(t):
    """Microsecond epoch of an aware time: the attempt-identity component (C1), spelling-proof across offsets."""
    return int(round(t.astimezone(dt.timezone.utc).timestamp() * 1_000_000))


def _finished_h(end, start, open_end, odd, label):
    """Hours of a finished record; more than 60 s negative, or ending more than 60 s after `open_end`, is
    reported in `odd` (the gate then refuses) instead of being silently clamped or counted (C5)."""
    raw = (end - start).total_seconds()
    if raw < -NEGATIVE_TOLERANCE_S or (end - open_end).total_seconds() > NEGATIVE_TOLERANCE_S:
        odd.append(label)
    return max(raw, 0.0) / 3600


def load_queue(queue_path):
    """The parsed queue list, or None when the file is unreadable, not a list, or holds a non-dict element
    (a corrupt queue must never become zero hours). Split from parsing so main() reads the queue before its
    snapshot sidecar (C6)."""
    try:
        q = json.load(open(queue_path))
    except Exception:
        return None
    if not isinstance(q, list) or any(not isinstance(e, dict) for e in q):
        return None
    return q


def attempts_of(q, prefixes, now, open_end=None):
    """({(entry_id, started_epoch_us): (gate_h, confirmed_h)}, odd, n_entries) for one parsed queue.

    Every record spelling — main, `history`, interruption cut — keys by the same (entry id, started_at) (C1),
    so retry/recovery migrations between snapshots keep their identity. Within this file, finished durations
    sum into `confirmed_h` and RUNNING-to-`open_end` durations sum into the rest of `gate_h`; dedup across
    files (max, not sum) happens in main(). Raises on unreadable timestamps; the caller marks the file
    unreadable, exactly as the pre-dedup guard did."""
    open_end = open_end or now
    attempts, odd, entry_ids = {}, [], set()

    def add(entry_id, started, fin_h=0.0, run_h=0.0):
        key = (entry_id, _epoch(started))
        fin, run = attempts.get(key, (0.0, 0.0))
        attempts[key] = (fin + fin_h, run + run_h)

    for e in q:
        if not str(e.get("id", "")).startswith(prefixes):
            continue
        entry_ids.add(e["id"])                       # a matching entry without an id is corrupt: unreadable, as before
        eid = e["id"]
        if e.get("started_at"):
            t0 = stamp(e["started_at"])
            if e.get("finished_at"):
                add(eid, t0, fin_h=_finished_h(stamp(e["finished_at"]), t0, open_end, odd, eid))
            elif e.get("status") == "RUNNING":
                raw = (open_end - t0).total_seconds()
                if raw < -NEGATIVE_TOLERANCE_S:      # started after its open end: refuse, do not clamp silently (C5)
                    odd.append(eid)
                add(eid, t0, run_h=max(raw, 0.0) / 3600)
            else:
                odd.append(eid)
        for cut in e.get("interruptions", []):       # attempts cut by a power loss / dead worker (qrecover.py): started_at .. at
            t0 = stamp(cut["started_at"])
            t1 = dt.datetime.strptime(cut["at"], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
            add(eid, t0, fin_h=_finished_h(t1, t0, open_end, odd, f"{eid}/cut"))
        for idx, old in enumerate(e.get("history", [])):  # earlier attempts of a retried entry count too; idx labels odd rows only, never keys
            if old.get("started_at") and old.get("finished_at"):
                t0 = stamp(old["started_at"])
                add(eid, t0, fin_h=_finished_h(stamp(old["finished_at"]), t0, open_end, odd, f"{eid}/history/{idx}"))
            elif old.get("started_at") or old.get("finished_at"):
                odd.append(f"{eid}/history/{idx}")
        if e.get("finished_at") and not e.get("started_at"):
            odd.append(eid)
        if e.get("status") == "RUNNING" and not e.get("started_at"):
            odd.append(eid)
    return {k: (fin + run, fin) for k, (fin, run) in attempts.items()}, odd, len(entry_ids)


def hours(queue_path, prefixes, now, open_end=None):
    """Compatibility wrapper over load_queue/attempts_of: (attempts, odd, n_entries), or (None, [], 0) when the
    file or one of its counted timestamps cannot be read."""
    q = load_queue(queue_path)
    if q is None:
        return None, [], 0
    try:
        return attempts_of(q, prefixes, now, open_end)
    except Exception:
        return None, [], 0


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
        if not who.strip() or not math.isfinite(ceiling) or not 0 < ceiling <= 500 or not math.isfinite(margin) or margin < 0:
            raise ValueError("empty authorisation, or a ceiling / margin that is not a finite sensible number")
        return ceiling, margin, {"file": path, "ceiling_h": ceiling, "authorised": who}
    except FileNotFoundError:
        return command_ceiling, 0.0, None
    except Exception as exc:                                  # an unreadable authorisation never raises the ceiling
        return command_ceiling, 0.0, {"file": path, "ignored": f"{type(exc).__name__}: {exc}"}


def _correction_value_ok(field, value):
    """One old/new value of a correction receipt: a finite non-bool number, or a non-empty string (a timestamp
    string when the corrected field is a timestamp). Anything else — NaN/inf included — is malformed."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, str) and value.strip():
        if field in ("started_at", "finished_at", "at"):
            try:
                stamp(value)
            except Exception:
                try:
                    dt.datetime.strptime(value, "%Y%m%dT%H%M%SZ")
                except Exception:
                    return False
        return True
    return False


def corrections_record(path):
    """(record_or_None, bad) for the append-only corrections receipts beside the ceiling file (C2, section 5.4
    of the 2026-12-27 review). Absent file: (None, False) — the pre-corrections world stays valid. Present
    file: every line must be a complete receipt carrying authorised + reason + at; a torn last line (a crash
    mid-append) is malformed like any other bad line and fails the gate rather than being silently dropped.
    The record echoes {path, count, last_at, sha256} so a coordinator diff can tell a legitimate confirmed
    decrease (count grew, new lines name the attempt) from lost accounting. Nothing is applied here."""
    if not os.path.exists(path):
        return None, False
    try:
        raw = open(path, "rb").read()
        lines = raw.decode("utf-8").splitlines()
        last_at = None
        for line in lines:
            if not line.strip():
                raise ValueError("blank line in corrections file")
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("correction line is not an object")
            if rec.get("receipt") != "budget-correction/1":
                raise ValueError("correction receipt tag missing or wrong")
            for f in ("at", "authorised", "reason", "entry_id", "attempt_started_at", "field", "old_value", "new_value"):
                if f not in rec:
                    raise ValueError(f"correction line misses {f}")
            for f in ("authorised", "reason", "entry_id", "field"):
                if not (isinstance(rec[f], str) and rec[f].strip()):
                    raise ValueError(f"correction {f} must be a non-empty string")
            stamp(rec["at"]); stamp(rec["attempt_started_at"])   # raises unless both parse as timestamps
            if not _correction_value_ok(rec["field"], rec["old_value"]) or not _correction_value_ok(rec["field"], rec["new_value"]):
                raise ValueError("correction old/new value is not a finite number or a valid timestamp")
            if isinstance(rec["old_value"], (int, float)) and isinstance(rec["new_value"], (int, float)) \
                    and not math.isfinite(rec["new_value"] - rec["old_value"]):
                raise ValueError("correction delta is not finite")
            last_at = rec["at"]
        return {"path": path, "count": len(lines), "last_at": last_at, "sha256": hashlib.sha256(raw).hexdigest()}, False
    except Exception as exc:
        return {"path": path, "invalid": f"{type(exc).__name__}: {exc}"}, True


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
    out = argv[0] if argv else None
    try:
        ceiling, estimate = float(argv[1]), float(argv[2])
        prefixes, queues = tuple(argv[3].split(",")), argv[4:]
    except Exception as exc:                                  # C8/F11: a bad command line still gets a FAILED verdict,
        if out is None:                                        # never a traceback over a stale PASS file
            raise
        write_result(out, {"schema": "upb-budget-guard/1", "status": "FAILED", "reason": "invalid_command_arguments",
                           "detail": f"{type(exc).__name__}: {exc}"})
        return 4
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
    corrections, bad_corrections = corrections_record(
        os.path.join(os.path.dirname(os.path.abspath(ceiling_file)), "budget_corrections.jsonl"))
    per, unreadable = {}, []
    stale, odd_all = {}, {}
    seen = {}                # attempt key -> (gate_h, confirmed_h), max across files (C1)
    prededup_gate_h = 0.0    # sum of the per-file gate hours, before cross-file dedup
    stale_charge_h = 0.0     # numeric stale total actually charged (the per-file `stale` dict keeps its old shape)
    charged_sidecars = set()  # (st_dev, st_ino) of snapshot sidecars already charged (C4)
    for n, qp in enumerate(queues):
        q = load_queue(qp)   # C6: read the queue before its snapshot sidecar, so a keeper race can only overcount
        if q is None:
            unreadable.append(qp); continue
        # a peer snapshot carries the time it was taken (night_keeper.sh writes snapshot_at.txt beside it): its RUNNING
        # entry is counted up to that time; while the snapshot is older than 20 minutes the peer may have been running
        # all the time since, unseen, and that time is charged (once per sidecar)
        open_end = now
        if n > 0:
            sidecar = os.path.join(os.path.dirname(qp), "snapshot_at.txt")
            try:
                taken_s = float(open(sidecar).read().split()[0])
                if not math.isfinite(taken_s):
                    raise ValueError("snapshot time is not finite")
                taken = dt.datetime.fromtimestamp(taken_s, dt.timezone.utc)
            except Exception as exc:
                stale[qp] = f"no readable snapshot time ({type(exc).__name__})"
                unreadable.append(qp); continue
            if (taken - now).total_seconds() > FUTURE_SNAPSHOT_TOLERANCE_S:   # C3: never silently mask staleness
                stale[qp] = "snapshot time in the future (clock skew or corrupt epoch)"
                unreadable.append(qp); continue
            open_end = min(taken, now)
            age = max((now - taken).total_seconds(), 0.0) / 3600
            if age > STALE_AFTER_H:
                stale[qp] = round(age, 3)
                try:
                    st = os.stat(sidecar); sidecar_key = (st.st_dev, st.st_ino)
                except OSError:
                    sidecar_key = os.path.realpath(sidecar)
                if sidecar_key not in charged_sidecars:
                    charged_sidecars.add(sidecar_key); stale_charge_h += age
        try:
            attempts, odd, n_entries = attempts_of(q, prefixes, now, open_end)
        except Exception:
            unreadable.append(qp); continue
        deduped_attempts = sum(1 for k, (gate_h, conf_h) in attempts.items()
                               if k in seen and gate_h <= seen[k][0] and conf_h <= seen[k][1])
        file_gate_h = 0.0
        for k, (gate_h, conf_h) in attempts.items():            # across files: max, never sum (C1)
            file_gate_h += gate_h
            prev_gate, prev_conf = seen.get(k, (0.0, 0.0))
            seen[k] = (max(prev_gate, gate_h), max(prev_conf, conf_h))
        prededup_gate_h += file_gate_h
        per[qp] = {"hours": round(file_gate_h, 3), "entries": n_entries, "deduped_attempts": deduped_attempts}
        if odd:
            odd_all[qp] = odd
    confirmed_h = sum(conf for _, conf in seen.values())
    gate_h = sum(gate for gate, _ in seen.values())
    reserved_h = gate_h - confirmed_h                          # >= 0 per attempt: gate_f >= fin_f in every file
    if -1e-9 < reserved_h < 0:
        reserved_h = 0.0                                       # float dust only
    used = confirmed_h + reserved_h + stale_charge_h + margin  # the identity is computed, not asserted (C2)
    bad_authorisation = bool(authorisation) and "ceiling_h" not in authorisation      # the file exists and is not a valid authorisation
    sane_estimate = math.isfinite(estimate) and estimate >= 0   # a negative or non-finite estimate would lower or disable the test
    # an entry that started, did not finish and is not RUNNING ran for an unknown time: refuse until a person resolves it
    ok = bool(queues) and not unreadable and not bad_authorisation and not bad_corrections \
        and not odd_all and sane_estimate and used + estimate <= ceiling
    res = {"schema": "upb-budget-guard/1", "status": "COMPLETE" if ok else "FAILED", "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "ceiling_h": ceiling, "ceiling_h_on_command": command_ceiling, "authorisation": authorisation, "peer_margin_h": margin, "used_h": round(used, 3), "stage_estimate_h": estimate, "remaining_after_stage_h": round(ceiling - used - estimate, 3),
           "queues": per, "unreadable": unreadable, "stale_peer_snapshots_charged_h": stale, "started_without_finish": odd_all, "prefixes": list(prefixes),
           "used_confirmed_h": round(confirmed_h, 3), "used_reserved_h": round(reserved_h, 3), "stale_charge_h": round(stale_charge_h, 3),
           "margin_h": margin, "deduped_h": round(prededup_gate_h - gate_h, 3), "corrections": corrections}
    if bad_corrections:
        res["bad_corrections"] = True
    write_result(out, res)
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

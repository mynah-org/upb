#!/usr/bin/env python3
"""Queue watcher (worker-side): prints only on change, flushed, unbuffered end-to-end.

Run under ssh by the Mac monitor, e.g.
  ssh dgx 'python3 -u ~/upb-runtime/qwatch.py SA-N30-BRIDGETORTURE2'
Lines: 'ID STATUS' | 'MISSING ID' | 'QUEUE_UNREADABLE err' |
'KEEPER_ATTENTION <content>' / 'KEEPER_ATTENTION_CLEARED' |
'BEAT <iso> polls=<n>' every 5 polls (proof of life for the watch itself) |
'ALL_TERMINAL ...' / 'WATCH_EXIT reason=... code=N' once, at exit.

Lifecycle (permanent, 2026-12-30):
- Default (bounded watch): exits 0 once every explicitly watched ID has reached
  a terminal state. Exit 3 if a watched ID is still missing after the grace
  polls (a watch on a never-queued ID must fail loudly, not hang). Exit 4 if the
  queue stays unreadable for the bounded retry count.
- --follow: persistent monitoring; never exits on terminal states. The unreadable
  bound and --max-polls still apply, so even a follow watch cannot spin forever
  against a structurally broken queue silently: it exits 4 with a WATCH_EXIT line.
- --prefix P (with or without IDs): watches every entry whose ID starts with P,
  rescanned each poll (new matches join the watch). Bounded mode exits when the
  matched set is non-empty and all matched entries are terminal. No IDs and no
  prefix watches every non-terminal entry in the queue.

Terminal states are the queue's own: PASS, FAILED, BLOCKED, INCONCLUSIVE,
SKIPPED, COMPLETE, ERROR, TIMEOUT. HELD is deliberately NOT terminal (release
is an explicit act); bounded watches on HELD entries stay open by design.

Why the watcher lives remote-side: a local `ssh ... | awk` pipeline starved
events through downstream block buffering (2026-12-30 monitor failure). This
script dedupes remotely and flushes every line; the consumer must also read
unbuffered. Bounded ssh retries belong to the launcher, e.g.:
  for i in 1 2 3; do ssh dgx 'python3 -u ~/upb-runtime/qwatch.py ID' && break; sleep 30; done
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

QUEUE = "/home/gabriele/upb-runtime/queues/standalone.json"
ATTENTION = Path("/home/gabriele/upb-runtime/worker/standalone/KEEPER_ATTENTION")
TERMINAL = {"PASS", "FAILED", "BLOCKED", "INCONCLUSIVE", "SKIPPED", "COMPLETE", "ERROR", "TIMEOUT"}


def snapshot(queue_path=QUEUE, ids=(), prefix=None):
    """{id: status} for watched entries, or (None, err) if the queue is unreadable.

    Pure file read, no retained state: safe to unit-test on synthetic queues.
    With explicit ids, only those are returned (missing ones are absent).
    With a prefix (and no ids), every entry whose id starts with it matches.
    With neither, every non-terminal entry matches."""
    try:
        with open(queue_path) as fh:
            q = json.load(fh)
    except Exception as e:  # unreadable must be loud and distinct, never an empty snapshot
        return None, f"{type(e).__name__}"
    es = q if isinstance(q, list) else q.get("entries", [])
    out = {}
    for x in es:
        if not isinstance(x, dict):
            continue
        eid = x.get("id", "")
        if ids and eid not in ids:
            continue
        if prefix is not None and not ids and not eid.startswith(prefix):
            continue
        if not ids and prefix is None and (x.get("status") or "?") in TERMINAL:
            continue  # watch-everything mode tracks only non-terminal entries
        out[eid] = x.get("status") or "?"
    return out, None


def watched_ids(snap, ids, prefix):
    """The set the bounded-exit rule applies to, given one snapshot."""
    if ids:
        return set(ids)
    if prefix is not None:
        return set(snap)
    return set(snap)  # snapshot() already restricted to non-terminal entries


def run(queue_path=QUEUE, attention_path=ATTENTION, ids=(), prefix=None, follow=False,
        poll_interval=60.0, missing_grace=10, max_unreadable=30, max_polls=0,
        emit=print, sleep=time.sleep) -> int:
    """One watch session. Returns the process exit code (see module docstring).

    All side effects go through emit/sleep so tests can drive whole lifecycles
    against synthetic queue files with zero real waiting."""
    seen: dict = {}
    att_seen = None
    poll = 0
    unreadable_run = 0
    empty_prefix_run = 0
    missing_run = {eid: 0 for eid in ids}

    def finish(code, reason):
        emit(f"WATCH_EXIT reason={reason} code={code}", flush=True)
        return code

    while True:
        poll += 1
        if max_polls and poll > max_polls:
            return finish(5, "max_polls")
        snap, err = snapshot(queue_path, ids, prefix)
        if err is not None:
            unreadable_run += 1
            if seen.get("QUEUE_UNREADABLE") != err:
                seen["QUEUE_UNREADABLE"] = err
                emit(f"QUEUE_UNREADABLE {err}", flush=True)
            if unreadable_run >= max_unreadable:
                return finish(4, "queue_unreadable_bounded_retries_exhausted")
        else:
            unreadable_run = 0
            seen.pop("QUEUE_UNREADABLE", None)
            for eid in ids:
                if eid not in snap:
                    missing_run[eid] = missing_run.get(eid, 0) + 1
                    if seen.get(eid) != "MISSING":
                        seen[eid] = "MISSING"
                        emit(f"MISSING {eid}", flush=True)
                    if not follow and missing_run[eid] > missing_grace:
                        return finish(3, f"watched_id_missing_beyond_grace:{eid}")
                else:
                    missing_run[eid] = 0
            for eid, st in sorted(snap.items()):
                if seen.get(eid) != st:
                    seen[eid] = st
                    emit(f"{eid} {st}", flush=True)
            if not follow:
                want = watched_ids(snap, ids, prefix)
                if want and all(snap.get(eid) in TERMINAL for eid in want):
                    emit(f"ALL_TERMINAL ids={','.join(sorted(want))}", flush=True)
                    return finish(0, "all_terminal")
                if not want and prefix is None and not ids:
                    # watching everything: an empty non-terminal snapshot = done,
                    # but only after the queue was readable at least once (err is None here)
                    emit("ALL_TERMINAL ids=(queue)", flush=True)
                    return finish(0, "all_terminal")
                if not want and prefix is not None:
                    empty_prefix_run += 1
                    if empty_prefix_run > missing_grace:
                        return finish(3, f"prefix_matched_nothing_beyond_grace:{prefix}")
                else:
                    empty_prefix_run = 0
        att = Path(attention_path).read_text().strip() if Path(attention_path).exists() else None
        if att != att_seen:
            if att is None:
                if att_seen is not None:
                    emit("KEEPER_ATTENTION_CLEARED", flush=True)
            else:
                emit(f"KEEPER_ATTENTION {att[:120]}", flush=True)
            att_seen = att
        if poll % 5 == 0:
            emit(f"BEAT {datetime.now(timezone.utc).isoformat()} polls={poll}", flush=True)
        sleep(poll_interval)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="*", help="queue entry ids to watch (default: exit when all are terminal)")
    ap.add_argument("--follow", action="store_true", help="persistent monitoring: never exit on terminal states")
    ap.add_argument("--prefix", default=None, help="also watch every entry whose id starts with this prefix")
    ap.add_argument("--poll-interval", type=float, default=60.0)
    ap.add_argument("--missing-grace", type=int, default=10, help="polls a missing watched id is tolerated before exit 3")
    ap.add_argument("--max-unreadable", type=int, default=30, help="consecutive unreadable polls tolerated before exit 4")
    ap.add_argument("--max-polls", type=int, default=0, help="hard poll bound, 0 = none (follow mode safety valve)")
    ap.add_argument("--queue", default=QUEUE)
    a = ap.parse_args(argv)
    return run(queue_path=a.queue, ids=tuple(a.ids), prefix=a.prefix, follow=a.follow,
               poll_interval=a.poll_interval, missing_grace=a.missing_grace,
               max_unreadable=a.max_unreadable, max_polls=a.max_polls)


if __name__ == "__main__":
    sys.exit(main())

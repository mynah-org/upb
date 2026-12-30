#!/usr/bin/env python3
"""Keeper of one standalone queue worker (cron, every 10 minutes; runs on the worker, needs no other machine).

It starts the queue worker when, and only when, ALL of this holds; otherwise it does nothing and says why:
  1. no other keeper is running (non-blocking flock on <runtime>/keeper.lock);
  2. no stop file exists: <runtime>/KEEPER_STOP (this queue) or the machine-wide one (--machine-stop, default
     <runtime>/../../KEEPER_STOP). A manual stop, pause or maintenance state is a file somebody created, and only
     that person removes it. It is looked at again immediately before the start;
  3. nobody holds the worker's singleton locks (<runtime>/worker.lock, <queue>.worker.lock). The locks are READ in
     /proc/locks, never taken: a probe that takes the lock can make a worker that is just starting refuse itself;
  4. no tmux session of the worker exists (a session without the lock is a worker starting or stopping: wait; after
     WAIT_LIMIT_S of that it is reported, not acted on);
  5. no job of the lane is alive without its worker (tools/r9/qlive.py: job lock, control group, process group
     of the last child) and the worker's last heartbeat does not say RUNNING;
  6. the queue file parses and no entry is RUNNING. An entry left RUNNING by a dead worker is an ORPHAN: this tool
     never decides what happened to it (tools/r9/qrecover.py and qstale.py do) and never starts beside it;
  7. the queue holds an entry the worker would admit now (queue_worker's own dependency pass and admission, on a
     copy, from the repository's directory as the worker runs; HELD is never admissible; the queue is not written);
  8. the disk has the free space the launchers require (the smaller of the runtime's and the queue's file systems);
  9. the start budget is not used up: at most MAX_STARTS starts while no entry COMPLETED A NEW RUN in between (an
     (id, run_id) pair never seen before in a completed status; a BLOCKED entry, a removed entry or a retry that
     has not run yet is not progress). There is no time window: after the third start without progress the keeper
     stays in attention until an entry completes a new run or a person removes keeper_state.json.
The keeper never edits the queue, never runs an entry and never accounts GPU time: the worker and the
launchers' own guards (gate, budget, disk, dependencies) stay the only path to a job. Any doubt, any error and any
unreadable state = no start, and a record. Decisions other than "healthy" / "idle" are appended to
<runtime>/keeper_decisions.jsonl; "attention" also writes <runtime>/KEEPER_ATTENTION, which only a "healthy" round
removes (a start is not yet a healthy worker). Two decisions carry the liveness verdicts below without touching
KEEPER_ATTENTION: "expiring_soon" (logged warning) and "renew" (below).
 10. liveness (added 2026-12-29 after the 8 h expiry incident: a worker started 20:37Z expired 04:37Z with PENDING
     work waiting and nobody noticed): the worker's heartbeat.json carries ts / remaining_s / expires_at /
     last_started / last_finished next to the legacy fields. classify_liveness() names the state HEALTHY,
     EXPIRING_SOON (remaining < EXPIRING_SOON_S with pending or running work), DEAD_WITH_PENDING (no live worker
     + pending entries) or IDLE_OK, plus STALE_HEARTBEAT (lock held, heartbeat older than HEARTBEAT_STALE_S:
     alive but not beating -> attention, never a second start). When a worker nears expiry with admissible
     pending work and NOTHING running (queue entry, heartbeat state and lane jobs all checked, stop file and
     state re-checked at the last moment), decision "renew" SIGTERMs the verified worker pid, waits for its
     singleton locks to be released and only then starts a fresh worker through the ordinary counted start
     path. Mid-entry the worker is never signalled: it finishes its current entry past --max-runtime-s and
     exits between entries; the keeper then warns EXPIRING_SOON and restarts it after that exit. Renewal is
     counted as a start (the 3-start budget above applies), is recorded before it runs, and aborts on any doubt.
     --check is a read-only probe for an external monitor: it prints one verdict line and exits 0 (HEALTHY /
     IDLE_OK), 3 (EXPIRING_SOON), 4 (DEAD_WITH_PENDING), 5 (STALE_HEARTBEAT / UNKNOWN); it starts, signals and
     writes nothing.
Disable: touch <runtime>/KEEPER_STOP. Uninstall and cron line: docs/STANDALONE.md, "Keeper".
usage: keeper.py --queue Q.json --runtime DIR --name NAME [--machine-stop FILE] [--start-cmd CMD] [--min-free-gb N] [--dry-run] [--check]
exit 0 when a decision was taken (the decision is the output), 2 on a usage error; --check exits as above."""
import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools" / "r9"))
import qlive  # noqa: E402
import queue_worker as QW  # noqa: E402

MAX_STARTS = 3
WAIT_LIMIT_S = 1200.0
QUEUE_LOCK_WAIT_S = 10.0
EXPIRING_SOON_S = 1200.0          # remaining worker lifetime under which pending/running work makes it EXPIRING_SOON
try:
    HEARTBEAT_STALE_S = max(180.0, 6 * float(os.environ.get("UPB_HEARTBEAT_S", "30")))   # worker beats every poll (idle) / UPB_HEARTBEAT_S (running)
except ValueError:
    HEARTBEAT_STALE_S = 180.0
RENEW_TERM_WAIT_S = 30.0          # after SIGTERM: bounded wait for the worker's singleton locks to be released before any start
RAN = {"PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE"}


def lock_held(path, proc_locks="/proc/locks"):
    """True / False: does any process hold a flock on `path`; None when that cannot be known (the caller refuses).
    Read-only: the lock itself is never requested."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False                                          # a lock file that does not exist is held by nobody
    except OSError:
        return None
    try:
        lines = open(proc_locks).read().splitlines()
    except OSError:
        return None
    want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    for line in lines:
        f = line.split()                                      # "1: FLOCK ADVISORY WRITE 1234 103:02:5678 0 EOF"; a waiter is "1: -> FLOCK ..."
        if len(f) >= 6 and f[1] == "FLOCK" and f[5] == want:  # a HELD flock on exactly this file (not a waiter, not a POSIX lock)
            return True
    return False


def session_exists(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", f"=upb-{name}"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None                                           # unknown: the caller refuses


def read_queue(path, wait_s=QUEUE_LOCK_WAIT_S):
    """-> (entries, None) or (None, reason). Read under the queue editors' lock (bounded wait), never written."""
    try:
        with open(str(Path(path).resolve()) + ".lock", "a+") as lf:
            end = time.monotonic() + wait_s
            while True:
                try:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    if time.monotonic() >= end:
                        return None, f"the queue lock was not free within {wait_s:g} s"
                    time.sleep(0.2)
            entries = QW.entries_of(QW.load_queue(path))
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"queue unreadable: {type(e).__name__}: {e}"
    if not isinstance(entries, list) or any(not isinstance(x, dict) or not isinstance(x.get("id"), str) for x in entries):
        return None, "queue malformed: entries must be objects with a string id"
    if len({x["id"] for x in entries}) != len(entries):
        return None, "queue malformed: duplicate entry ids"
    return entries, None


def admissible(entries):
    """Id of the entry a worker would start now, or None. Works on a copy: neither the list nor the file changes."""
    q = copy.deepcopy(entries)
    QW.apply_reconciliation(q, None)
    entry, _ = QW.admission(q)
    return None if entry is None else entry["id"]


def completed(entries):
    """The runs that completed, as short digests of (id, run_id): BLOCKED, HELD, PENDING and a status without a run
    are not in it."""
    return sorted({hashlib.sha256(json.dumps([x["id"], str(x.get("run_id"))]).encode()).hexdigest()[:16]
                   for x in entries if x.get("status") in RAN and x.get("run_id")})


def load_state(rt):
    """-> (state, None) or (None, reason). A missing file is an empty state; an unreadable or malformed one is NOT."""
    p = Path(rt) / "keeper_state.json"
    try:
        s = json.loads(p.read_text())
    except FileNotFoundError:
        return {"starts": [], "seen": []}, None
    except (OSError, ValueError) as e:
        return None, f"keeper_state.json unreadable ({type(e).__name__}): remove it by hand after looking at the worker"
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    ok = (isinstance(s, dict) and isinstance(s.get("starts", []), list) and all(num(x) for x in s.get("starts", []))
          and isinstance(s.get("seen", []), list) and all(isinstance(x, str) for x in s.get("seen", [])) and num(s.get("wait_since", 0)))
    if not ok:
        return None, "keeper_state.json malformed: remove it by hand after looking at the worker"
    s.setdefault("starts", []); s.setdefault("seen", [])
    return s, None


def stop_file(args):
    rt = Path(args.runtime).resolve()
    for stop in (rt / "KEEPER_STOP", Path(args.machine_stop) if args.machine_stop else rt.parent.parent / "KEEPER_STOP"):
        if stop.exists() or stop.is_symlink():                # a broken link is still somebody's stop
            return str(stop)
    return None


def read_heartbeat(rt):
    """-> (heartbeat dict or None, error or None). A missing file is (None, None): never started, or already moved
    aside. A malformed one is (None, reason): its state cannot be trusted."""
    try:
        hb = json.loads((Path(rt) / "heartbeat.json").read_text())
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as e:
        return None, f"heartbeat.json unreadable: {type(e).__name__}"
    if not isinstance(hb, dict):
        return None, "heartbeat.json unreadable: not an object"
    return hb, None


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _hb_ts(hb):
    """The heartbeat's epoch second: the numeric `ts` when present, else the legacy ISO `at`; None if neither parses."""
    if not isinstance(hb, dict):
        return None
    if _num(hb.get("ts")):
        return float(hb["ts"])
    at = hb.get("at")
    if isinstance(at, str):
        try:
            return dt.datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def hb_remaining_s(hb, now):
    """Seconds of worker lifetime left AT `now`: the sampled remaining_s decayed by the heartbeat's age, else
    expires_at - now; None when the heartbeat carries neither (a legacy worker)."""
    if not isinstance(hb, dict):
        return None
    if _num(hb.get("remaining_s")):
        ts = _hb_ts(hb)
        return float(hb["remaining_s"]) - (max(0.0, now - ts) if ts is not None else 0.0)
    exp = hb.get("expires_at")
    if isinstance(exp, str):
        try:
            return dt.datetime.fromisoformat(exp.replace("Z", "+00:00")).timestamp() - now
        except ValueError:
            return None
    return None


def classify_liveness(now, hb, *, lock_held, pending_ids=(), running_ids=(), stale_after_s=None, expiring_soon_s=EXPIRING_SOON_S):
    """-> (verdict, detail). Pure: the caller supplies the clock, the heartbeat (or None) and who holds the worker
    lock. The lock is the truth about liveness; the heartbeat only refines it (staleness, remaining lifetime).
    Verdicts: HEALTHY / EXPIRING_SOON (lock held), DEAD_WITH_PENDING / IDLE_OK (lock free), STALE_HEARTBEAT
    (lock held but the heartbeat is too old to trust: alive, not beating)."""
    if stale_after_s is None:
        stale_after_s = HEARTBEAT_STALE_S
    pending_ids, running_ids = list(pending_ids), list(running_ids)
    if lock_held:
        ts = _hb_ts(hb)
        if ts is not None and now - ts > stale_after_s:
            return "STALE_HEARTBEAT", (f"a queue worker holds its lock (heartbeat pid {hb.get('worker_pid')}) but its heartbeat is "
                                       f"{now - ts:.0f} s old (> {stale_after_s:g} s): alive but not beating")
        rem = hb_remaining_s(hb, now)
        if rem is not None and rem < expiring_soon_s and (pending_ids or running_ids):
            entry = f", entry {hb.get('entry')}" if hb.get("entry") else ""
            return "EXPIRING_SOON", (f"worker pid {hb.get('worker_pid')} expires in {rem:.0f} s (heartbeat state {hb.get('state')}{entry}) "
                                     f"with {len(pending_ids)} pending and {len(running_ids)} running")
        return "HEALTHY", "a queue worker holds the worker lock"
    if pending_ids:
        extra = f" and {len(running_ids)} left RUNNING" if running_ids else ""
        return "DEAD_WITH_PENDING", f"no live worker (the worker lock is free) with {len(pending_ids)} pending{extra}: entries waiting on a dead worker"
    return "IDLE_OK", "no live worker and nothing pending"


def terminate_worker(pid):
    os.kill(pid, signal.SIGTERM)


def _pid_is_queue_worker(pid):
    """True only when /proc/<pid>/cmdline is readable and names queue_worker.py: the pid a renewal would signal is
    the worker's own, verified at the last moment. Unverifiable (no /proc, pid gone) is False: fail closed."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return b"queue_worker" in cmdline


def wait_worker_exit(args, rt, pid, timeout_s=RENEW_TERM_WAIT_S):
    """True when pid is gone and neither singleton lock reads held. A dead pid released its flocks with the process;
    a lock still reading held (by anyone) or a pid still alive at the deadline is False: no start beside it."""
    table = getattr(args, "proc_locks", None) or "/proc/locks"
    locks = [str(Path(args.queue).resolve()) + ".worker.lock", str(Path(rt) / "worker.lock")]
    end = time.monotonic() + timeout_s
    while True:
        held = [lock_held(p, table) for p in locks]
        try:
            os.kill(pid, 0); pid_alive = True
        except ProcessLookupError:
            pid_alive = False
        except PermissionError:
            pid_alive = True
        if not pid_alive and not any(h is True for h in held):
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.5)


def _pre_renew_recheck(args, rt):
    """-> (worker pid, None) or (None, reason): the last-moment conditions for signalling the expiring worker.
    Re-reads heartbeat and queue: nothing may have started running since the round decided."""
    hb, herr = read_heartbeat(rt)
    if herr:
        return None, herr
    if hb is None:
        return None, "heartbeat.json is missing"
    pid = hb.get("worker_pid")
    if not isinstance(pid, int) or isinstance(pid, bool):
        return None, "heartbeat.json carries no worker pid"
    if hb.get("state") == "RUNNING":
        return None, f"the heartbeat now says RUNNING ({hb.get('entry')})"
    entries, err = read_queue(args.queue)
    if err:
        return None, err
    running = [x["id"] for x in entries if x.get("status") == "RUNNING"]
    if running:
        return None, f"entries are RUNNING in the queue now: {running[:5]}"
    return pid, None


def check_verdict(args, now):
    """The read-only --check probe: -> (exit code, one-line verdict). Reads locks, heartbeat and queue statuses;
    starts, signals and writes nothing."""
    rt = Path(args.runtime).resolve()
    table = getattr(args, "proc_locks", None) or "/proc/locks"
    locks = [lock_held(str(Path(args.queue).resolve()) + ".worker.lock", table), lock_held(str(rt / "worker.lock"), table)]
    if any(h is None for h in locks):
        return 5, "UNKNOWN: the worker's locks could not be read (/proc/locks)"
    hb, herr = read_heartbeat(rt)
    if herr:
        return 5, f"UNKNOWN: {herr}"
    entries, err = read_queue(args.queue)
    if err:
        return 5, f"UNKNOWN: {err}"
    verdict, detail = classify_liveness(now, hb, lock_held=any(locks),
                                        pending_ids=[x["id"] for x in entries if x.get("status") == "PENDING"],
                                        running_ids=[x["id"] for x in entries if x.get("status") == "RUNNING"])
    code = {"HEALTHY": 0, "IDLE_OK": 0, "EXPIRING_SOON": 3, "DEAD_WITH_PENDING": 4, "STALE_HEARTBEAT": 5}[verdict]
    return code, f"{verdict}: {detail}"


def decide(args, now=None, session=session_exists, held=None, free_gb=None, alive=qlive.alive_reasons):
    """-> (decision, detail, state, fingerprint). `start` is the only decision that leads to an action."""
    now = time.time() if now is None else now
    rt = Path(args.runtime).resolve()
    if held is None:
        def held(p):
            return lock_held(p, getattr(args, "proc_locks", None) or "/proc/locks")
    stop = stop_file(args)
    if stop:
        return "stopped", f"stop file {stop}", None, None
    locks = [held(str(Path(args.queue).resolve()) + ".worker.lock"), held(str(rt / "worker.lock"))]
    if any(h is None for h in locks):
        return "attention", "the worker's locks could not be read (/proc/locks)", None, None
    state, err = load_state(rt)
    if any(locks):
        if state is not None and state.get("wait_since"):
            state["wait_since"] = 0; state["_dirty"] = True
        hb, _herr = read_heartbeat(rt)                        # the lock is the truth; a missing/broken heartbeat only loses the refinement below
        entries, err = read_queue(args.queue)
        if err:
            # Helium review 2026-12-30: a held lock with an unreadable queue is
            # NOT healthy evidence (decide() previously short-circuited here and
            # cleared KEEPER_ATTENTION). Fail closed into attention.
            return "attention", f"worker lock held but the queue is unreadable: {err}", state, None
        pending = [x["id"] for x in entries if x.get("status") == "PENDING"]
        running = [x["id"] for x in entries if x.get("status") == "RUNNING"]
        verdict, vdetail = classify_liveness(now, hb, lock_held=True, pending_ids=pending, running_ids=running)
        if verdict == "STALE_HEARTBEAT":
            return "attention", vdetail + " (nothing started, nothing killed; look at the worker)", state, None
        if verdict == "EXPIRING_SOON":
            pid = hb.get("worker_pid") if hb else None
            if state is not None and isinstance(pid, int) and not isinstance(pid, bool) and hb.get("state") != "RUNNING" and not running:
                try:
                    nxt = admissible(entries)
                except Exception:
                    nxt = None                                # unreadable admission: warn only, never signal on a guess
                if nxt is not None:
                    done = completed(entries)
                    if set(done) - set(state["seen"]):        # a run never seen before completed: the budget starts again
                        state["starts"] = []; state["seen"] = sorted(set(state["seen"]) | set(done)); state["_dirty"] = True
                    if len(state["starts"]) >= MAX_STARTS:
                        return "attention", (f"worker pid {pid} expires within {EXPIRING_SOON_S:g} s and {len(state['starts'])} starts already "
                                             f"happened without a new completed run: not renewed (move keeper_state.json aside to reset, after looking at the worker)"), state, None
                    try:
                        living = alive(str(rt))
                    except Exception:
                        living = ["unreadable"]
                    if not living:
                        return "renew", f"worker pid {pid} expires in {hb_remaining_s(hb, now):.0f} s with {nxt} admissible and nothing running", state, None
            return "expiring_soon", vdetail, state, None
        return "healthy", "a queue worker holds the worker lock", state, None
    if err:
        return "attention", err, None, None
    s = session(args.name)
    if s is None:
        return "attention", "tmux could not be asked whether the worker's session exists", state, None
    if s:
        since = state.get("wait_since") or now
        if state.get("wait_since") != since:
            state["wait_since"] = since; state["_dirty"] = True
        if abs(now - since) >= WAIT_LIMIT_S:
            return "attention", f"session upb-{args.name} has existed without the worker lock for {abs(now - since) / 60:.0f} minutes: look at it (nothing was started)", state, None
        return "wait", f"session upb-{args.name} exists without the worker lock (starting or stopping)", state, None
    if state.get("wait_since"):
        state["wait_since"] = 0; state["_dirty"] = True
    try:
        living = alive(str(rt))
    except Exception as e:
        return "attention", f"the lane's jobs could not be checked: {type(e).__name__}: {e}", state, None
    if living:
        return "attention", f"a job of this lane is alive without its worker: {'; '.join(living)[:300]}", state, None
    hb, herr = read_heartbeat(rt)
    if herr:
        return "attention", herr, state, None
    hb = hb or {}
    if hb.get("state") == "RUNNING":
        return "attention", (f"the last heartbeat says a job was RUNNING ({hb.get('entry')}) when the worker went away. Confirm the job is dead and resolve its "
                             f"queue entry (qrecover.py / qstale.py); THEN move {rt / 'heartbeat.json'} aside: the keeper does not clear it by itself"), state, None
    entries, err = read_queue(args.queue)
    if err:
        return "attention", err, state, None
    orphans = [x["id"] for x in entries if x.get("status") == "RUNNING"]
    if orphans:
        return "attention", f"entries left RUNNING with no worker (orphans; resolve with qrecover.py / qstale.py): {orphans[:5]}", state, None
    try:
        nxt = admissible(entries)
    except Exception as e:                                    # an entry the admission code cannot read: no start
        return "attention", f"admission failed: {type(e).__name__}: {e}", state, None
    if nxt is None:
        return "idle", "no admissible entry", state, None
    if free_gb is None:
        try:
            free_gb = min(shutil.disk_usage(p).free for p in (rt, Path(args.queue).resolve().parent)) / 2**30
        except OSError as e:
            return "attention", f"free space could not be read: {type(e).__name__}", state, None
    if not free_gb >= args.min_free_gb:
        return "attention", f"free space {free_gb:.0f} GiB under the {args.min_free_gb:g} GiB line", state, None
    done = completed(entries)
    if set(done) - set(state["seen"]):                        # a run never seen before completed: progress, the budget starts again
        state["starts"] = []; state["seen"] = sorted(set(state["seen"]) | set(done)); state["_dirty"] = True
    if len(state["starts"]) >= MAX_STARTS:
        return "attention", f"{len(state['starts'])} starts and no entry completed a new run since: not started again (move keeper_state.json aside to reset, after looking at the worker)", state, None
    return "start", nxt, state, None


def record(rt, decision, detail, now):
    with open(Path(rt) / "keeper_decisions.jsonl", "a") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "decision": decision, "detail": detail}, ensure_ascii=False) + "\n")


def act(args, rt, now):
    decision, detail, state, fp = decide(args, now)
    dirty = state.pop("_dirty", False) if state is not None else False
    if dirty and not args.dry_run and decision != "start":
        QW.atomic_write(rt / "keeper_state.json", state)      # since when a session without a worker has been seen
    if decision == "start" and not args.dry_run:
        _cmd = shlex.split(args.start_cmd) if args.start_cmd else ["bash", str(HERE / "start_worker.sh"), args.name]   # parse check only: an unparseable command raises here, before anything is counted
        stop = stop_file(args)                                # a stop created while this round was deciding
        if stop:
            return "stopped", f"stop file {stop} appeared before the start (nothing started, nothing counted)"
        state["starts"] = state["starts"] + [now]
        QW.atomic_write(rt / "keeper_state.json", state)      # recorded BEFORE the start: a start that hangs or fails still counts
        tail, err = _run_start_cmd(args, rt)                  # the split above already proved the command parses (an unparseable one is never counted)
        if err:
            return "attention", err
        return "start", f"next {detail}; {tail}"
    if decision == "renew" and not args.dry_run:
        return renew(args, rt, now, detail, state)
    return decision, detail


def _start_cmd(args):
    return (shlex.split(args.start_cmd) if args.start_cmd else ["bash", str(HERE / "start_worker.sh"), args.name]), None


def _run_start_cmd(args, rt):
    """-> (tail, None) on exit 0, else (None, attention detail). Output goes to a file, not a pipe: a worker that
    inherits a pipe would hold this round until it ends."""
    cmd, _ = _start_cmd(args)
    out = rt / "keeper_start.out"
    try:
        with open(out, "w") as o:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=o, stderr=subprocess.STDOUT, timeout=120)
        tail = out.read_text(errors="replace").strip()[-200:]
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"start command failed: {type(e).__name__}: {e}"
    if r.returncode != 0:
        return None, f"start command exit {r.returncode}: {tail}"
    return tail, None


def renew(args, rt, now, detail, state):
    """Decision "renew": replace an expiring-but-idle worker with a fresh one, without ever running two.

    The order is the safety argument: stop file, last-moment re-read (heartbeat state + queue RUNNING + verified
    pid), SIGTERM, bounded wait until the pid is gone and both singleton locks read free, lane-jobs re-check, and
    only then the ordinary counted start (recorded in keeper_state.json BEFORE the start command runs, like every
    start). Any doubt aborts at its step with nothing signalled further and nothing started: a worker that refuses
    to die keeps its locks, and the singleton flock refuses any second worker anyway."""
    stop = stop_file(args)
    if stop:
        return "stopped", f"stop file {stop} appeared before the renewal (nothing signalled, nothing started, nothing counted)"
    pid, err = _pre_renew_recheck(args, rt)
    if err:
        return "attention", f"renewal aborted: {err} (nothing signalled, nothing started)"
    if not _pid_is_queue_worker(pid):
        return "attention", f"renewal aborted: pid {pid} is not verifiably this queue worker (nothing signalled, nothing started)"
    try:
        terminate_worker(pid)
    except OSError as e:
        return "attention", f"renewal: SIGTERM to worker pid {pid} failed: {type(e).__name__}: {e} (nothing started)"
    if not wait_worker_exit(args, rt, pid):
        return "attention", (f"renewal: worker pid {pid} did not exit within {RENEW_TERM_WAIT_S:g} s of SIGTERM or still holds its lock: "
                             f"nothing started (look at it; a second worker would refuse itself)")
    try:
        living = qlive.alive_reasons(str(rt))
    except Exception as e:
        return "attention", f"renewal: the lane's jobs could not be checked after the worker exited: {type(e).__name__}: {e} (nothing started)"
    if living:
        return "attention", f"renewal: a job of this lane is alive after the worker exited: {'; '.join(living)[:300]} (nothing started)"
    stop = stop_file(args)
    if stop:
        return "stopped", f"stop file {stop} appeared before the renewed start (worker {pid} already exited; nothing started, nothing counted)"
    state["starts"] = state["starts"] + [now]
    QW.atomic_write(rt / "keeper_state.json", state)          # recorded BEFORE the start: a renewal that hangs or fails still counts
    tail, err = _run_start_cmd(args, rt)
    if err:
        return "attention", err
    return "renew", f"worker pid {pid} replaced before its expiry ({detail}); {tail}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--machine-stop", default=None, help="machine-wide stop file (default <runtime>/../../KEEPER_STOP)")
    ap.add_argument("--start-cmd", default=None, help="default: bash standalone/start_worker.sh NAME")
    ap.add_argument("--min-free-gb", default=os.environ.get("UPB_MIN_FREE_GB", "100"))
    ap.add_argument("--proc-locks", default="/proc/locks", help="the kernel's lock table (tests give a file)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true", help="read-only liveness probe for an external monitor: one verdict line, exit 0/3/4/5, nothing started or written")
    args = ap.parse_args(argv)
    rt = Path(args.runtime).resolve()
    if not rt.is_dir() or not os.path.isfile(args.queue):
        print(f"keeper: {args.runtime} or {args.queue} does not exist: nothing is created here", file=sys.stderr)
        return 2
    # every path is made absolute HERE, before the change of directory below gives relative ones another meaning
    args.runtime, args.queue, args.proc_locks = str(rt), str(Path(args.queue).resolve()), os.path.abspath(args.proc_locks)
    args.machine_stop = os.path.abspath(args.machine_stop) if args.machine_stop else None
    now = time.time()
    if args.check:
        os.chdir(HERE.parent)
        try:
            code, line = check_verdict(args, now)
        except Exception as e:                                # a probe that crashes is UNKNOWN, never a silent healthy
            code, line = 5, f"UNKNOWN: checker error: {type(e).__name__}: {e}"
        print(line)
        return code
    try:
        kl = open(rt / "keeper.lock", "a+")
        try:
            fcntl.flock(kl.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0                                          # another keeper is deciding
        args.min_free_gb = float(args.min_free_gb)
        os.chdir(HERE.parent)                                 # the worker's own directory: relative paths in entries mean the same
        decision, detail = act(args, rt, now)
    except Exception as e:                                    # nothing above may end in a start, or in a silent crash
        decision, detail = "attention", f"keeper error: {type(e).__name__}: {e}"
    try:
        if decision not in ("healthy", "idle"):
            record(rt, decision + ("(dry-run)" if args.dry_run else ""), detail, now)
        att = rt / "KEEPER_ATTENTION"
        if not args.dry_run:
            if decision == "attention":
                att.write_text(detail + "\n")
            elif decision == "healthy":
                att.unlink(missing_ok=True)
    except OSError as e:
        print(f"keeper: the decision could not be recorded: {type(e).__name__}: {e}", file=sys.stderr)
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))} {decision}: {detail}")     # dated: the cron log shows every round
    return 0


if __name__ == "__main__":
    sys.exit(main())

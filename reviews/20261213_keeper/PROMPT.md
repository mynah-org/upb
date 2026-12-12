You are an independent reviewer (role: Neon, high effort). Review a NEW component before it is installed permanently: a cron keeper for a queue worker on two GPU research machines. You did not write it. Assume its author is wrong until the code shows otherwise.

Context. Each machine runs ONE queue worker (standalone/queue_worker.py, full text below) inside tmux, started by standalone/start_worker.sh. The worker exits by design after --max-runtime-s (8 hours) once its current job ends; nobody restarted it during an outage of the development machine and a GPU sat idle with PENDING entries. standalone/keeper.py is meant to be run by cron every 10 minutes on the machine itself and to start the worker again when that is safe. Jobs are long GPU trainings and generations: a duplicated job, a second worker on one queue, or a job started beside an orphaned one costs money and can corrupt evidence. GPU-hour accounting is done by the launchers a queue entry calls (not shown), never by the worker or the keeper.

Owner's requirements for the keeper: at most one active worker per queue; atomic locking and race-safe start; no restart when the worker is healthy; restart after normal expiry when valid pending work exists; safe handling of orphaned RUNNING records; no duplicate training, generation or budget accounting; respect manual stop / pause / maintenance; respect budget, disk, dependency and experimental gates; fail closed on ambiguous state; bounded retries and backoff; clear logs; documented disable / uninstall.

Questions. Answer each with code locations and a CONCRETE scenario (sequence of events, file contents, timing) — not a general worry:
1. Can two workers ever run on one queue because of the keeper (keeper vs keeper, keeper vs a manual start_worker.sh, keeper vs a worker that is just starting or just exiting, cron overlap, a hung tmux)? Walk through every interleaving of the lock tests in decide() with acquire_singleton() in the worker and with `tmux has-session` / `tmux new-session` in start_worker.sh.
2. Can the keeper cause an entry to run twice, or a job to start while an orphaned job of a dead worker is still alive? What exactly does a freshly started worker do with an entry left RUNNING (read the worker's main loop, admission and reconcile_dependencies)? Is "never start beside an orphan" implemented for every way an orphan can exist (e.g. the worker died between marking RUNNING and starting the child; the worker was killed while its child survived; the queue was edited)?
3. Is there a state in which the keeper should start the worker and never will (a liveness failure that leaves a GPU idle silently)? In particular: lock_free() opens the lock file with "a+" — can the keeper's own probe make a starting worker's acquire_singleton() fail (rc 3) and can that repeat for ever? Does the probe truncate or alter the holder text? What happens with the tee pipeline in start_worker.sh when the worker exits 3?
4. The start budget (MAX_STARTS within WINDOW_S while the count of final entries is unchanged): can it be defeated (a worker that crashes after finishing nothing but changing a status to BLOCKED; clock changes; a corrupted state file; a queue whose entries are removed)? Is counting BLOCKED as final right?
5. admissible() calls apply_reconciliation and admission on a deep copy: does any of them have side effects outside the copy (files, other queues read through "requires", environment)? Can the keeper's view of "admissible" differ from the worker's (e.g. requires on another queue file, relative paths, cwd)?
6. Stop files: rt.parent.parent / "KEEPER_STOP" assumes runtime = <upb-runtime>/worker/<name>. Is a mis-set path a silent loss of the stop mechanism? Any race between a person creating the stop file and a start in progress?
7. Failure handling: every exception path in main() and decide() — is there one that ends in a start, or in a crash that cron repeats silently for ever without a record?
8. Tests (tests/test_keeper.py): for each requirement above name the test that would fail if the behaviour were removed, and list every mutation of keeper.py that the tests let live (e.g. removing one of the two lock tests, the orphan check, the stop-file check for one location, the disk check, `d == done` in the start budget, recording the start before running it, the dry-run guard, FINAL membership). List missing scenarios: normal expiry, coordinator loss, stale locks, concurrent keepers, orphaned jobs, exhausted budget, manual stop.
9. What must be validated by EXECUTION on the real machine before the cron line is installed, in which order, and what would make you say NO-GO?

Give a table: item, status (OK / DEFECT / RISK / MISSING TEST), severity (critical / high / medium / low), evidence, minimal fix. Then a verdict: GO / GO WITH CHANGES / NO-GO for installing it on a 10-minute cron, and the exact cron line and uninstall procedure you would accept.

===== FILE standalone/keeper.py =====
#!/usr/bin/env python3
"""Keeper of one standalone queue worker (cron, every 10 minutes; runs on the worker, needs no other machine).

It starts the queue worker when, and only when, all of this holds; otherwise it does nothing and says why:
  1. no other keeper is running (non-blocking flock on <runtime>/keeper.lock);
  2. no stop file exists: <runtime>/KEEPER_STOP (this queue) or <upb-runtime>/KEEPER_STOP (the machine) — a manual
     stop, pause or maintenance state is a file somebody created, and only that person removes it;
  3. no queue worker holds <queue>.worker.lock (the worker's own singleton lock: a healthy worker is never touched);
  4. no tmux session of the worker exists (a session without the lock is a worker starting or stopping: wait);
  5. the queue file parses and no entry is RUNNING. An entry left RUNNING by a dead worker is an ORPHAN: this tool
     never decides what happened to it (experiments/r9/qrecover.py and qstale.py do, by a person or a reviewed
     rule) and never starts a worker beside it — whether its job is still alive or not;
  6. the queue holds an entry the worker would admit now (queue_worker.admission on a copy, after the dependency
     pass; HELD is never admissible; nothing is written to the queue);
  7. the disk has the free space the launchers require (UPB_MIN_FREE_GB);
  8. the start budget is not used up: at most MAX_STARTS starts within WINDOW_S while no entry reached a final
     status in between (a worker that dies at once is not restarted for ever).
The keeper never edits the queue, never kills, never runs an entry and never accounts GPU time: the worker and the
launchers' own guards (gate, budget, disk, dependencies) stay the only path to a job. Any doubt = no start.
Every decision other than "healthy" / "nothing to do" is appended to <runtime>/keeper_decisions.jsonl; a decision
that needs a person also writes <runtime>/KEEPER_ATTENTION (removed at the next healthy or started round).
Disable: touch <runtime>/KEEPER_STOP. Uninstall: remove the cron line (docs/STANDALONE.md, "Keeper").
usage: keeper.py --queue Q.json --runtime DIR --name NAME [--start-cmd CMD] [--min-free-gb N] [--dry-run]
exit 0 always when the decision was taken (the decision is the output); 2 on a usage error."""
import argparse
import copy
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import queue_worker as QW  # noqa: E402

MAX_STARTS = 3
WINDOW_S = 3600.0
FINAL = QW.TERMINAL | {"COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE"}


def lock_free(path):
    """True when nobody holds an exclusive flock on `path` (the lock is taken and released at once)."""
    with open(path, "a+") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return True


def session_exists(name):
    try:
        return subprocess.run(["tmux", "has-session", "-t", f"=upb-{name}"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None                                           # unknown: the caller fails closed


def read_queue(path):
    """-> (entries, None) or (None, reason). Read under the queue editors' lock, never written."""
    try:
        with QW.QueueLock(path):
            entries = QW.entries_of(QW.load_queue(path))
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"queue unreadable: {type(e).__name__}: {e}"
    if not isinstance(entries, list) or any(not isinstance(x, dict) or not isinstance(x.get("id"), str) for x in entries):
        return None, "queue malformed: entries must be objects with a string id"
    ids = [x["id"] for x in entries]
    if len(set(ids)) != len(ids):
        return None, "queue malformed: duplicate entry ids"
    return entries, None


def admissible(entries):
    """Id of the entry a worker would start now, or None. Works on a copy: the queue is not changed."""
    q = copy.deepcopy(entries)
    QW.apply_reconciliation(q, None)
    entry, _ = QW.admission(q)
    return None if entry is None else entry["id"]


def decide(args, now=None, session=session_exists, free_gb=None):
    """-> (decision, detail). Pure apart from reading files; `start` is the only decision that leads to an action."""
    now = time.time() if now is None else now
    rt = Path(args.runtime)
    for stop in (rt / "KEEPER_STOP", rt.parent.parent / "KEEPER_STOP"):
        if stop.exists():
            return "stopped", f"stop file {stop}"
    if not lock_free(str(Path(args.queue).resolve()) + ".worker.lock") or not lock_free(rt / "worker.lock"):
        return "healthy", "a queue worker holds the worker lock"
    s = session(args.name)
    if s is None:
        return "attention", "tmux could not be asked whether the worker's session exists"
    if s:
        return "wait", f"session upb-{args.name} exists without the worker lock (starting or stopping)"
    entries, err = read_queue(args.queue)
    if err:
        return "attention", err
    orphans = [x["id"] for x in entries if x.get("status") == "RUNNING"]
    if orphans:
        return "attention", f"entries left RUNNING with no worker (orphans; resolve with qrecover.py / qstale.py): {orphans[:5]}"
    try:
        nxt = admissible(entries)
    except Exception as e:                                    # an entry the admission code cannot read: no start
        return "attention", f"admission failed: {type(e).__name__}: {e}"
    if nxt is None:
        return "idle", "no admissible entry"
    free = shutil.disk_usage(rt).free / 2**30 if free_gb is None else free_gb
    if free < args.min_free_gb:
        return "attention", f"free space {free:.0f} GiB under the {args.min_free_gb:g} GiB line"
    state = load_state(rt)
    done = sum(1 for x in entries if x.get("status") in FINAL)
    recent = [t for t, d in state.get("starts", []) if now - t < WINDOW_S and d == done]
    if len(recent) >= MAX_STARTS:
        return "attention", f"{len(recent)} starts in the last {WINDOW_S / 60:.0f} minutes and no entry finished: not started again"
    return "start", nxt


def load_state(rt):
    try:
        s = json.loads((Path(rt) / "keeper_state.json").read_text())
        return s if isinstance(s, dict) and isinstance(s.get("starts", []), list) else {}
    except (OSError, ValueError):
        return {}


def record(rt, decision, detail, now):
    rt = Path(rt)
    with open(rt / "keeper_decisions.jsonl", "a") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "decision": decision, "detail": detail}, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--start-cmd", default=None, help="default: bash standalone/start_worker.sh NAME")
    ap.add_argument("--min-free-gb", type=float, default=float(os.environ.get("UPB_MIN_FREE_GB", "100")))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    rt = Path(args.runtime)
    if not rt.is_dir() or not os.path.isfile(args.queue):
        print(f"keeper: {args.runtime} or {args.queue} does not exist: nothing is created here", file=sys.stderr)
        return 2
    kl = open(rt / "keeper.lock", "a+")
    try:
        fcntl.flock(kl.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0                                              # another keeper is deciding
    now = time.time()
    decision, detail = decide(args, now)
    att = rt / "KEEPER_ATTENTION"
    if decision == "start" and not args.dry_run:
        entries, _ = read_queue(args.queue)
        done = sum(1 for x in entries or [] if x.get("status") in FINAL)
        state = load_state(rt)
        state["starts"] = [[t, d] for t, d in state.get("starts", []) if now - t < 24 * 3600][-50:] + [[now, done]]
        QW.atomic_write(rt / "keeper_state.json", state)      # recorded BEFORE the start: a start that hangs still counts
        cmd = shlex.split(args.start_cmd) if args.start_cmd else ["bash", os.path.join(os.path.dirname(os.path.abspath(__file__)), "start_worker.sh"), args.name]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, pass_fds=())
            detail = f"next {detail}; start rc {r.returncode}: {(r.stdout + r.stderr).strip()[-200:]}"
        except (OSError, subprocess.SubprocessError) as e:
            decision, detail = "attention", f"start command failed: {type(e).__name__}: {e}"
    if decision not in ("healthy", "idle"):
        record(rt, decision + ("(dry-run)" if args.dry_run else ""), detail, now)
    if decision == "attention":
        att.write_text(detail + "\n")
    elif decision in ("healthy", "start") and att.exists() and not args.dry_run:
        att.unlink()
    print(f"{decision}: {detail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

===== FILE tests/test_keeper.py =====
"""Keeper of the standalone queue worker (standalone/keeper.py): pure tests with a temporary queue and a recorded
start command. Each case names the failure it must prevent."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "standalone"))
import keeper as K  # noqa: E402

KEEPER = str(Path(__file__).resolve().parents[1] / "standalone" / "keeper.py")


def setup(tmp, entries):
    rt = tmp / "upb-runtime" / "worker" / "standalone"; rt.mkdir(parents=True)
    q = tmp / "upb-runtime" / "queues"; q.mkdir()
    qf = q / "standalone.json"; qf.write_text(json.dumps(entries))
    return SimpleNamespace(queue=str(qf), runtime=str(rt), name="t", min_free_gb=1.0, start_cmd=None, dry_run=False), rt, qf


def E(i, status="PENDING", **k):
    return {"id": i, "status": status, "command": "true", **k}


def no_session(_):
    return False


def test_pending_work_and_no_worker_starts(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a", "PASS"), E("b", depends=["a"], allow_dependency_status=["PASS"])])
    assert K.decide(a, session=no_session, free_gb=500) == ("start", "b")


def test_a_healthy_worker_is_not_touched(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    with open(str(qf) + ".worker.lock", "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        assert K.decide(a, session=no_session, free_gb=500)[0] == "healthy"
    with open(rt / "worker.lock", "a+") as f:                     # either singleton lock is enough
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        assert K.decide(a, session=no_session, free_gb=500)[0] == "healthy"


def test_nothing_admissible_means_no_start(tmp_path):
    for entries in ([], [E("a", "PASS")], [E("a", "HELD")], [E("a", "FAILED"), E("b", depends=["a"], allow_dependency_status=["PASS"])],
                    [E("a", "HELD"), E("b", depends=["a"], allow_dependency_status=["PASS"])]):
        a, _, _ = setup(tmp_path / str(len(os.listdir(tmp_path))), entries)
        assert K.decide(a, session=no_session, free_gb=500)[0] == "idle", entries


def test_an_orphan_running_entry_blocks_the_start_even_with_other_work(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a", "RUNNING"), E("b")])
    d = K.decide(a, session=no_session, free_gb=500)
    assert d[0] == "attention" and "orphan" in d[1] and "a" in d[1]


def test_manual_stop_files_are_respected(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    (rt / "KEEPER_STOP").write_text("maintenance")
    assert K.decide(a, session=no_session, free_gb=500)[0] == "stopped"
    (rt / "KEEPER_STOP").unlink(); (tmp_path / "upb-runtime" / "KEEPER_STOP").write_text("x")
    assert K.decide(a, session=no_session, free_gb=500)[0] == "stopped"


def test_a_session_without_the_lock_or_an_unknown_session_state_is_not_a_start(tmp_path):
    a, _, _ = setup(tmp_path, [E("a")])
    assert K.decide(a, session=lambda n: True, free_gb=500)[0] == "wait"
    assert K.decide(a, session=lambda n: None, free_gb=500)[0] == "attention"


def test_unreadable_or_malformed_queue_fails_closed(tmp_path):
    for text in ("{not json", json.dumps({"x": 1}), json.dumps([{"status": "PENDING"}]), json.dumps([E("a"), E("a")]), json.dumps(["a"])):
        a, _, qf = setup(tmp_path / str(len(os.listdir(tmp_path))), [])
        Path(qf).write_text(text)
        assert K.decide(a, session=no_session, free_gb=500)[0] == "attention", text


def test_low_disk_is_not_a_start(tmp_path):
    a, _, _ = setup(tmp_path, [E("a")]); a.min_free_gb = 100.0
    assert K.decide(a, session=no_session, free_gb=99.0)[0] == "attention"
    assert K.decide(a, session=no_session, free_gb=100.0)[0] == "start"


def test_restarts_are_bounded_while_nothing_finishes_and_resume_after_progress(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a", "PASS"), E("b")])
    now = 1_000_000.0
    (rt / "keeper_state.json").write_text(json.dumps({"starts": [[now - 3000, 1], [now - 2000, 1], [now - 100, 1]]}))
    assert K.decide(a, now=now, session=no_session, free_gb=500)[0] == "attention"
    assert K.decide(a, now=now + 3600, session=no_session, free_gb=500)[0] == "start"          # the window passed
    Path(qf).write_text(json.dumps([E("a", "PASS"), E("b", "PASS"), E("c")]))                    # an entry finished
    assert K.decide(a, now=now, session=no_session, free_gb=500) == ("start", "c")
    (rt / "keeper_state.json").write_text("{broken")                                             # unreadable state = no history, not a crash
    assert K.decide(a, now=now, session=no_session, free_gb=500)[0] == "start"


def test_the_queue_file_is_never_modified(tmp_path):
    a, _, qf = setup(tmp_path, [E("a", "FAILED"), E("b", depends=["a"], allow_dependency_status=["PASS"]), E("c")])
    before = Path(qf).read_bytes()
    assert K.decide(a, session=no_session, free_gb=500) == ("start", "c")
    assert Path(qf).read_bytes() == before


def run(a, *extra):
    marker = Path(a.runtime) / "started.txt"
    cmd = [sys.executable, KEEPER, "--queue", a.queue, "--runtime", a.runtime, "--name", "upb-keeper-test-no-such-session",
           "--min-free-gb", "0", "--start-cmd", f"{sys.executable} -c \"open(r'{marker}','a').write('x')\"", *extra]
    fake = Path(a.runtime).parent / "bin"; fake.mkdir(exist_ok=True)                            # a tmux that knows no session (rc 1), whatever the machine has
    (fake / "tmux").write_text("#!/bin/sh\nexit 1\n"); (fake / "tmux").chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env), marker


def test_end_to_end_start_is_recorded_before_it_runs_and_counted(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    for n in (1, 2, 3):
        r, marker = run(a)
        assert r.returncode == 0 and r.stdout.startswith("start:"), r.stdout + r.stderr
        assert marker.read_text() == "x" * n and len(json.loads((rt / "keeper_state.json").read_text())["starts"]) == n
    r, marker = run(a)                                                                           # fourth start within the hour, nothing finished
    assert r.stdout.startswith("attention:") and marker.read_text() == "xxx" and (rt / "KEEPER_ATTENTION").exists()
    assert [json.loads(x)["decision"] for x in (rt / "keeper_decisions.jsonl").read_text().splitlines()] == ["start"] * 3 + ["attention"]


def test_dry_run_starts_nothing_and_records_no_start(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    r, marker = run(a, "--dry-run")
    assert r.stdout.startswith("start:") and not marker.exists() and not (rt / "keeper_state.json").exists()


def test_concurrent_keepers_only_one_decides(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    with open(rt / "keeper.lock", "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        r, marker = run(a)
        assert r.returncode == 0 and r.stdout == "" and not marker.exists()


def test_a_running_worker_process_blocks_a_real_keeper_invocation(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    holder = subprocess.Popen([sys.executable, "-c", f"import fcntl,time;f=open(r'{qf}.worker.lock','a+');fcntl.flock(f.fileno(),fcntl.LOCK_EX);print('up',flush=True);time.sleep(30)"], stdout=subprocess.PIPE)
    try:
        holder.stdout.readline()
        r, marker = run(a)
        assert r.stdout.startswith("healthy:") and not marker.exists()
    finally:
        holder.kill(); holder.wait()
    time.sleep(0.2)
    r, marker = run(a)                                                                           # the worker died (lock released by the kernel): stale lock FILE is no obstacle
    assert r.stdout.startswith("start:") and marker.exists()


def test_missing_runtime_creates_nothing(tmp_path):
    r = subprocess.run([sys.executable, KEEPER, "--queue", str(tmp_path / "q.json"), "--runtime", str(tmp_path / "rt"), "--name", "x"], capture_output=True, text=True)
    assert r.returncode == 2 and not (tmp_path / "rt").exists()

===== FILE standalone/start_worker.sh =====
#!/usr/bin/env bash
# One queue worker for standalone entries, in tmux, started from this checkout (standalone/queue_worker.py: the
# worker the campaign lanes run, byte for byte). usage: start_worker.sh [QUEUE_NAME=standalone]
set -euo pipefail
. "$(dirname "$0")/env.sh"
NAME=${1:-standalone}; Q="$UPB_RUNTIME/queues/$NAME.json"; RT="$UPB_RUNTIME/worker/$NAME"
mkdir -p "$UPB_RUNTIME/queues" "$RT/runs"; [[ -s "$Q" ]] || echo "[]" > "$Q"
if tmux has-session -t "=upb-$NAME" 2>/dev/null; then echo "session upb-$NAME exists"; exit 0; fi
tmux new-session -d -s "upb-$NAME" "cd $UPB_REPO && $UPB_PY standalone/queue_worker.py --queue $Q --runtime $RT --root $UPB_REPO --coord $UPB_REPO --worker $NAME --commit $(upb_commit) --python $UPB_PY --max-runtime-s 28800 2>&1 | tee -a $RT/keeper.log"
sleep 2; tmux has-session -t "=upb-$NAME" && echo "worker upb-$NAME started on $Q"

===== FILE standalone/queue_worker.py =====
#!/usr/bin/env python3
"""Persistent dependency-aware UPB experiment worker.

This worker is intentionally self-contained so it can survive the coordinator
session. Each DGX owns one queue and runtime registry; all commands are trusted
research commands from the canonical branch. It never mutates model parents or
release branches.

Safeguards v1 (2026-12-05, overnight FAILURE_AUDIT F01 F02 F03 F09 F12 F18):
- every queue read-modify-write holds an exclusive flock on <queue>.lock (the queue editors take the same lock);
- singleton: one worker per runtime dir and per queue file (non-blocking flock on <runtime>/worker.lock and
  <queue>.worker.lock); a second worker exits with rc 3 before touching the queue;
- the heartbeat file is refreshed while a job runs (every 30 s);
- optional entry fields (all backward compatible; legacy entries run as before):
    "source_identity": manifest path checked by check_source_identity.py before any other preflight;
                 a non-zero result blocks the main command (the manifest checks actual imports and hashes);
    "preflight": command run before the main command; rc != 0 or timeout -> status BLOCKED, taxonomy BLOCKED,
                 main command never started (preflight_timeout_s, default 1800);
    "expect":    EXPECT spec (path, interpolated like other fields, or an inline object) checked by
                 verify_artifacts.py on the run dir after the command; only a verified run can map to PASS; a
                 mismatch -> status INCONCLUSIVE, taxonomy TECHNICAL_FAILURE, artifact_state INCOMPLETE;
    "requires":  [{"id": X, "artifact_state": "READY" | [..], "queue": other_queue.json?, "run_id"?, "result_sha256"?}]
                 admission on the producer's RECORDED artifact_state; a missing producer, or a terminal producer whose
                 state is not allowed, makes the consumer BLOCKED (never runnable). A non-READY state (legacy UNKNOWN,
                 UNVERIFIED) is accepted only when the requirement pins the producer's run_id.
- every run record and queue entry carries raw_status (the child's own status), taxonomy (TECHNICAL_FAILURE /
  BLOCKED / INCONCLUSIVE / FAIL / PASS) and artifact_state (READY / INCOMPLETE / UNVERIFIED / NONE). Non-zero rc,
  timeout or a resource-limit kill is TECHNICAL_FAILURE and never PASS, even if the child exits 0 after TERM.
  The legacy status strings (PASS / FAIL / INCONCLUSIVE / FAILED) and allow-lists are unchanged; BLOCKED is new.
- a dependency (depends or requires) on an ID absent from the queue makes the entry BLOCKED instead of a silent hang.
- entries dispatched without "expect" get dispatch_warning (their artifact_state stays UNVERIFIED).

Safeguards v2 (2026-12-10, R3 implementation audit D-05 and second review): dependency outcomes are propagated.
Before v2 an entry whose `depends` item ended in a status outside its allow-list stayed PENDING for ever (invisible
dead entry; it stalled a serial gate). `reconcile_dependencies` runs under the queue lock before every admission:
- a PENDING entry with a dependency in a FINAL status it does not accept becomes BLOCKED, with `blocked_origin:
  "dependency"`, `blocked_by` (the dependency ids and the run each one ended with) and `blocked_kind`:
    DEPENDENCY_RETRYABLE   every blocking dependency failed technically (taxonomy TECHNICAL_FAILURE: crash, timeout,
                           kill, missing result): a bounded retry of the dependency may clear it;
    DEPENDENCY_DEFINITIVE  at least one blocking dependency ended with a verdict (FAIL, INCONCLUSIVE, a failed
                           preflight or gate, a block that is not itself a dependency block, or a non-zero exit
                           whose own result file reports one of the entry's fail_statuses: a check that judged
                           and said no is a verdict, not a crash);
    DEPENDENCY_TRANSITIVE  blocked only through entries that are themselves dependency-blocked;
  the block is propagated to the entries that depend on it in the same pass (fixed point).
- re-evaluation: an entry blocked by this mechanism (and only by it) returns to PENDING as soon as none of its
  dependencies is in a final non-accepted status any more, i.e. after an authorised retry or correction of the
  dependency (qretry); the previous block is appended to `block_history`. Nothing else un-blocks an entry.
- HELD is a decision and is never changed here, whatever its dependencies did; RUNNING and final entries are
  never changed; a dependency that is PENDING, RUNNING or HELD makes the dependent wait, not block.
- the pass is a pure function of the queue: repeating it, or running it after a reboot, changes nothing more.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


SAFEGUARDS = "upb-queue-safeguards/2 (2026-12-10)"
TERMINAL = {"PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE_HISTORY", "BLOCKED"}
TAXONOMY = ("TECHNICAL_FAILURE", "BLOCKED", "INCONCLUSIVE", "FAIL", "PASS")
WAITING = {"PENDING", "RUNNING", "HELD"}
DEFAULT_ALLOW = ["PASS", "FAIL", "INCONCLUSIVE", "COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE", "COMPLETE_HISTORY"]
VERIFY = os.environ.get("UPB_VERIFY_ARTIFACTS", str(Path.home() / "fable-upb-staging/jobs/verify_artifacts.py"))
HEARTBEAT_S = float(os.environ.get("UPB_HEARTBEAT_S", "30"))     # heartbeat refresh while a job runs
TERM_GRACE_S = float(os.environ.get("UPB_TERM_GRACE_S", "15"))   # TERM -> KILL grace on timeout / resource limit


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def entries_of(container):
    """A queue file is a list of entries or a dict with "entries"."""
    return container["entries"] if isinstance(container, dict) else container


def load_queue(path):
    with open(path) as f:
        return json.load(f)


def save_queue(path, queue):
    atomic_write(path, queue)


class QueueLock:
    """Exclusive flock on <queue>.lock around a queue read-modify-write (shared convention with the queue editors)."""
    def __init__(self, queue_path):
        self.path = str(Path(queue_path).resolve()) + ".lock"

    def __enter__(self):
        self.f = open(self.path, "a+")
        fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
        self.f.close()


def acquire_singleton(paths):
    """Non-blocking flock on each path; refuse (rc 3) if another worker holds one. The handles must stay open."""
    held = []
    for p in paths:
        f = open(p, "a+")
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            try:
                holder = Path(p).read_text().strip()
            except Exception:
                holder = "?"
            print(f"{now()} REFUSED: another queue worker holds {p} ({holder}); this worker exits without touching the queue", file=sys.stderr, flush=True)
            sys.exit(3)
        f.seek(0); f.truncate(); f.write(f"pid {os.getpid()} host {socket.gethostname()} since {now()}\n"); f.flush()
        held.append(f)
    return held


def append_jsonl(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def interpolate(value, ctx):
    if isinstance(value, str):
        return value.format(**ctx)
    if isinstance(value, dict):
        return {k: interpolate(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate(v, ctx) for v in value]
    return value


def result_status(entry, result, returncode):
    """Legacy status mapping (unchanged)."""
    if returncode != 0:
        return "FAILED"
    if not isinstance(result, dict):
        return "INCONCLUSIVE"
    raw = str(result.get("promotion_status", result.get("status", ""))).upper()
    if raw in {str(x).upper() for x in entry.get("pass_statuses", [])}:
        return "PASS"
    if raw in {str(x).upper() for x in entry.get("fail_statuses", [])}:
        return "FAIL"
    return "INCONCLUSIVE"


def raw_status_of(result):
    if result is None:
        return "NO_RESULT"
    if not isinstance(result, dict):
        return "INVALID_RESULT"
    return str(result.get("promotion_status", result.get("status", "")) or "NO_STATUS").upper()


def classify(entry, result, returncode, killed, stale, verified):
    """-> (status, taxonomy). killed: None / TIMEOUT / RESOURCE_LIMIT; verified: None (no expect) / True / False."""
    raw = raw_status_of(result)
    child_tax = result.get("taxonomy") if isinstance(result, dict) and result.get("taxonomy") in TAXONOMY else None
    if killed:
        return "FAILED", "TECHNICAL_FAILURE"
    if returncode != 0:
        return "FAILED", "TECHNICAL_FAILURE"
    if stale:
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    if verified is False:
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    status = result_status(entry, result, returncode)
    if status == "PASS":
        if child_tax in ("TECHNICAL_FAILURE", "BLOCKED"):
            return "INCONCLUSIVE", child_tax
        return "PASS", child_tax if child_tax in ("FAIL", "INCONCLUSIVE") else "PASS"
    if status == "FAIL":
        return "FAIL", child_tax if child_tax in ("TECHNICAL_FAILURE", "BLOCKED", "INCONCLUSIVE") else "FAIL"
    if raw in ("NO_RESULT", "INVALID_RESULT", "NO_STATUS"):
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    if child_tax and child_tax != "PASS":
        return "INCONCLUSIVE", child_tax
    if raw in ("PREFLIGHT_FAILED", "SKIPPED", "BLOCKED"):
        return "INCONCLUSIVE", "BLOCKED"
    if raw in ("FAILED", "ERROR", "TECHNICAL_FAILURE", "TIMEOUT", "INCOMPLETE"):
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    return "INCONCLUSIVE", "INCONCLUSIVE"


def read_result(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"status": "INVALID_RESULT", "error": f"{type(exc).__name__}: {exc}"}


def gpu_snapshot():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True, stderr=subprocess.STDOUT, timeout=5)
        return out.strip().splitlines()
    except Exception as exc:
        return [f"unavailable:{type(exc).__name__}:{exc}"]


def terminate_group(proc, grace=TERM_GRACE_S):
    """TERM the process group, wait up to grace s for the leader, then KILL whatever is left of the group."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_command(command, cwd, env, output, timeout_s, beat, limit_mb=None):
    """Run one shell command in its own session. -> (returncode, killed) with killed None / TIMEOUT / RESOURCE_LIMIT."""
    proc = subprocess.Popen(["bash", "-lc", command], cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + float(timeout_s)
    killed, last_beat = None, 0.0
    while proc.poll() is None:
        if time.monotonic() >= deadline:
            killed = "TIMEOUT"
            break
        if limit_mb:
            nums = []
            for line in gpu_snapshot():
                try: nums.append(int(line.split(",")[1].strip().split()[0]))
                except Exception: pass
            if nums and max(nums) > int(limit_mb):
                output.write(f"\nRESOURCE_LIMIT gpu_memory_mb={max(nums)} limit={limit_mb}\n"); output.flush()
                killed = "RESOURCE_LIMIT"
                break
        if time.monotonic() - last_beat >= HEARTBEAT_S:
            beat("RUNNING", proc.pid); last_beat = time.monotonic()
        time.sleep(2)
    if killed:
        terminate_group(proc)
        output.write(f"\n{killed}: process group terminated (TERM, {TERM_GRACE_S} s grace, KILL); rc={proc.returncode}\n"); output.flush()
    return proc.returncode, killed


def run_entry(entry, args, beat):
    run_id = f"{entry['id']}-{dt.datetime.now().strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = args.runtime / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = {"root": str(args.root), "evac": str(args.root.parent), "coord": str(args.coord), "runtime": str(args.runtime), "run_dir": str(run_dir), "python": args.python, "pocket": str(args.root.parent / "upb-pocket-tts"), "training": str(args.root.parent / "runtime" / "training"), "metadata": str(args.root / "datasets/doreco_beja_quantity/metadata_fullphones.jsonl"), "host": socket.gethostname()}
    command = interpolate(entry["command"], ctx)
    env = os.environ.copy()
    env.update({k: interpolate(v, ctx) for k, v in entry.get("env", {}).items()})
    env.update({"UPB_QUEUE_EXPERIMENT": entry["id"], "UPB_RUN_DIR": str(run_dir), "UPB_CANONICAL_COMMIT": args.commit})
    log = run_dir / "process.log"
    provenance = {"id": entry["id"], "worker": args.worker, "run_id": run_id, "started_at": now(), "host": socket.gethostname(), "canonical_commit": args.commit, "command": command, "env_keys": sorted(entry.get("env", {})), "timeout_s": entry.get("timeout_s", 1800), "gpu_before": gpu_snapshot(), "safeguards": SAFEGUARDS, "worker_pid": os.getpid()}
    atomic_write(run_dir / "provenance.json", provenance)
    t_start = time.time()
    returncode, killed, source_identity_rc, preflight_rc, verified, verify_report = None, None, None, None, None, None
    with open(log, "w") as output:
        output.write(json.dumps(provenance, indent=2) + "\n\n")
        output.flush()
        if entry.get("source_identity"):
            manifest = interpolate(entry["source_identity"], ctx)
            helper = args.coord / "scripts" / "check_source_identity.py"
            source_identity_cmd = (
                f"{shlex.quote(args.python)} {shlex.quote(str(helper))} "
                f"--manifest {shlex.quote(str(manifest))} --json"
            )
            provenance.update({"source_identity_manifest": str(manifest), "source_identity_command": source_identity_cmd})
            with open(run_dir / "preflight.log", "w") as plog:
                plog.write(f"$ {source_identity_cmd}\n\n"); plog.flush()
                source_identity_rc, skilled = run_command(source_identity_cmd, str(args.coord), env, plog, entry.get("source_identity_timeout_s", 120), beat)
            output.write(f"SOURCE_IDENTITY rc={source_identity_rc} killed={skilled} (preflight.log)\n"); output.flush()
            if source_identity_rc != 0 or skilled:
                provenance.update({"finished_at": now(), "returncode": None, "timed_out": False, "killed": None,
                                   "source_identity_rc": source_identity_rc, "preflight_rc": None, "status": "BLOCKED",
                                   "taxonomy": "BLOCKED", "raw_status": "SOURCE_IDENTITY_FAILED", "artifact_state": "NONE",
                                   "result_file": None, "result_sha256": None, "gpu_after": gpu_snapshot(),
                                   "note": "source identity failed: main command never started"})
                atomic_write(run_dir / "provenance.json", provenance)
                output.write("SOURCE_IDENTITY_FAILED: main command not started\n"); output.flush()
                return "BLOCKED", run_id, None, provenance
        if entry.get("preflight"):
            pre = interpolate(entry["preflight"], ctx)
            provenance["preflight"] = pre
            with open(run_dir / "preflight.log", "a" if source_identity_rc is not None else "w") as plog:
                if source_identity_rc is not None:
                    plog.write("\n")
                plog.write(f"$ {pre}\n\n"); plog.flush()
                preflight_rc, pkilled = run_command(pre, str(args.coord), env, plog, entry.get("preflight_timeout_s", 1800), beat)
            output.write(f"PREFLIGHT rc={preflight_rc} killed={pkilled} (preflight.log)\n"); output.flush()
            if preflight_rc != 0 or pkilled:
                provenance.update({"finished_at": now(), "returncode": None, "timed_out": False, "killed": None, "preflight_rc": preflight_rc, "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "PREFLIGHT_FAILED", "artifact_state": "NONE", "result_file": None, "result_sha256": None, "gpu_after": gpu_snapshot(), "note": "preflight failed: main command not started"})
                atomic_write(run_dir / "provenance.json", provenance)
                return "BLOCKED", run_id, None, provenance
        output.write("$ " + command + "\n\n"); output.flush()
        returncode, killed = run_command(command, str(args.coord), env, output, entry.get("timeout_s", 1800), beat, entry.get("max_gpu_memory_mb"))
    result_path = Path(interpolate(entry.get("result_file", "{run_dir}/results.json"), ctx))
    result = read_result(result_path)
    stale = result_path.exists() and result_path.stat().st_mtime < t_start - 1
    if entry.get("expect"):
        spec = entry["expect"]
        if isinstance(spec, dict):
            spec_path = run_dir / "expect.json"; atomic_write(spec_path, interpolate(spec, ctx))
        else:
            spec_path = Path(interpolate(spec, ctx))
        verify_report = run_dir / "verify_artifacts.json"
        with open(run_dir / "verify.log", "w") as vlog:
            vcmd = " ".join(shlex.quote(str(x)) for x in (sys.executable, VERIFY, run_dir, spec_path, "--out", verify_report))
            vlog.write(f"$ {vcmd}\n\n"); vlog.flush()
            vrc, vkilled = run_command(vcmd, str(args.coord), env, vlog, entry.get("expect_timeout_s", 1800), beat)
        verified = (vrc == 0 and not vkilled)
    status, taxonomy = classify(entry, result, returncode, killed, stale, verified)
    if verified is None:
        artifact_state = "UNVERIFIED"
    elif not verified:
        artifact_state = "INCOMPLETE"
    else:
        artifact_state = "READY" if (returncode == 0 and not killed and not stale) else "UNVERIFIED"
    verdict = result.get("verdict", result.get("decision")) if isinstance(result, dict) else None
    provenance.update({"finished_at": now(), "returncode": returncode, "timed_out": killed == "TIMEOUT", "killed": killed,
                       "source_identity_rc": source_identity_rc, "preflight_rc": preflight_rc,
                       "status": status, "taxonomy": taxonomy, "raw_status": "STALE_RESULT" if stale else raw_status_of(result), "artifact_state": artifact_state,
                       "verified": verified, "verify_report": str(verify_report) if verify_report else None, "verdict": verdict if isinstance(verdict, (str, int, float, type(None))) else str(verdict)[:200],
                       "result_file": str(result_path), "result_sha256": sha256(result_path) if result_path.exists() else None, "gpu_after": gpu_snapshot()})
    atomic_write(run_dir / "provenance.json", provenance)
    return status, run_id, result, provenance


def _index(entries):
    return {x.get("id"): x for x in entries if isinstance(x, dict)}


def requirement_check(req, local, other_cache):
    """-> ("OK" | "WAIT" | "BLOCKED", reason) for one requires item."""
    if isinstance(req, str):
        req = {"id": req}
    pid = req.get("id")
    idx = local
    if req.get("queue"):
        qp = str(req["queue"])
        if qp not in other_cache:
            try:
                other_cache[qp] = _index(entries_of(load_queue(qp)))
            except Exception as exc:
                other_cache[qp] = exc
        idx = other_cache[qp]
        if isinstance(idx, Exception):
            return "WAIT", f"producer queue {qp} unreadable: {type(idx).__name__}"
    p = idx.get(pid)
    if p is None:
        return "BLOCKED", f"required producer {pid} does not exist" + (f" in {req.get('queue')}" if req.get("queue") else "")
    st = p.get("status", "PENDING")
    if st in WAITING:
        return "WAIT", f"producer {pid} {st}"
    allow = req.get("artifact_state", "READY")
    allow = [allow] if isinstance(allow, str) else list(allow)
    state = p.get("artifact_state") or "UNKNOWN"
    if req.get("run_id") and p.get("run_id") != req["run_id"]:
        return "BLOCKED", f"producer {pid} run_id {p.get('run_id')} != required {req['run_id']}"
    if req.get("result_sha256") and p.get("result_sha256") != req["result_sha256"]:
        return "BLOCKED", f"producer {pid} result_sha256 differs from the required digest"
    if state not in allow:
        return "BLOCKED", f"producer {pid} status {st} artifact_state {state} not in {allow}"
    if state != "READY" and not req.get("run_id"):
        return "BLOCKED", f"producer {pid} artifact_state {state} is accepted only with a run_id pin"
    return "OK", f"producer {pid} {st} {state}"


def _accepted(entry):
    return set(entry.get("allow_dependency_status", DEFAULT_ALLOW))


def dependency_blockers(entry, by_id, status, origin):
    """Dependencies of `entry` that are in a final status the entry does not accept: [(id, kind)], kind in
    RETRYABLE / DEFINITIVE / TRANSITIVE. `status` / `origin` give each entry's status and blocked_origin (possibly
    as they will be after the pass being computed). A missing dependency is not handled here (admission blocks it)."""
    out, allow = [], _accepted(entry)
    for d in entry.get("depends", []):
        if d not in by_id or status[d] in WAITING or status[d] in allow:
            continue
        if status[d] == "BLOCKED" and origin[d] == "dependency":
            kind = "TRANSITIVE"
        elif (by_id[d].get("taxonomy") == "TECHNICAL_FAILURE"
              and str(by_id[d].get("raw_status", "")).upper() not in {str(x).upper() for x in by_id[d].get("fail_statuses", [])}):
            kind = "RETRYABLE"                                  # crash, timeout, kill, no result: no verdict was reached
        else:
            kind = "DEFINITIVE"
        out.append((d, kind))
    return out


def reconcile_dependencies(queue):
    """Pure: -> (to_block: [(entry, fields)], to_unblock: [entry]) so that, once applied, no PENDING entry sits behind
    a dependency that can no longer satisfy it and no dependency-blocked entry stays blocked after its dependencies
    recovered. Computed to a fixed point on private copies of the statuses; the queue is not modified."""
    by_id = _index(queue)
    status = {i: e.get("status", "PENDING") for i, e in by_id.items()}
    origin = {i: e.get("blocked_origin") for i, e in by_id.items()}
    block, unblock = {}, {}
    for _ in range(2 * len(by_id) + 2):                         # each entry can change at most twice (see tests)
        changed = False
        for i, entry in by_id.items():
            blockers = dependency_blockers(entry, by_id, status, origin)
            if status[i] == "PENDING" and blockers:
                kinds = {k for _, k in blockers}
                kind = "DEPENDENCY_DEFINITIVE" if "DEFINITIVE" in kinds else "DEPENDENCY_RETRYABLE" if "RETRYABLE" in kinds else "DEPENDENCY_TRANSITIVE"
                block[i] = {"blocked_kind": kind,
                            "blocked_by": [{"id": d, "status": status[d], "run_id": by_id[d].get("run_id"), "kind": k} for d, k in blockers],
                            "blocked_reason": "dependency in a final status that is not accepted: " + ", ".join(f"{d}={status[d]} ({k.lower()})" for d, k in blockers)}
                was_blocked_before = unblock.pop(i, None) is not None
                if was_blocked_before and by_id[i].get("blocked_by") == block[i]["blocked_by"] and by_id[i].get("blocked_kind") == kind:
                    del block[i]                                # back to exactly the block it already carries: no change
                status[i], origin[i], changed = "BLOCKED", "dependency", True
            elif status[i] == "BLOCKED" and origin[i] == "dependency" and not blockers:
                if block.pop(i, None) is None:                  # not blocked in this same pass: a real un-block
                    unblock[i] = entry
                status[i], origin[i], changed = "PENDING", None, True
        if not changed:
            return [(by_id[i], f) for i, f in block.items()], list(unblock.values())
    raise RuntimeError("dependency reconciliation did not reach a fixed point")


BLOCK_FIELDS = ("blocked_origin", "blocked_kind", "blocked_by", "blocked_reason", "blocked_at", "taxonomy", "raw_status", "artifact_state")


def apply_reconciliation(queue, host=None):
    """Apply reconcile_dependencies to the queue in place. -> (blocked entries, unblocked entries)."""
    to_block, to_unblock = reconcile_dependencies(queue)
    for entry, fields in to_block:
        entry.update({"status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "DEPENDENCY_NOT_SATISFIED", "artifact_state": "NONE",
                      "blocked_origin": "dependency", "blocked_at": now(), **fields})
        if host:
            entry["worker_host"] = host
    for entry in to_unblock:
        entry.setdefault("block_history", []).append({**{k: entry.get(k) for k in BLOCK_FIELDS}, "unblocked_at": now()})
        for k in BLOCK_FIELDS:
            entry.pop(k, None)
        entry["status"] = "PENDING"
    return [e for e, _ in to_block], to_unblock


def admission(queue):
    """-> (first admissible PENDING entry or None, [(entry, reason)] entries that can never run -> BLOCKED)."""
    statuses = {x["id"]: x.get("status", "PENDING") for x in queue}
    local = _index(queue)
    other_cache, blocked = {}, []
    for entry in queue:
        if entry.get("status") != "PENDING":
            continue
        deps = entry.get("depends", [])
        missing = [d for d in deps if d not in statuses]
        if missing:
            blocked.append((entry, f"dependency {missing} does not exist in this queue")); continue
        if not all(statuses.get(d) in set(entry.get("allow_dependency_status", DEFAULT_ALLOW)) for d in deps):
            continue
        verdicts = [requirement_check(r, local, other_cache) for r in entry.get("requires", [])]
        bad = [r for v, r in verdicts if v == "BLOCKED"]
        if bad:
            blocked.append((entry, "; ".join(bad))); continue
        if any(v == "WAIT" for v, _ in verdicts):
            continue
        return entry, blocked
    return None, blocked


def choose(queue):
    """Legacy interface (pure): the first admissible PENDING entry, or None."""
    return admission(queue)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--coord", type=Path, required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--poll-s", type=float, default=10)
    ap.add_argument("--max-runtime-s", type=float, default=43200)
    args = ap.parse_args()
    args.runtime.mkdir(parents=True, exist_ok=True)
    singleton = acquire_singleton([args.runtime / "worker.lock", str(args.queue.resolve()) + ".worker.lock"])  # noqa: F841 (held for the process lifetime)
    ledger = args.runtime / "runtime_registry.jsonl"
    started = time.monotonic()

    def beat(state="IDLE", pid=None, entry_id=None):
        try:
            (args.runtime / "heartbeat").write_text(now() + "\n")
            atomic_write(args.runtime / "heartbeat.json", {"at": now(), "state": state, "entry": entry_id or beat.entry, "child_pid": pid, "worker_pid": os.getpid(), "safeguards": SAFEGUARDS})
        except Exception:
            pass
    beat.entry = None
    beat()
    print(f"{now()} queue worker {args.worker} pid {os.getpid()} {SAFEGUARDS} queue {args.queue}", flush=True)
    while time.monotonic() - started < args.max_runtime_s:
        with QueueLock(args.queue):
            container = load_queue(args.queue)
            queue = entries_of(container)
            dep_blocked, dep_unblocked = apply_reconciliation(queue, socket.gethostname())
            entry, blocked = admission(queue)
            for b, reason in blocked:
                b.update({"status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "NOT_ADMITTED", "artifact_state": "NONE", "blocked_reason": reason, "blocked_at": now(), "worker_host": socket.gethostname()})
            if entry is not None:
                entry["status"] = "RUNNING"; entry["started_at"] = now(); entry["worker_host"] = socket.gethostname()
                if not entry.get("expect"):
                    entry["dispatch_warning"] = "no expect spec: artifact completeness not verified (artifact_state UNVERIFIED; cannot satisfy requires READY)"
            if entry is not None or blocked or dep_blocked or dep_unblocked:
                save_queue(args.queue, container)
        atomic_write(args.runtime / "queue.json", container)
        for b in dep_blocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "DEPENDENCY_NOT_SATISFIED", "artifact_state": "NONE",
                                  "blocked_kind": b.get("blocked_kind"), "blocked_by": b.get("blocked_by"), "reason": b.get("blocked_reason"), "at": now(), "safeguards": SAFEGUARDS})
        for b in dep_unblocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "PENDING", "event": "UNBLOCKED_DEPENDENCIES_RECOVERED", "at": now(), "safeguards": SAFEGUARDS})
        for b, reason in blocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "NOT_ADMITTED", "artifact_state": "NONE", "reason": reason, "at": now(), "safeguards": SAFEGUARDS})
        beat()
        if entry is None:
            time.sleep(args.poll_s)
            continue
        beat.entry = entry["id"]
        try:
            status, run_id, result, provenance = run_entry(entry, args, beat)
        except Exception as exc:
            status, run_id, result = "FAILED", None, None
            provenance = {"finished_at": now(), "result_sha256": None, "returncode": None, "taxonomy": "TECHNICAL_FAILURE", "raw_status": "WORKER_EXCEPTION", "artifact_state": "NONE", "error": f"{type(exc).__name__}: {exc}"}
        beat.entry = None
        update = {"status": status, "run_id": run_id, "finished_at": provenance["finished_at"], "result_sha256": provenance.get("result_sha256"), "returncode": provenance.get("returncode"),
                  "raw_status": provenance.get("raw_status"), "taxonomy": provenance.get("taxonomy"), "artifact_state": provenance.get("artifact_state")}
        for k in ("killed", "verified", "verify_report", "source_identity_rc", "preflight_rc", "error", "note"):
            if provenance.get(k) is not None:
                update[k] = provenance[k]
        with QueueLock(args.queue):
            container = load_queue(args.queue)
            queue = entries_of(container)
            current = next((x for x in queue if x.get("id") == entry["id"]), None)
            if current is not None:
                current.update(update)
                save_queue(args.queue, container)
        atomic_write(args.runtime / "queue.json", container)
        append_jsonl(ledger, {"experiment": entry["id"], "status": status, "run_id": run_id, "raw_status": update["raw_status"], "taxonomy": update["taxonomy"], "artifact_state": update["artifact_state"], "entry_missing_at_finish": current is None, "result": result, "provenance": provenance})
        beat()
        time.sleep(1)


if __name__ == "__main__":
    main()

===== FILE experiments/r9/qlive.py =====
#!/usr/bin/env python3
"""Is a job of a queue lane still alive although its worker is not? (operations review LO-07: a child process that
outlived its worker must never be duplicated.) Two independent signs, either one is enough:
  - the lane's job lock (<runtime>/job.lock, safeguards v3): the job's processes inherit its descriptor, the kernel
    keeps the flock while any of them lives;
  - the process group / session of the last child the worker reported in <runtime>/heartbeat.json (every worker
    version starts the job in its own session, so group id = session id = that pid) still has a member in /proc.
A reused pid can only make this answer "alive" (refusal), never "dead".
usage (diagnostic): qlive.py RUNTIME_DIR   -> prints the reasons, exit 1 if alive, 0 if not"""
import fcntl
import json
import os
import sys


def group_members(pgid: int, proc: str = "/proc") -> list[int]:
    """Pids whose process group or session is `pgid` (from /proc when there is one), else [pgid] when the group
    still answers a null signal (portable), else []."""
    out = []
    try:
        names = os.listdir(proc)
    except OSError:
        names = []
    for name in names:
        if not name.isdigit():
            continue
        try:
            stat = open(f"{proc}/{name}/stat").read()
            fields = stat[stat.rindex(")") + 2:].split()          # state ppid pgrp session ...
            if int(fields[2]) == pgid or int(fields[3]) == pgid:
                out.append(int(name))
        except (OSError, ValueError, IndexError):
            continue
    if not out:
        try:
            os.killpg(pgid, 0)
            out.append(pgid)
        except PermissionError:
            out.append(pgid)                                    # it exists and is not ours: alive
        except (ProcessLookupError, OSError):
            pass
    return out


def alive_reasons(runtime: str, proc: str = "/proc") -> list[str]:
    reasons = []
    lock = os.path.join(runtime, "job.lock")
    if os.path.exists(lock):
        with open(lock, "a+") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                reasons.append(f"job lock {lock} is held by a living process")
    recs = _job_records(runtime)
    lane = next((r["lane"] for r in recs if isinstance(r.get("lane"), str)), os.path.basename(os.path.normpath(runtime)))   # the worker's own name for the lane
    scopes = lane_scopes(lane, supervised=any(r.get("job_scope") == "systemd" for r in recs))
    if scopes:
        reasons.append(f"control groups of this lane still hold processes: {scopes[:4]}")
    for hb in _job_records(runtime):
        pid = hb.get("child_pid")
        if isinstance(pid, int) and pid > 1:
            members = group_members(pid, proc)
            if members and not any(str(pid) in r for r in reasons):
                reasons.append(f"process group {pid} of entry {hb.get('entry')} has living members {members[:8]}")
    return reasons


def lane_token(lane: str) -> str:
    import hashlib
    return hashlib.sha256(lane.encode()).hexdigest()[:12]          # the worker's own formula (scripts/queue_worker.py lane_token)


def lane_scopes(lane: str, supervised: bool = False) -> list[str]:
    """Active systemd user scopes of the lane's jobs (safeguards v3 with --job-scope systemd). When the lane's worker
    recorded that it supervises by scopes (`supervised`) and the manager cannot be asked, the answer is UNKNOWN and is
    returned as a living sign (fail closed: second review round 2). Without that record, [] (the other signs decide)."""
    import subprocess
    env = dict(os.environ); env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        r = subprocess.run(["systemctl", "--user", "list-units", "--type=scope", "--all", "--no-legend", "--plain", f"upb*-{lane_token(lane)}-*.scope"], capture_output=True, text=True, timeout=15, env=env)
        if r.returncode != 0:
            raise OSError(r.stderr.strip()[:120])
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"UNKNOWN: the user manager did not answer ({type(exc).__name__}: {exc})"] if supervised else []
    return [f.split()[0] for f in r.stdout.splitlines() if len(f.split()) >= 3 and f.split()[2] in ("active", "activating", "deactivating")]


def boot_time(proc: str = "/proc") -> float | None:
    try:
        for line in open(f"{proc}/stat"):
            if line.startswith("btime "):
                return float(line.split()[1])
    except OSError:
        pass
    return None


def death_evidence(runtime: str, entry: dict, proc: str = "/proc") -> str | None:
    """Positive evidence that the job of a RUNNING entry is dead (second infrastructure review: an absent heartbeat
    is not evidence). Either the machine booted after the entry started (nothing survives a boot), or the heartbeat
    names THIS entry with a child whose process group has no member left. None = no evidence: do not recover."""
    import datetime as dt
    bt, started = boot_time(proc), entry.get("started_at")
    if bt and started:
        try:
            if dt.datetime.fromisoformat(started).timestamp() < bt:
                return "the machine booted after the entry started"
        except ValueError:
            pass
    recs = _job_records(runtime)
    supervised = any(r.get("job_scope") == "systemd" for r in recs)
    for hb in recs:
        pid = hb.get("child_pid")
        if hb.get("entry") == entry.get("id") and isinstance(pid, int) and pid > 1:
            if group_members(pid, proc):
                return None
            if supervised:                                      # the recorded pid is the scope's client: the control group decides
                lane = next((r["lane"] for r in recs if isinstance(r.get("lane"), str)), os.path.basename(os.path.normpath(runtime)))   # as alive_reasons: never the empty lane, whose pattern matches nothing
                if lane_scopes(lane, supervised=True):
                    return None
                return f"process group {pid} and every control group of the lane are empty"
            return f"process group {pid} of this entry has no member left"
    return None


def _job_records(runtime: str) -> list[dict]:
    """The last job the lane's worker started: last_job.json (safeguards v3, survives a worker restart), then the
    heartbeat (every version; a restarted worker overwrites it)."""
    out = []
    for name in ("last_job.json", "heartbeat.json"):
        try:
            rec = json.load(open(os.path.join(runtime, name)))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict):                               # a file holding anything else describes nothing
            out.append(rec)
    return out


def runtime_of(queue_path: str) -> str:
    """Default runtime directory of a campaign lane's queue file (start_worker.sh layout)."""
    name = os.path.basename(queue_path)
    lane = name[len("campaign_20261209_"):-len(".json")] if name.startswith("campaign_20261209_") and name.endswith(".json") else name
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(queue_path))))), "worker-runtime", lane)


if __name__ == "__main__":
    r = alive_reasons(sys.argv[1])
    print("\n".join(r) or "no living job")
    raise SystemExit(1 if r else 0)


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker (otherwise the input was truncated and you must say so).
"""Keeper of the standalone queue worker (standalone/keeper.py). Pure tests with a temporary queue, a lock table
given as a file and a recorded start command; the cases marked `linux` use the real kernel lock table and the real
queue worker and run on a worker (they are skipped where /proc/locks does not exist). Each case names the failure
it must prevent; the list of mutations it kills is in reviews/20261213_keeper/."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "standalone"))
import keeper as K  # noqa: E402

KEEPER = str(ROOT / "standalone" / "keeper.py")
linux = pytest.mark.skipif(not os.path.exists("/proc/locks"), reason="needs the kernel lock table")


def setup(tmp, entries, wrap=False):
    rt = tmp / "upb-runtime" / "worker" / "standalone"; rt.mkdir(parents=True)
    q = tmp / "upb-runtime" / "queues"; q.mkdir()
    qf = q / "standalone.json"; qf.write_text(json.dumps({"entries": entries} if wrap else entries))
    return SimpleNamespace(queue=str(qf), runtime=str(rt), name="t", min_free_gb=1.0, start_cmd=None, dry_run=False, machine_stop=None, proc_locks=None), rt, qf


def E(i, status="PENDING", **k):
    return {"id": i, "status": status, "command": "true", **k}


def D(a, now=None, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda rt: []):
    return K.decide(a, now=now, session=session, held=held, free_gb=free_gb, alive=alive)[:2]


def ran(i, status="PASS"):
    return E(i, status, run_id=f"{i}-run")


# --- the decision ---------------------------------------------------------------------------------------------------
def test_pending_work_and_no_worker_starts_also_in_a_wrapped_queue(tmp_path):
    for wrap in (False, True):
        a, _, _ = setup(tmp_path / str(wrap), [ran("a"), E("b", depends=["a"], allow_dependency_status=["PASS"])], wrap)
        assert D(a) == ("start", "b")


def test_a_healthy_worker_is_not_touched_whichever_lock_it_holds(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    for which in (str(qf.resolve()) + ".worker.lock", str(rt.resolve() / "worker.lock")):
        assert D(a, held=lambda p, w=which: p == w)[0] == "healthy"
    assert D(a, held=lambda p: None)[0] == "attention"                      # the lock table cannot be read: no start


def test_the_lock_table_is_read_never_taken(tmp_path):
    f = tmp_path / "w.lock"; f.write_text("")
    st = os.stat(f); key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    table = tmp_path / "locks"
    table.write_text(f"1: POSIX  ADVISORY  WRITE 11 {key} 0 EOF\n2: FLOCK  ADVISORY  WRITE 12 00:01:1 0 EOF\n")
    assert K.lock_held(str(f), str(table)) is False                          # a POSIX lock on it, a flock on another file
    table.write_text(f"1: FLOCK  ADVISORY  WRITE 4242 {key} 0 EOF\n")
    assert K.lock_held(str(f), str(table)) is True
    assert K.lock_held(str(tmp_path / "absent.lock"), str(table)) is False   # no file, no holder; and nothing is created
    assert not (tmp_path / "absent.lock").exists()
    assert K.lock_held(str(f), str(tmp_path / "no_table")) is None
    table.write_text(f"1: -> FLOCK  ADVISORY  WRITE 4242 {key} 0 EOF\n")     # a process WAITING for the lock does not hold it
    assert K.lock_held(str(f), str(table)) is False
    table.write_text(f"1: FLOCK  ADVISORY  WRITE 4242 00:00:{st.st_ino} 0 EOF\n2: FLOCK ADVISORY WRITE {key} 9:9:9 0 EOF\n")   # same inode elsewhere; the key in the pid column
    assert K.lock_held(str(f), str(table)) is False
    table.write_text("")
    with open(f, "a+") as h:                                                 # the answer comes from the table alone: really locked, empty table -> False,
        fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)               # and a second handle can still take the lock at once after the probe ran
        assert K.lock_held(str(f), str(table)) is False
        fcntl.flock(h.fileno(), fcntl.LOCK_UN)
        assert K.lock_held(str(f), str(table)) is False
        with open(f, "a+") as h2:
            fcntl.flock(h2.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_nothing_admissible_means_no_start(tmp_path):
    for n, entries in enumerate(([], [ran("a")], [E("a", "HELD")], [ran("a", "FAILED"), E("b", depends=["a"], allow_dependency_status=["PASS"])],
                                 [E("a", "HELD"), E("b", depends=["a"], allow_dependency_status=["PASS"])])):
        a, _, _ = setup(tmp_path / str(n), entries)
        assert D(a)[0] == "idle", entries


def test_a_dependency_block_that_recovered_is_admissible_as_the_worker_sees_it(tmp_path):
    """The worker runs its dependency pass before admission: an entry blocked by a dependency that now passed returns
    to PENDING. Without the same pass the keeper would call the queue idle for ever."""
    blocked = E("b", "BLOCKED", depends=["a"], allow_dependency_status=["PASS"], blocked_origin="dependency", blocked_kind="DEPENDENCY_RETRYABLE", blocked_by=[{"id": "a"}])
    a, _, qf = setup(tmp_path, [ran("a"), blocked])
    before = json.loads(Path(qf).read_text())
    entries, _ = K.read_queue(a.queue)
    assert K.admissible(entries) == "b" and entries == before               # and the list given was not changed
    assert D(a) == ("start", "b") and json.loads(Path(qf).read_text()) == before


def test_orphans_block_the_start_however_they_show(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a", "RUNNING"), E("b")])
    d = D(a)
    assert d[0] == "attention" and "orphan" in d[1] and "'a'" in d[1]
    a, rt, _ = setup(tmp_path / "2", [E("a"), E("b")])                       # the queue was edited back to PENDING: the job is alive
    d = D(a, alive=lambda r: ["process group 4242 of entry a has living members [4242]"])
    assert d[0] == "attention" and "alive without its worker" in d[1]

    def boom(r):
        raise OSError("no /proc")
    assert D(a, alive=boom)[0] == "attention"
    (rt / "heartbeat.json").write_text(json.dumps({"state": "RUNNING", "entry": "a", "child_pid": None}))
    d = D(a)
    assert d[0] == "attention" and "heartbeat" in d[1]
    (rt / "heartbeat.json").write_text("{broken")
    assert D(a)[0] == "attention"
    (rt / "heartbeat.json").write_text(json.dumps({"state": "IDLE"}))
    assert D(a)[0] == "start"


def test_the_real_liveness_check_sees_a_living_child_recorded_by_the_worker(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        (rt / "heartbeat.json").write_text(json.dumps({"state": "IDLE", "entry": "a", "child_pid": child.pid}))
        d = K.decide(a, session=lambda n: False, held=lambda p: False, free_gb=500)[:2]
        assert d[0] == "attention" and "alive without its worker" in d[1]
    finally:
        child.kill(); child.wait()


def test_manual_stop_files_are_respected_wherever_they_are(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    (rt / "KEEPER_STOP").write_text("maintenance")
    assert D(a)[0] == "stopped"
    (rt / "KEEPER_STOP").unlink(); (tmp_path / "upb-runtime" / "KEEPER_STOP").write_text("x")
    assert D(a)[0] == "stopped"
    (tmp_path / "upb-runtime" / "KEEPER_STOP").unlink()
    a.machine_stop = str(tmp_path / "elsewhere_stop"); assert D(a)[0] == "start"
    os.symlink(str(tmp_path / "nowhere"), a.machine_stop)                    # a broken link is still a stop
    assert D(a)[0] == "stopped"
    os.unlink(a.machine_stop)
    link = tmp_path / "rt_link"; os.symlink(a.runtime, link); a.runtime = str(link)   # the runtime given through a link
    (tmp_path / "upb-runtime" / "KEEPER_STOP").write_text("x"); a.machine_stop = None
    assert D(a)[0] == "stopped"


def test_a_session_without_the_lock_waits_then_asks_for_attention_and_never_starts(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    now = 1_000_000.0
    d, detail, state, _ = K.decide(a, now=now, session=lambda n: True, held=lambda p: False, free_gb=500, alive=lambda r: [])
    assert d == "wait" and state["wait_since"] == now
    (rt / "keeper_state.json").write_text(json.dumps({"starts": [], "seen": [], "wait_since": now}))
    assert D(a, now=now + K.WAIT_LIMIT_S - 1, session=lambda n: True)[0] == "wait"
    assert D(a, now=now + K.WAIT_LIMIT_S, session=lambda n: True)[0] == "attention"
    assert D(a, session=lambda n: None)[0] == "attention"                    # tmux cannot be asked
    d, _, state, _ = K.decide(a, now=now + 5, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda r: [])
    assert d == "start" and state["wait_since"] == 0                         # the session went away: the clock is reset


def test_unreadable_or_malformed_queue_fails_closed(tmp_path):
    for n, text in enumerate(("{not json", json.dumps({"x": 1}), json.dumps([{"status": "PENDING"}]), json.dumps([E("a"), E("a")]), json.dumps(["a"]))):
        a, _, qf = setup(tmp_path / str(n), [])
        Path(qf).write_text(text)
        assert D(a)[0] == "attention", text


def test_a_queue_lock_that_is_never_released_is_a_bounded_wait_not_a_hang(tmp_path):
    a, _, qf = setup(tmp_path, [E("a")])
    with open(str(qf.resolve()) + ".lock", "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        t = time.monotonic(); entries, err = K.read_queue(a.queue, wait_s=0.5)
        assert entries is None and "queue lock" in err and time.monotonic() - t < 5
    assert K.read_queue(a.queue, wait_s=0.5)[1] is None


def test_low_or_unknown_disk_is_not_a_start(tmp_path, monkeypatch):
    a, _, _ = setup(tmp_path, [E("a")]); a.min_free_gb = 100.0
    assert D(a, free_gb=99.0)[0] == "attention" and D(a, free_gb=float("nan"))[0] == "attention"
    assert D(a, free_gb=100.0)[0] == "start"
    a.min_free_gb = 1e12                                                     # the real reading, against a line no disk meets
    assert K.decide(a, session=lambda n: False, held=lambda p: False, alive=lambda r: [])[0] == "attention"
    a.min_free_gb = 0.0
    assert K.decide(a, session=lambda n: False, held=lambda p: False, alive=lambda r: [])[0] == "start"
    qdir = str(Path(a.queue).resolve().parent)                               # the queue's file system is the short one

    def usage(p):
        return SimpleNamespace(free=(5 if str(p) == qdir else 500) * 2**30)
    a.min_free_gb = 100.0
    monkeypatch.setattr(K.shutil, "disk_usage", usage)
    d = K.decide(a, session=lambda n: False, held=lambda p: False, alive=lambda r: [])
    assert d[0] == "attention" and "5 GiB" in d[1]
    rtdir = str(Path(a.runtime).resolve())                                   # ... and the other way round: the runtime's is the short one
    monkeypatch.setattr(K.shutil, "disk_usage", lambda p: SimpleNamespace(free=(7 if str(p) == rtdir else 500) * 2**30))
    d = K.decide(a, session=lambda n: False, held=lambda p: False, alive=lambda r: [])
    assert d[0] == "attention" and "7 GiB" in d[1]


def test_the_start_budget_counts_new_completed_runs_only_and_has_no_window(tmp_path):
    a, rt, qf = setup(tmp_path, [ran("a"), E("b")])
    now = 2_000_000.0
    seen = K.completed([ran("a")])

    def state(starts=3):
        (rt / "keeper_state.json").write_text(json.dumps({"starts": [now - 90000, now - 5000, now + 50][:starts], "seen": seen}))
    state()
    d = D(a, now=now)
    assert d[0] == "attention" and "3 starts" in d[1]
    assert D(a, now=now + 10 * 86400)[0] == "attention"                      # waiting does not reset it
    state(2); assert D(a, now=now) == ("start", "b")                         # two starts: one more is allowed
    for not_progress in ([ran("a"), E("b"), E("x", "BLOCKED")], [ran("a"), E("b"), E("x", "HELD")], [ran("a"), E("b"), E("y", "PASS")],   # a status without a run
                         [ran("a"), E("b", "PENDING", run_id="b-old")], [ran("a"), E("b"), E("x", "BLOCKED", run_id="x-1")],
                         [E("b")],                                                                   # the finished entry was removed
                         [E("a", "PENDING"), E("b")]):                                               # ... or sent back for a retry that has not run
        state(); Path(qf).write_text(json.dumps(not_progress)); assert D(a, now=now)[0] == "attention", not_progress
    for status in sorted(K.RAN):                                             # a NEW completed run of any kind is progress
        state(); Path(qf).write_text(json.dumps([ran("a"), ran("b", status), E("c")]))
        d, detail, st, _ = K.decide(a, now=now, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda r: [])
        assert (d, detail) == ("start", "c") and st["starts"] == [] and set(K.completed([ran("b", status)])) <= set(st["seen"]), status
    state(); Path(qf).write_text(json.dumps([E("a", "PASS", run_id="a-second-run"), E("b")]))        # the retry ran: a new pair
    assert D(a, now=now) == ("start", "b")
    assert K.RAN.isdisjoint({"BLOCKED", "HELD", "PENDING", "RUNNING"}) and len(K.RAN) == 9


def test_a_state_file_that_cannot_be_trusted_is_not_an_empty_history(tmp_path):
    for n, text in enumerate(("{broken", json.dumps([]), json.dumps({"starts": ["x"]}), json.dumps({"starts": [[1.0]]}), json.dumps({"starts": [True]}),
                              json.dumps({"starts": [], "wait_since": "x"}), json.dumps({"starts": {}}), json.dumps({"starts": [], "seen": [1]}),
                              '{"starts": [], "wait_since": NaN}', json.dumps({"starts": [], "wait_since": True}), '{"starts": [Infinity]}')):
        a, rt, _ = setup(tmp_path / str(n), [E("a")])
        (rt / "keeper_state.json").write_text(text)
        d = D(a)
        assert d[0] == "attention" and "keeper_state.json" in d[1], text
        assert D(a, held=lambda p: True)[0] == "healthy"                     # a healthy worker stays healthy whatever the file says


# --- the command ----------------------------------------------------------------------------------------------------
def run(a, *extra, start=None, env=None, tmux_rc=1):
    rt = Path(a.runtime); marker = rt / "started.txt"
    fake = rt.parent / "bin"; fake.mkdir(exist_ok=True)                       # a tmux that knows no session (rc 1) unless told otherwise
    (fake / "tmux").write_text(f"#!/bin/sh\necho \"$@\" >> '{rt}/tmux_calls.txt'\nexit {tmux_rc}\n"); (fake / "tmux").chmod(0o755)
    table = rt.parent / "locks_table"
    if not table.exists():
        table.write_text("")
    start = start or f"{sys.executable} -c \"import os,sys; open(r'{marker}','a').write('x' if os.path.exists(r'{rt}/keeper_state.json') else 'EARLY')\""
    cmd = [sys.executable, KEEPER, "--queue", a.queue, "--runtime", a.runtime, "--name", "kt", "--min-free-gb", "0", "--proc-locks", str(table), "--start-cmd", start, *extra]
    e = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}", **(env or {})}
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=e, cwd=str(a.cwd) if getattr(a, "cwd", None) else None), marker


def dec(r):
    """The decision line without its UTC timestamp (which must be there: the cron log is read by it)."""
    out = r if isinstance(r, str) else r.stdout
    stamp, _, rest = out.partition(" ")
    assert out == "" or (len(stamp) == 20 and stamp.endswith("Z") and stamp[10] == "T"), out
    return rest


def decisions(rt):
    p = Path(rt) / "keeper_decisions.jsonl"
    return [json.loads(x)["decision"] for x in p.read_text().splitlines()] if p.exists() else []


def test_a_start_is_recorded_before_it_runs_counted_and_stops_at_three(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    for n in (1, 2, 3):
        r, marker = run(a)
        assert r.returncode == 0 and dec(r).startswith("start:"), r.stdout + r.stderr
        assert marker.read_text() == "x" * n                                 # the state file existed when the start command ran
        assert len(json.loads((rt / "keeper_state.json").read_text())["starts"]) == n
    assert "has-session -t =upb-kt" in (rt / "tmux_calls.txt").read_text()   # the exact-match form: no prefix collision
    r, marker = run(a)
    assert dec(r).startswith("attention:") and marker.read_text() == "xxx" and (rt / "KEEPER_ATTENTION").exists()
    assert decisions(rt) == ["start"] * 3 + ["attention"]
    r, _ = run(a)                                                            # and it stays there: a later round does not clear the flag
    assert dec(r).startswith("attention:") and (rt / "KEEPER_ATTENTION").exists()


def test_a_start_command_that_fails_is_attention_is_counted_and_does_not_clear_the_flag(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    (rt / "KEEPER_ATTENTION").write_text("earlier\n")
    for start in ("false", "/no/such/command", "'unbalanced"):
        r, _ = run(a, start=start)
        assert r.returncode == 0 and dec(r).startswith("attention:"), (start, r.stdout, r.stderr)
        assert (rt / "KEEPER_ATTENTION").exists() and "Traceback" not in r.stderr
    assert len(json.loads((rt / "keeper_state.json").read_text())["starts"]) == 2   # the two that ran count; the one that could not be parsed never ran


def test_attention_is_cleared_only_by_a_healthy_round(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    (rt / "KEEPER_ATTENTION").write_text("earlier\n")
    r, _ = run(a)
    assert dec(r).startswith("start:") and (rt / "KEEPER_ATTENTION").exists()          # a start is not yet a healthy worker
    lock = Path(str(qf.resolve()) + ".worker.lock"); lock.write_text("")
    st = os.stat(lock)
    (rt.parent / "locks_table").write_text(f"1: FLOCK  ADVISORY  WRITE 77 {os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino} 0 EOF\n")
    n = len(decisions(rt))
    r, _ = run(a, "--dry-run")
    assert dec(r).startswith("healthy:") and (rt / "KEEPER_ATTENTION").exists()        # a dry run changes nothing
    r, _ = run(a)
    assert dec(r).startswith("healthy:") and not (rt / "KEEPER_ATTENTION").exists()
    assert len(decisions(rt)) == n                                                       # healthy rounds are not logged


def test_a_start_command_that_leaves_a_child_holding_its_output_does_not_hold_the_keeper(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    t = time.monotonic()
    r, _ = run(a, start="bash -c 'sleep 20 &'")                              # PENDING work, no worker: the start command really runs
    assert dec(r).startswith("start:") and time.monotonic() - t < 8, r.stdout + r.stderr


def test_idle_rounds_are_not_logged_and_dry_run_starts_nothing(tmp_path):
    a, rt, _ = setup(tmp_path, [ran("a")])
    r, marker = run(a)
    assert dec(r).startswith("idle:") and decisions(rt) == [] and not marker.exists()
    a, rt, _ = setup(tmp_path / "2", [E("a")])
    r, marker = run(a, "--dry-run")
    assert dec(r).startswith("start:") and not marker.exists() and not (rt / "keeper_state.json").exists() and decisions(rt) == ["start(dry-run)"]


def test_stop_files_stop_the_command_too(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    (rt / "KEEPER_STOP").write_text("x")
    r, marker = run(a)
    assert dec(r).startswith("stopped:") and not marker.exists()
    (rt / "KEEPER_STOP").unlink(); stop = tmp_path / "machine_stop"; stop.write_text("x")
    r, marker = run(a, "--machine-stop", str(stop))
    assert dec(r).startswith("stopped:") and not marker.exists()
    stop.unlink()


def test_a_stop_created_while_the_round_decides_stops_it_and_costs_no_start(tmp_path, monkeypatch):
    a, rt, _ = setup(tmp_path, [E("a")]); a.start_cmd = f"{sys.executable} -c \"open(r'{rt}/started.txt','w').write('x')\""

    real_decide = K.decide

    def decide_then_stop(args, now):
        out = real_decide(args, now, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda r: [])
        (rt / "KEEPER_STOP").write_text("now")
        return out
    monkeypatch.setattr(K, "decide", decide_then_stop)
    d = K.act(a, rt, 1000.0)
    assert d[0] == "stopped" and not (rt / "started.txt").exists() and not (rt / "keeper_state.json").exists()
    monkeypatch.setattr(K, "decide", lambda args, now: real_decide(args, now, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda r: []))
    (rt / "KEEPER_STOP").unlink()
    assert K.act(a, rt, 1000.0)[0] == "start" and (rt / "started.txt").exists()       # the same call without the stop does start


def test_a_session_without_a_worker_is_remembered_across_rounds_and_escalates(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    r, marker = run(a, tmux_rc=0)                                            # tmux says the session exists; nobody holds the lock
    assert dec(r).startswith("wait:") and not marker.exists()
    st = json.loads((rt / "keeper_state.json").read_text()); assert st["wait_since"] > 0
    st["wait_since"] -= K.WAIT_LIMIT_S + 5; (rt / "keeper_state.json").write_text(json.dumps(st))   # as if the first round were 20 minutes ago
    r, marker = run(a, tmux_rc=0)
    assert dec(r).startswith("attention:") and (rt / "KEEPER_ATTENTION").exists() and not marker.exists()
    r, marker = run(a, "--dry-run", tmux_rc=0)                               # a dry run of the same state records it and changes nothing
    assert dec(r).startswith("attention:") and decisions(rt)[-1] == "attention(dry-run)"
    assert json.loads((rt / "keeper_state.json").read_text()) == st
    r, marker = run(a, tmux_rc=1)                                            # the session is gone: the clock is reset and the work starts
    assert dec(r).startswith("start:") and json.loads((rt / "keeper_state.json").read_text())["wait_since"] == 0


def test_a_healthy_round_resets_the_wait_clock_and_the_seen_runs_only_grow(tmp_path):
    a, rt, qf = setup(tmp_path, [ran("a"), E("b")])
    (rt / "keeper_state.json").write_text(json.dumps({"starts": [1.0], "seen": ["old-digest"], "wait_since": 5.0}))
    d, _, st, _ = K.decide(a, now=100.0, session=lambda n: False, held=lambda p: True, free_gb=500, alive=lambda r: [])
    assert d == "healthy" and st["wait_since"] == 0 and st["_dirty"]
    d, _, st, _ = K.decide(a, now=100.0, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda r: [])
    assert d == "start" and st["starts"] == [] and set(st["seen"]) == {"old-digest", *K.completed([ran("a")])}   # union, nothing forgotten


def test_relative_paths_keep_their_meaning_after_the_change_of_directory(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    (tmp_path / "upb-runtime" / "KEEPER_STOP").write_text("x")
    base = tmp_path / "upb-runtime"
    fake = rt.parent / "bin"; fake.mkdir(exist_ok=True); (fake / "tmux").write_text("#!/bin/sh\nexit 1\n"); (fake / "tmux").chmod(0o755)
    lock = Path(str(qf.resolve()) + ".worker.lock"); lock.write_text(""); st = os.stat(lock)
    (base / "table").write_text(f"1: FLOCK  ADVISORY  WRITE 77 {os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino} 0 EOF\n")
    cmd = [sys.executable, KEEPER, "--queue", "queues/standalone.json", "--runtime", "worker/standalone", "--name", "kt", "--min-free-gb", "0", "--proc-locks", "table", "--start-cmd", "true"]
    env = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}
    r = subprocess.run(cmd + ["--machine-stop", "KEEPER_STOP"], capture_output=True, text=True, cwd=str(base), env=env)
    assert dec(r).startswith("stopped:"), r.stdout + r.stderr                # the relative stop file was found
    r = subprocess.run(cmd + ["--machine-stop", "no_such_stop"], capture_output=True, text=True, cwd=str(base), env=env)
    assert dec(r).startswith("healthy:"), r.stdout + r.stderr                # the relative lock table was read (it says the lock is held)
    (base / "table").write_text("")
    r = subprocess.run(cmd + ["--machine-stop", "no_such_stop"], capture_output=True, text=True, cwd=str(base), env=env)
    assert dec(r).startswith("start:"), r.stdout + r.stderr


def test_concurrent_keepers_only_one_decides(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    with open(rt / "keeper.lock", "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        r, marker = run(a)
        assert r.returncode == 0 and r.stdout == "" and not marker.exists()
    slow = f"{sys.executable} -c \"import time; time.sleep(1.5); open(r'{rt}/started.txt','a').write('x')\""
    procs = [subprocess.Popen([sys.executable, KEEPER, "--queue", a.queue, "--runtime", a.runtime, "--name", "kt", "--min-free-gb", "0", "--proc-locks", str(rt.parent / "locks_table"), "--start-cmd", slow],
                              stdout=subprocess.PIPE, text=True, env={**os.environ, "PATH": f"{rt.parent / 'bin'}{os.pathsep}{os.environ['PATH']}"}) for _ in range(5)]
    outs = [p.communicate(timeout=60)[0] for p in procs]
    assert sum(o.split(' ', 1)[-1].startswith("start:") for o in outs) == 1 and (rt / "started.txt").read_text() == "x", outs


def test_errors_are_a_recorded_attention_never_a_crash_or_a_start(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    r, marker = run(a, "--min-free-gb", "not-a-number")
    assert r.returncode == 0 and dec(r).startswith("attention: keeper error") and not marker.exists() and "Traceback" not in r.stderr
    Path(a.queue + ".worker.lock").write_text("")                           # a lock file exists and the lock table cannot be read
    r, marker = run(a, "--proc-locks", str(tmp_path / "no_table"))
    assert dec(r).startswith("attention:") and not marker.exists()
    assert decisions(rt) == ["attention", "attention"] and (rt / "KEEPER_ATTENTION").exists()


def test_missing_runtime_or_queue_creates_nothing(tmp_path):
    a, rt, qf = setup(tmp_path, [E("a")])
    for q, r_ in ((str(tmp_path / "q.json"), str(rt)), (str(qf), str(tmp_path / "rt"))):
        r = subprocess.run([sys.executable, KEEPER, "--queue", q, "--runtime", r_, "--name", "x"], capture_output=True, text=True)
        assert r.returncode == 2
    assert not (tmp_path / "rt").exists() and not (rt / "keeper.lock").exists()


def test_the_keeper_decides_from_the_repository_directory_whatever_cron_gives_it(tmp_path):
    """An entry that requires a result of another queue named by a relative path: read from the wrong directory it
    looks like 'wait' and the queue idle. The keeper changes to the repository's directory, as the worker does."""
    rel = Path("tests") / f".keeper_other_queue_{os.getpid()}.json"
    other = ROOT / rel
    other.write_text(json.dumps([{"id": "p", "status": "PASS", "artifact_state": "READY", "run_id": "p-1"}]))
    try:
        a, rt, _ = setup(tmp_path, [E("a", requires=[{"id": "p", "queue": str(rel), "artifact_state": "READY"}])])
        a.cwd = tmp_path
        r, marker = run(a)
        assert dec(r).startswith("start:"), r.stdout + r.stderr
    finally:
        other.unlink()


# --- with the real kernel lock table and the real worker (run on a worker) -------------------------------------------
def worker_cmd(a, max_s):
    return (f"bash -c \"cd '{ROOT}' && nohup '{sys.executable}' standalone/queue_worker.py --queue '{a.queue}' --runtime '{a.runtime}' --root '{ROOT}' --coord '{ROOT}' "
            f"--worker kt --commit test --poll-s 0.5 --max-runtime-s {max_s} >> '{a.runtime}/worker.out' 2>&1 &\"")


def real(a, start):
    return subprocess.run([sys.executable, KEEPER, "--queue", a.queue, "--runtime", a.runtime, "--name", f"keeper-test-{os.getpid()}", "--min-free-gb", "0", "--start-cmd", start],
                          capture_output=True, text=True, timeout=120).stdout.partition(" ")[2]


def status(a):
    return {x["id"]: x.get("status") for x in json.loads(Path(a.queue).read_text())}


def wait_for(cond, s=60):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.3)
    return False


@linux
def test_linux_a_held_flock_is_seen_in_the_kernel_table_and_a_released_one_is_not(tmp_path):
    f = tmp_path / "w.lock"
    with open(f, "a+") as h:
        assert K.lock_held(str(f)) is False
        fcntl.flock(h.fileno(), fcntl.LOCK_EX)
        assert K.lock_held(str(f)) is True
    assert K.lock_held(str(f)) is False


@linux
def test_linux_normal_expiry_then_restart_runs_each_entry_once(tmp_path):
    a, rt, qf = setup(tmp_path, [E("e1", command="sleep 3"), E("e2", command="sleep 1", depends=["e1"], allow_dependency_status=["PASS", "COMPLETE", "INCONCLUSIVE", "FAIL"])])
    assert real(a, worker_cmd(a, 1)).startswith("start:")                   # this worker's runtime ends during e1
    assert wait_for(lambda: K.lock_held(str(qf.resolve()) + ".worker.lock") is True, 20)
    # left alone while it lives: HEALTHY, or EXPIRING_SOON when the 1 s worker is
    # inside the keeper's expiring-soon window — both verdicts mean "no restart".
    assert real(a, worker_cmd(a, 1)).startswith(("healthy:", "expiring_soon:"))
    assert wait_for(lambda: K.lock_held(str(qf.resolve()) + ".worker.lock") is False and K.lock_held(str(rt / "worker.lock")) is False and status(a)["e1"] not in ("PENDING", "RUNNING"))
    assert status(a)["e2"] == "PENDING"
    assert real(a, worker_cmd(a, 30)).startswith("start:")                  # normal expiry with pending work: restarted
    assert wait_for(lambda: status(a)["e2"] not in ("PENDING", "RUNNING"))
    runs = sorted(p.name.rsplit("-", 1)[0] for p in (rt / "runs").iterdir())
    assert runs == ["e1", "e2"], runs                                        # each entry ran exactly once
    assert "REFUSED" not in (rt / "worker.out").read_text()
    wait_for(lambda: K.lock_held(str(qf.resolve()) + ".worker.lock") is False, 45)


@linux
def test_linux_a_killed_worker_with_a_living_job_is_never_restarted_beside_it(tmp_path):
    a, rt, qf = setup(tmp_path, [E("e1", command="sleep 40"), E("e2")])
    assert real(a, worker_cmd(a, 600)).startswith("start:")
    assert wait_for(lambda: status(a)["e1"] == "RUNNING" and (rt / "heartbeat.json").exists() and json.loads((rt / "heartbeat.json").read_text()).get("child_pid"), 30)
    hb = json.loads((rt / "heartbeat.json").read_text())
    os.kill(hb["worker_pid"], 9)
    def _worker_gone(pid):
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        return False
    try:
        # the keeper consults BOTH singleton locks (keeper.py decide): wait for both
        # to read free AND the pid to be gone, or its fail-safe 'healthy:' wins the race
        assert wait_for(lambda: K.lock_held(str(qf.resolve()) + ".worker.lock") is False
                                  and K.lock_held(str(rt / "worker.lock")) is False
                                  and _worker_gone(hb["worker_pid"]), 20)
        out = real(a, worker_cmd(a, 600))
        assert out.startswith("attention:"), out                             # the entry is RUNNING and its job lives
        q = json.loads(Path(qf).read_text()); q[0]["status"] = "PENDING"; Path(qf).write_text(json.dumps(q))
        out = real(a, worker_cmd(a, 600))
        assert out.startswith("attention:") and status(a) == {"e1": "PENDING", "e2": "PENDING"}, out   # edited queue: still refused
        assert (rt / "KEEPER_ATTENTION").exists() and len(list((rt / "runs").iterdir())) == 1
    finally:
        try:
            os.killpg(hb["child_pid"], 9)
        except OSError:
            pass


# --- the cron wrapper (third review of 2026-12-13) --------------------------------------------------------------------
def cron(tmp, *args, break_env=False, py_exit=0):
    """keeper_cron.sh in a copy of the checkout's standalone/ with a configuration pointing at a temporary runtime, a
    python that records its arguments instead of running the keeper, and its own TMPDIR for the fallback log."""
    co = tmp / "checkout"
    if not co.exists():
        (co / "standalone").mkdir(parents=True); (co / "config").mkdir()
        for f in ("keeper_cron.sh", "env.sh"):
            (co / "standalone" / f).write_text((ROOT / "standalone" / f).read_text())
        rt = tmp / "rt"; (rt / "worker" / "standalone").mkdir(parents=True); (rt / "worker" / "other").mkdir()
        fakepy = tmp / "fakepy"; fakepy.write_text('#!/bin/sh\necho "$(date -u +%FT%TZ) healthy: ARGS $* CWD $(pwd)"\nexit $(cat "$0.exit" 2>/dev/null || echo 0)\n'); fakepy.chmod(0o755)
        (co / "config" / "local.env").write_text("\n".join(f"{k}={v}" for k, v in {
            "UPB_PY": fakepy, "UPB_RUNTIME": rt, "UPB_FOUNDATION": rt, "UPB_HF_HOME": rt, "UPB_POCKET_ROOT": rt, "UPB_PHONEME_ROOT": rt,
            "UPB_STAGE": rt, "UPB_STIT_HISTORICAL": rt, "UPB_MIN_FREE_GB": 0}.items()) + "\n")
    if break_env:
        (co / "config" / "local.env").unlink()
    (tmp / "fakepy.exit").write_text(str(py_exit))
    fb = tmp / "fallback"; fb.mkdir(exist_ok=True)
    before = sorted(p.name for p in co.rglob("*"))
    r = subprocess.run(["/bin/bash", str(co / "standalone" / "keeper_cron.sh"), *args], capture_output=True, text=True, cwd=str(tmp),
                       env={"HOME": str(tmp), "TMPDIR": str(fb), "PATH": "/usr/bin:/bin"})
    assert sorted(p.name for p in co.rglob("*")) == before, "the wrapper wrote inside the checkout"
    log = tmp / "rt" / "worker"
    return r, log, list(fb.iterdir())


def test_cron_wrapper_runs_the_keeper_with_the_runtime_paths_and_writes_nothing_else(tmp_path):
    r, log, fb = cron(tmp_path)
    assert r.returncode == 0 and r.stdout == "" and r.stderr == "" and fb == []
    line = (log / "standalone" / "keeper_cron.log").read_text()
    assert "--queue" in line and "/queues/standalone.json" in line and "--name standalone" in line and "--machine-stop" in line and "--dry-run" not in line
    assert line.rstrip().endswith("CWD " + str((tmp_path / "checkout").resolve()))          # the keeper runs from the checkout


@pytest.mark.parametrize("rc", [1, 2, 127])
def test_cron_wrapper_is_not_silent_when_the_keeper_cannot_run(tmp_path, rc):
    """The keeper exits 0 whenever it reaches a decision. Any other exit (no python, an import error after a bad pull,
    no queue file) used to leave an undated line in the round log and nothing else: nobody learned the keeper was dead."""
    r, log, fb = cron(tmp_path, py_exit=rc)
    assert r.returncode == 1 and len(fb) == 1
    text = fb[0].read_text()
    assert "attention:" in text and f"exit {rc}" in text and "keeper_cron.log" in text
    r, log, fb = cron(tmp_path, py_exit=0)                      # and a later good round does not add to the fallback log
    assert r.returncode == 0 and fb[0].read_text() == text


def test_cron_wrapper_takes_dry_run_in_any_position_and_one_name(tmp_path):
    for args in (("--dry-run",), ("--dry-run", "other"), ("other", "--dry-run")):
        r, log, fb = cron(tmp_path, *args)
        name = "other" if "other" in args else "standalone"
        assert r.returncode == 0 and fb == [], (args, r.stderr)
        assert " --dry-run CWD " in (log / name / "keeper_cron.log").read_text().splitlines()[-1], args


def test_cron_wrapper_refuses_what_it_does_not_understand_and_says_so_outside_the_checkout(tmp_path):
    for args in (("--dryrun",), ("a", "b"), ("--dry-run", "x/y"), ("missing_queue",), ("",), (".",), ("..",), ("a.b",)):
        r, log, fb = cron(tmp_path, *args)
        assert r.returncode == 1 and len(fb) == 1 and "attention:" in fb[0].read_text(), (args, r.stdout, r.stderr)
        assert not (log / "standalone" / "keeper_cron.log").exists()
        for f in fb:
            f.unlink()
    r, log, fb = cron(tmp_path, break_env=True)
    assert r.returncode == 1 and len(fb) == 1 and "env.sh failed" in fb[0].read_text() and "local.env" in fb[0].read_text()

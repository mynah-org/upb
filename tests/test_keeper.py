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

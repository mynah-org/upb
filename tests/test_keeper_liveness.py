"""Keeper liveness (standalone/keeper.py classify/decide/renew + queue_worker heartbeat). Pure tests with a fake
clock and fabricated lock/heartbeat state; no ssh, no GPU. The incident they pin: on 2026-12-29 a standalone
worker started 20:37Z expired at its 8 h --max-runtime-s (04:37Z) with 3 PENDING entries waiting, the GPU sat
idle and about 30 minutes passed before anyone noticed (the monitor condition was silently broken too)."""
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
WORKER = str(ROOT / "standalone" / "queue_worker.py")
T = 2_000_000.0          # a fixed fake "now" (epoch s) for the pure classifier/decide tests


def setup(tmp, entries):
    rt = tmp / "upb-runtime" / "worker" / "standalone"; rt.mkdir(parents=True)
    q = tmp / "upb-runtime" / "queues"; q.mkdir()
    qf = q / "standalone.json"; qf.write_text(json.dumps(entries))
    return SimpleNamespace(queue=str(qf), runtime=str(rt), name="t", min_free_gb=1.0, start_cmd=None, dry_run=False, machine_stop=None, proc_locks=None), rt, qf


def E(i, status="PENDING", **k):
    return {"id": i, "status": status, "command": "true", **k}


def hb(ts, remaining=None, state="IDLE", pid=4242, entry=None, **extra):
    d = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)), "ts": ts, "state": state, "entry": entry,
         "child_pid": None, "worker_pid": pid, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts - 28000))}
    if remaining is not None:
        d["remaining_s"] = remaining
    d.update(extra)
    return d


def write_hb(rt, d):
    (Path(rt) / "heartbeat.json").write_text(json.dumps(d))


def D(a, now=T, alive=lambda rt: []):
    return K.decide(a, now=now, session=lambda n: False, held=lambda p: True, free_gb=500, alive=alive)


# --- the classifier -------------------------------------------------------------------------------------------------
def test_healthy_and_expiring_soon_with_pending_or_running_work():
    assert K.classify_liveness(T, hb(T - 10, 20000), lock_held=True, pending_ids=["a"])[0] == "HEALTHY"
    v, detail = K.classify_liveness(T, hb(T - 10, 600), lock_held=True, pending_ids=["a"])
    assert v == "EXPIRING_SOON" and "590 s" in detail                    # remaining decays by the heartbeat age
    assert K.classify_liveness(T, hb(T - 10, 600, state="RUNNING", entry="a"), lock_held=True, running_ids=["a"])[0] == "EXPIRING_SOON"
    assert K.classify_liveness(T, hb(T - 10, 600), lock_held=True)[0] == "HEALTHY"          # expiring with no work at stake is harmless
    assert K.classify_liveness(T, hb(T - 170, 1300), lock_held=True, pending_ids=["a"])[0] == "EXPIRING_SOON"   # sampled 1300 s left 170 s ago: 1130 s left now
    assert K.classify_liveness(T, hb(T - 1200, 1800), lock_held=True, pending_ids=["a"])[0] == "STALE_HEARTBEAT"  # too old to trust the sample at all
    exp = {"expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T + 600)), "state": "IDLE", "worker_pid": 7}   # legacy ISO fields only
    assert K.classify_liveness(T, exp, lock_held=True, pending_ids=["a"])[0] == "EXPIRING_SOON"
    assert K.classify_liveness(T, None, lock_held=True, pending_ids=["a"])[0] == "HEALTHY"   # no heartbeat yet: the lock alone says alive


def test_dead_with_pending_is_the_expiry_incident():
    started = T - 28800 - 1800                                          # worker started 8 h + 30 min ago...
    last_beat = hb(started + 28790, 10)                                  # ...and beat for the last time 10 s before its expiry
    v, detail = K.classify_liveness(T, last_beat, lock_held=False, pending_ids=["b1", "b2", "b3"])
    assert v == "DEAD_WITH_PENDING" and "3 pending" in detail
    assert K.classify_liveness(T, None, lock_held=False, pending_ids=["b"])[0] == "DEAD_WITH_PENDING"     # heartbeat moved aside: same verdict
    assert K.classify_liveness(T, last_beat, lock_held=False)[0] == "IDLE_OK"
    assert K.classify_liveness(T, last_beat, lock_held=True, pending_ids=["b"])[0] != "DEAD_WITH_PENDING"  # a held lock is never "dead"


def test_stale_heartbeat_with_lock_held_is_alive_but_not_beating():
    v, detail = K.classify_liveness(T, hb(T - 3600, 600), lock_held=True, pending_ids=["a"])
    assert v == "STALE_HEARTBEAT" and "3600 s old" in detail            # neither HEALTHY nor DEAD: distinct on purpose
    assert K.classify_liveness(T, hb(T - K.HEARTBEAT_STALE_S - 1), lock_held=True)[0] == "STALE_HEARTBEAT"
    assert K.classify_liveness(T, hb(T - K.HEARTBEAT_STALE_S + 1), lock_held=True)[0] == "HEALTHY"


def test_legacy_heartbeat_without_liveness_fields_still_classifies():
    legacy = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T - 20)), "state": "IDLE", "worker_pid": 9}
    assert K.classify_liveness(T, legacy, lock_held=True, pending_ids=["a"])[0] == "HEALTHY"
    assert K.classify_liveness(T, legacy, lock_held=False, pending_ids=["a"])[0] == "DEAD_WITH_PENDING"
    assert K._hb_ts({"at": "not-a-date"}) is None and K.hb_remaining_s({"remaining_s": "x"}, T) is None


# --- decide(): renew only when safe -----------------------------------------------------------------------------------
def test_decide_renews_an_expiring_idle_worker_with_admissible_work(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    write_hb(rt, hb(T - 10, 600))
    d, detail, _, _ = K.decide(a, now=T, session=lambda n: False, held=lambda p: True, free_gb=500, alive=lambda r: [])
    assert d == "renew" and "4242" in detail and "a" in detail


def test_decide_never_renews_beside_running_work_or_a_living_job(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a", "RUNNING"), E("b")])              # mid-entry expiry: warn, never signal
    write_hb(rt, hb(T - 10, 600, state="RUNNING", entry="a"))
    assert D(a)[0] == "expiring_soon"
    a, rt, _ = setup(tmp_path / "2", [E("a")])                          # heartbeat RUNNING even though the queue entry lagged
    write_hb(rt, hb(T - 10, 600, state="RUNNING", entry="a"))
    assert D(a)[0] == "expiring_soon"
    a, rt, _ = setup(tmp_path / "3", [E("a")])                          # a lane job alive without its worker: warn only
    write_hb(rt, hb(T - 10, 600))
    assert D(a, alive=lambda r: ["process group 4242 of entry a has living members [4242]"])[0] == "expiring_soon"
    a, rt, _ = setup(tmp_path / "4", [E("a", "HELD"), E("b", depends=["a"], allow_dependency_status=["PASS"])])
    write_hb(rt, hb(T - 10, 600))                                        # pending but nothing admissible now: warn, let it expire naturally
    assert D(a)[0] == "expiring_soon"
    a, rt, _ = setup(tmp_path / "5", [E("a", "HELD")])                   # HELD alone is not pending work: an expiring worker is harmless
    write_hb(rt, hb(T - 10, 600))
    assert D(a)[0] == "healthy"


def test_decide_stale_heartbeat_is_attention_and_budget_blocks_renewal(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    write_hb(rt, hb(T - 3600, 600))
    d = D(a)
    assert d[0] == "attention" and "3600 s old" in d[1]                  # pid "alive" (lock held), heartbeat stale: fail closed
    a, rt, _ = setup(tmp_path / "2", [E("a")])
    write_hb(rt, hb(T - 10, 600))
    (rt / "keeper_state.json").write_text(json.dumps({"starts": [T - 100, T - 90, T - 80], "seen": []}))
    d = D(a)
    assert d[0] == "attention" and "not renewed" in d[1]                 # the 3-start budget applies to renewals too


def test_decide_after_expiry_detects_the_incident_and_recovers(tmp_path):
    """30 min after an 8 h expiry with 3 PENDING entries: the verdict names DEAD_WITH_PENDING and the ordinary
    start path (lock free, no orphan, admissible) brings a worker back -- the recovery the incident waited for."""
    a, rt, _ = setup(tmp_path, [E("b1"), E("b2"), E("b3")])
    write_hb(rt, hb(T - 1810, 10))
    d, _, _, _ = K.decide(a, now=T, session=lambda n: False, held=lambda p: False, free_gb=500, alive=lambda r: [])
    assert d == "start"
    v, _ = K.classify_liveness(T, json.loads((rt / "heartbeat.json").read_text()), lock_held=False, pending_ids=["b1", "b2", "b3"])
    assert v == "DEAD_WITH_PENDING"


# --- act()/renew(): signal only after re-checks, start only after the locks are free ------------------------------------
def _renew_setup(tmp_path, entries, monkeypatch, *, term=True, wait=True):
    a, rt, _ = setup(tmp_path, entries)
    a.start_cmd = f"{sys.executable} -c \"import json,os; st=json.load(open(r'{rt}/keeper_state.json')); open(r'{rt}/started.txt','a').write('x' if len(st['starts'])==1 else 'LATE')\""
    write_hb(rt, hb(T - 10, 600))
    calls = {"term": [], "wait": []}
    monkeypatch.setattr(K, "terminate_worker", lambda pid: calls["term"].append(pid))
    monkeypatch.setattr(K, "wait_worker_exit", lambda args, r, pid: calls["wait"].append(pid) or wait)
    monkeypatch.setattr(K, "_pid_is_queue_worker", lambda pid: term)
    real = K.decide
    monkeypatch.setattr(K, "decide", lambda args, now: real(args, now, session=lambda n: False, held=lambda p: True, free_gb=500, alive=lambda r: []))
    return a, rt, calls


def test_act_renew_signals_once_waits_for_exit_then_starts_and_counts(tmp_path, monkeypatch):
    a, rt, calls = _renew_setup(tmp_path, [E("a")], monkeypatch)
    d, detail = K.act(a, rt, T)
    assert d == "renew" and calls["term"] == [4242] and calls["wait"] == [4242]
    assert (rt / "started.txt").read_text() == "x"                       # the start ran, with the renewal already counted in keeper_state.json
    assert len(json.loads((rt / "keeper_state.json").read_text())["starts"]) == 1


def test_act_renew_starts_nothing_when_the_worker_wont_die(tmp_path, monkeypatch):
    a, rt, calls = _renew_setup(tmp_path, [E("a")], monkeypatch, wait=False)   # lock never released: no second worker, ever
    d, detail = K.act(a, rt, T)
    assert d == "attention" and "nothing started" in detail and calls["term"] == [4242]
    assert not (rt / "started.txt").exists()
    assert not (rt / "keeper_state.json").exists()                       # an aborted renewal is not counted as a start


def test_act_renew_aborts_before_the_signal_when_work_started(tmp_path, monkeypatch):
    a, rt, calls = _renew_setup(tmp_path, [E("a", "RUNNING")], monkeypatch)    # work began between decide and act
    monkeypatch.setattr(K, "decide", lambda args, now: ("renew", "stale decision", {"starts": [], "seen": []}, None))
    d, detail = K.act(a, rt, T)
    assert d == "attention" and "RUNNING" in detail
    assert calls["term"] == [] and not (rt / "started.txt").exists()     # never signalled, never started


def test_act_renew_aborts_before_the_signal_on_a_stop_file(tmp_path, monkeypatch):
    a, rt, calls = _renew_setup(tmp_path, [E("a")], monkeypatch)
    monkeypatch.setattr(K, "decide", lambda args, now: ("renew", "stale decision", {"starts": [], "seen": []}, None))
    (rt / "KEEPER_STOP").write_text("maintenance")
    d, _ = K.act(a, rt, T)
    assert d == "stopped" and calls["term"] == [] and not (rt / "started.txt").exists()


def test_act_renew_aborts_before_the_signal_for_an_unverified_pid(tmp_path, monkeypatch):
    a, rt, calls = _renew_setup(tmp_path, [E("a")], monkeypatch, term=False)   # pid cannot be verified as this worker
    d, detail = K.act(a, rt, T)
    assert d == "attention" and "not verifiably" in detail and calls["term"] == []


def test_no_double_start_under_lock_contention(tmp_path):
    a, rt, _ = setup(tmp_path, [E("a")])
    write_hb(rt, hb(T - 10, 600))                                        # expiring, lock held by the incumbent
    assert D(a)[0] == "renew"                                            # (renewal still waits for the locks; it never starts beside it)
    a2, rt2, _ = setup(tmp_path / "2", [E("a", "RUNNING"), E("b")])
    write_hb(rt2, hb(T - 10, 600, state="RUNNING", entry="a"))
    assert D(a2)[0] in ("expiring_soon", "attention")                    # never "start" while a worker holds the lock


# --- --check CLI --------------------------------------------------------------------------------------------------------
def run_check(a, rt, table_text):
    table = rt.parent / "locks_table"; table.write_text(table_text)
    return subprocess.run([sys.executable, KEEPER, "--queue", a.queue, "--runtime", a.runtime, "--name", "t",
                           "--min-free-gb", "0", "--proc-locks", str(table), "--check"], capture_output=True, text=True, timeout=60)


def lock_line(path):
    st = os.stat(path)
    return f"1: FLOCK  ADVISORY  WRITE 77 {os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino} 0 EOF\n"


def test_check_cli_reports_the_incident_and_writes_nothing(tmp_path):
    a, rt, _ = setup(tmp_path, [E("b1"), E("b2"), E("b3")])              # the incident shape: dead worker, 3 pending
    write_hb(rt, hb(time.time() - 1810, 10))
    r = run_check(a, rt, "")
    assert r.returncode == 4 and r.stdout.startswith("DEAD_WITH_PENDING:"), r.stdout + r.stderr
    assert not (rt / "keeper_decisions.jsonl").exists() and not (rt / "keeper_state.json").exists()   # a probe writes nothing

    a, rt, _ = setup(tmp_path / "2", [E("a")])                           # live worker, plenty of lifetime left
    lock = rt / "worker.lock"; lock.write_text("pid 4242")
    write_hb(rt, hb(time.time() - 5, 20000))
    r = run_check(a, rt, lock_line(lock))
    assert r.returncode == 0 and r.stdout.startswith("HEALTHY:"), r.stdout + r.stderr

    a, rt, _ = setup(tmp_path / "3", [])                                 # no worker, nothing pending
    r = run_check(a, rt, "")
    assert r.returncode == 0 and r.stdout.startswith("IDLE_OK:"), r.stdout + r.stderr

    a, rt, _ = setup(tmp_path / "4", [E("a")])                           # expiring soon, monitored exit code 3
    lock = rt / "worker.lock"; lock.write_text("pid 4242")
    write_hb(rt, hb(time.time() - 5, 300))
    r = run_check(a, rt, lock_line(lock))
    assert r.returncode == 3 and r.stdout.startswith("EXPIRING_SOON:"), r.stdout + r.stderr


# --- the real worker writes the fields the keeper reads ---------------------------------------------------------------
def test_queue_worker_heartbeat_carries_liveness_fields(tmp_path):
    a, rt, _ = setup(tmp_path, [E("e1")])
    out = rt / "worker.out"
    with open(out, "w") as o:
        proc = subprocess.Popen([sys.executable, WORKER, "--queue", a.queue, "--runtime", a.runtime, "--root", str(ROOT),
                                 "--coord", str(ROOT), "--worker", "lt", "--commit", "test", "--python", sys.executable,
                                 "--poll-s", "0.2", "--max-runtime-s", "6"], stdout=o, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 25
        seen = None
        while time.monotonic() < deadline:
            if (rt / "heartbeat.json").exists():
                seen = json.loads((rt / "heartbeat.json").read_text())
                if seen.get("last_finished"):
                    break
            time.sleep(0.3)
        assert seen is not None and seen.get("last_finished"), out.read_text(errors="replace")
        assert seen["worker_pid"] == proc.pid and isinstance(seen["ts"], float) and abs(seen["ts"] - time.time()) < 30
        assert 0 < seen["remaining_s"] <= 6 and seen["expires_at"] > seen["started_at"]
        assert seen["last_started"]["id"] == "e1" and seen["last_finished"]["id"] == "e1" and seen["last_finished"]["status"]
        assert proc.wait(timeout=25) == 0                                # exits by itself at --max-runtime-s, between entries
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait()

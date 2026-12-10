"""Queue safeguards v3 (operations review LO-01 / 02 / 04 / 05 / 06 / 07 / 10 / 11 / 15 / 16 / 17 / 20, audit NA-I12a,
own OWN-15): machine-level GPU exclusion, orphaned jobs, recovery, malformed entries, complete dry run. Pure Python
and real worker processes on isolated queues in temporary directories."""
import copy
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts" / "queue_worker.py"
R9 = ROOT / "experiments" / "r9"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


qw = load(WORKER, "queue_worker_v3")
dr = load(R9 / "qdryrun.py", "qdryrun_v2")


def E(i, status="PENDING", depends=(), **kw):
    return {"id": i, "status": status, "depends": list(depends), "allow_dependency_status": ["PASS"], **kw}


# --- pure functions ----------------------------------------------------------------------------------------------------

def test_a_waiting_status_in_the_allow_list_does_not_admit():                      # LO-04
    for waiting in ("PENDING", "RUNNING", "HELD"):
        q = [E("DEP", waiting, command="x") if waiting != "PENDING" else E("DEP", "HELD"), {**E("NEXT", depends=["DEP"]), "allow_dependency_status": ["PASS", "PENDING", "RUNNING", "HELD"]}]
        q[0]["status"] = waiting if waiting != "PENDING" else "HELD"
        assert qw.admission(q)[0] is None, waiting
    q = [{**E("DEP"), "depends": ["GONE-HELD"]}, E("GONE-HELD", "HELD"), {**E("NEXT", depends=["DEP"]), "allow_dependency_status": ["PASS", "PENDING"]}]
    assert qw.admission(q)[0] is None                                              # DEP itself waits; NEXT must not jump ahead of it
    q = [E("DEP", "PASS"), E("NEXT", depends=["DEP"])]
    assert qw.admission(q)[0]["id"] == "NEXT"


def test_an_entry_released_by_a_serial_gate_is_reopened_behind_the_gate():        # LO-02
    q = [E("DEP", "FAILED", taxonomy="TECHNICAL_FAILURE"), {**E("SERIAL", depends=["DEP"]), "gate": "released_by_gate:SERIAL"}, E("PLAIN", depends=["DEP"])]
    blocked, _ = qw.apply_reconciliation(q)
    assert {e["id"] for e in blocked} == {"SERIAL", "PLAIN"}
    q[0].update(status="PASS", taxonomy="PASS")                                    # authorised retry succeeded
    _, reopened = qw.apply_reconciliation(q)
    by = {e["id"]: e for e in q}
    assert {e["id"] for e in reopened} == {"SERIAL", "PLAIN"}
    assert by["SERIAL"]["status"] == "HELD" and by["SERIAL"]["held_reason"] == "SERIAL" and "gate" not in by["SERIAL"]
    assert by["PLAIN"]["status"] == "PENDING"
    assert qw.admission(q)[0]["id"] == "PLAIN"                                     # the serial entry cannot start without its gate
    assert qw.apply_reconciliation(q) == ([], [])                                  # idempotent


def test_malformed_entries_never_run_and_never_crash():                           # LO-17
    q = [{"status": "PENDING", "command": "x"}, "not an object", {"id": "NOSTATUS", "command": "x"}, E("OK"), {**E("OK"), "command": "second copy"},
         E("AFTER", depends=["NOSTATUS"]), E("LEGACY-FAILED", "FAILED"), E("BEHIND-LEGACY", depends=["LEGACY-FAILED"])]
    assert [(pos, reason) for pos, _x, reason in qw.malformed_entries(q)] == [(0, "no id"), (1, "not an object"), (2, "no status"), (4, "duplicate id OK")]
    marked = qw.quarantine_malformed(q)
    assert [m[2] for m in marked] == ["no id", "not an object", "no status", "duplicate id OK"]
    assert q[0]["status"] == q[2]["status"] == q[4]["status"] == "BLOCKED" and q[2]["raw_status"] == "MALFORMED_ENTRY"
    blocked, _ = qw.apply_reconciliation(q)
    by = {e["id"]: e for e in q if isinstance(e, dict) and "id" in e}
    # a FAILED entry without taxonomy (legacy) is a definitive failure: its dependents are blocked, not retried by themselves
    assert {e["id"]: e["blocked_kind"] for e in blocked} == {"AFTER": "DEPENDENCY_DEFINITIVE", "BEHIND-LEGACY": "DEPENDENCY_DEFINITIVE"}
    entry, hard = qw.admission(q)
    assert entry["id"] == "OK" and entry.get("command") != "second copy" and hard == []
    assert by["NOSTATUS"]["status"] == "BLOCKED"
    assert qw.quarantine_malformed(q)[1][2] == "not an object"                    # reported again, objects stay marked: no crash on a second pass


def test_dry_run_simulates_every_outcome_and_requires_transitions():             # LO-05, LO-06
    q = [E("SMOKE", command="x"), {**E("GATE", depends=["SMOKE"])}, {**E("TRAIN", "HELD", depends=["GATE"]), "held_reason": "LEDGER"},
         {**E("ON-FAIL", depends=["SMOKE"]), "allow_dependency_status": ["FAIL", "INCONCLUSIVE"]},
         {**E("ON-BLOCK", depends=["GATE"]), "allow_dependency_status": ["BLOCKED"]},
         {**E("CONSUMER"), "requires": [{"id": "SMOKE", "artifact_state": "READY"}]},
         {**E("PINNED"), "requires": [{"id": "SMOKE", "run_id": "SMOKE-20261201"}]},
         {**E("VERIFIED-PRODUCER"), "expect": {"files": []}}, {**E("CONSUMER2"), "requires": ["VERIFIED-PRODUCER"]},
         E("EVAL", depends=["TRAIN"])]
    before = copy.deepcopy(q)
    r = dr.simulate(qw, q)
    assert q == before                                                             # read-only
    assert set(r["worlds"]) == {"PASS", "FAIL", "INCONCLUSIVE", "FAILED", "BLOCKED"}
    assert "ON-FAIL" in r["worlds"]["FAIL"]["starts"] and "ON-FAIL" in r["worlds"]["INCONCLUSIVE"]["starts"] and "ON-FAIL" not in r["worlds"]["PASS"]["starts"]
    assert "ON-BLOCK" in r["worlds"]["FAILED"]["starts"]                           # GATE dependency-blocked -> an entry that accepts BLOCKED starts
    assert "GATE" in r["worlds"]["FAIL"]["blocks"] and "GATE" in r["would_block"] and "ON-FAIL" in r["would_start"]
    # requires: SMOKE has no expect spec, so it can never be READY; a pin on a run that is not the recorded one never matches
    assert "CONSUMER" not in r["may_start"] and "PINNED" not in r["may_start"] and "CONSUMER" not in r["would_start"]
    assert "CONSUMER2" in r["may_start"] and "CONSUMER2" in r["worlds"]["PASS"]["starts"] and "CONSUMER2" not in r["worlds"]["FAIL"]["starts"]
    # over-approximation: everything any world starts may start; a HELD entry and what hangs on it may not
    assert set(r["would_start"]) <= set(r["may_start"])
    assert {"SMOKE", "GATE", "ON-FAIL", "ON-BLOCK"} <= set(r["may_start"]) and "TRAIN" not in r["may_start"] and "EVAL" not in r["may_start"]
    assert r["held"] == ["TRAIN"] and set(r["may_start_if_released"]["TRAIN"]) == {"TRAIN", "EVAL"}


def test_dry_run_reports_what_releasing_an_obsolete_hold_could_start():
    q = [E("OLD-DONE", "PASS"), {**E("OBSOLETE-TRAIN", "HELD", depends=["OLD-DONE"]), "held_reason": "historical"}, E("OBSOLETE-EVAL", depends=["OBSOLETE-TRAIN"]),
         {**E("STALE", "RUNNING")}, {**E("AFTER-STALE", depends=["STALE"]), "allow_dependency_status": ["PASS", "FAILED"]}]
    r = dr.simulate(qw, q)
    assert r["may_start"] == ["AFTER-STALE"]                                       # a RUNNING entry may end either way: its dependent may start
    assert r["may_start_if_released"] == {"OBSOLETE-TRAIN": ["OBSOLETE-TRAIN", "OBSOLETE-EVAL"]}
    q[3].update(status="HELD", held_reason="STALE: obsolete")                      # what qstale.py does
    assert dr.simulate(qw, q)["may_start"] == []                                   # nothing obsolete can be launched


# --- real worker processes on isolated queues --------------------------------------------------------------------------

def lane(tmp, name):
    d = tmp / name
    for sub in ("runtime", "root", "coord"):
        (d / sub).mkdir(parents=True)
    return d


def worker(d, seconds, gpu_lock=None, wait=True):
    args = [sys.executable, str(WORKER), "--queue", str(d / "queue.json"), "--runtime", str(d / "runtime"), "--root", str(d / "root"),
            "--coord", str(d / "coord"), "--worker", d.name, "--commit", "test", "--poll-s", "0.2", "--max-runtime-s", str(seconds)]
    if gpu_lock:
        args += ["--gpu-lock", str(gpu_lock)]
    if wait:
        return subprocess.run(args, capture_output=True, text=True, timeout=180)
    return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def timed(i, log, seconds, **kw):
    """A job that appends its start and end times to a shared log and writes a result."""
    c = (f"sh -c 'echo {i} start $(date +%s.%N) >> {log}; sleep {seconds}; echo {i} end $(date +%s.%N) >> {log}; "
         'printf %s "{{\\"status\\": \\"COMPLETE\\"}}" > {run_dir}/result.json\'')
    return {"id": i, "status": "PENDING", "command": c, "result_file": "{run_dir}/result.json", "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 60, **kw}


def intervals(log):
    t = {}
    for line in Path(log).read_text().splitlines():
        i, what, when = line.split()
        t.setdefault(i, {})[what] = float(when)
    return t


def statuses(d):
    return {e["id"]: e["status"] for e in json.loads((d / "queue.json").read_text())}


def test_two_lanes_never_run_two_gpu_jobs_at_once_but_cpu_jobs_run_beside_them(tmp_path):     # LO-01
    a, b, log, gpu = lane(tmp_path, "a"), lane(tmp_path, "b"), tmp_path / "log.txt", tmp_path / "gpu.lock"
    (a / "queue.json").write_text(json.dumps([timed("A1", log, 2), timed("A2", log, 2)]))
    (b / "queue.json").write_text(json.dumps([timed("B1", log, 2), timed("BCPU", log, 2, gpu=False), timed("B2", log, 2)]))
    pa, pb = worker(a, 26, gpu, wait=False), worker(b, 26, gpu, wait=False)
    pa.wait(timeout=90); pb.wait(timeout=90)
    assert set(statuses(a).values()) == {"PASS"} and set(statuses(b).values()) == {"PASS"}, (pa.stdout.read(), pb.stdout.read())
    t = intervals(log)
    gpu_jobs = ["A1", "A2", "B1", "B2"]
    for x in gpu_jobs:
        for y in gpu_jobs:
            if x < y:
                assert t[x]["end"] <= t[y]["start"] or t[y]["end"] <= t[x]["start"], f"{x} and {y} overlapped: {t}"
    others = [x for x in gpu_jobs if x.startswith("A")]
    assert any(t["BCPU"]["start"] < t[x]["end"] and t[x]["start"] < t["BCPU"]["end"] for x in others), f"the CPU job never ran beside a GPU job of the other lane: {t}"
    hb = json.loads((b / "runtime" / "heartbeat.json").read_text())
    assert hb["safeguards"].startswith("upb-queue-safeguards/3") and "waiting" in hb


def test_without_the_gpu_lock_option_two_lanes_overlap(tmp_path):
    """The mutation of the test above: the same queues without --gpu-lock DO overlap, so the test above can fail."""
    a, b, log = lane(tmp_path, "a"), lane(tmp_path, "b"), tmp_path / "log.txt"
    (a / "queue.json").write_text(json.dumps([timed("A1", log, 3)]))
    (b / "queue.json").write_text(json.dumps([timed("B1", log, 3)]))
    pa, pb = worker(a, 8, wait=False), worker(b, 8, wait=False)
    pa.wait(timeout=60); pb.wait(timeout=60)
    t = intervals(log)
    assert t["A1"]["start"] < t["B1"]["end"] and t["B1"]["start"] < t["A1"]["end"]


def test_a_job_that_outlives_its_worker_keeps_the_gpu_and_cannot_be_duplicated(tmp_path):      # LO-07, LO-01
    a, b, log, gpu = lane(tmp_path, "a"), lane(tmp_path, "b"), tmp_path / "log.txt", tmp_path / "gpu.lock"
    (a / "queue.json").write_text(json.dumps([timed("ORPHAN", log, 12), timed("A-NEXT", log, 1)]))
    (b / "queue.json").write_text(json.dumps([timed("B1", log, 1)]))
    pa = worker(a, 60, gpu, wait=False)
    deadline = time.time() + 20
    while time.time() < deadline and not (log.exists() and "ORPHAN start" in log.read_text()):
        time.sleep(0.2)
    assert "ORPHAN start" in log.read_text()
    os.kill(pa.pid, signal.SIGKILL); pa.wait()                                    # the worker dies, its job lives on (own session)
    child = json.loads((a / "runtime" / "heartbeat.json").read_text())["child_pid"]
    os.kill(child, 0)                                                              # alive
    qlive = load(R9 / "qlive.py", "qlive")
    reasons = qlive.alive_reasons(str(a / "runtime"))
    assert any("job lock" in r for r in reasons) and any(f"process group {child}" in r for r in reasons)
    # recovery refuses: the entry would be started a second time
    rec = [sys.executable, str(R9 / "qrecover.py"), str(a / "queue.json"), "test", "--runtime", str(a / "runtime"), "--runs", str(tmp_path / "runs")]
    r = subprocess.run(rec, capture_output=True, text=True)
    assert r.returncode == 4 and "alive" in r.stderr and statuses(a)["ORPHAN"] == "RUNNING"
    stale = [sys.executable, str(R9 / "qstale.py"), str(a / "queue.json"), "obsolete", "--runtime", str(a / "runtime"), "ORPHAN"]
    assert subprocess.run(stale, capture_output=True, text=True).returncode == 4
    # another lane does not get the GPU while the orphan lives; a new worker of the same lane starts nothing either
    rb, ra = worker(b, 3, gpu), worker(a, 3, gpu)
    assert statuses(b)["B1"] == "PENDING" and statuses(a) == {"ORPHAN": "RUNNING", "A-NEXT": "PENDING"}
    assert "GPU held by" in json.loads((b / "runtime" / "heartbeat.json").read_text())["waiting"], rb.stdout
    # the orphan ends (here: its group is killed, exact pid); the kernel releases both locks; recovery and the other lane proceed
    os.killpg(child, signal.SIGKILL)
    deadline = time.time() + 10
    while time.time() < deadline and qlive.alive_reasons(str(a / "runtime")):
        time.sleep(0.2)
    assert qlive.alive_reasons(str(a / "runtime")) == []
    r = subprocess.run(rec, capture_output=True, text=True)
    assert r.returncode == 0 and statuses(a)["ORPHAN"] == "PENDING", r.stderr
    worker(b, 5, gpu)
    assert statuses(b)["B1"] == "PASS"


def test_recovery_of_the_revision3_trainer_keeps_a_verified_checkpoint_and_moves_a_bad_one_aside(tmp_path):   # LO-10, LO-11
    runs = tmp_path / "runs"
    def entry(name):
        return {"id": name, "status": "RUNNING", "command": f"bash /x/v3/run_acq3_train.sh {name} /p.pt --steps 6", "result_file": f"{runs}/{name}/train/results.json",
                "run_id": f"{name}-1", "started_at": "2026-12-10T00:00:00+00:00", "worker_host": "h"}
    def train(name, ckpts, good=True, index=True):
        d = runs / name / "train"; d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        for step in ckpts:
            (d / f"checkpoint_{step:06d}.pt").write_bytes(f"weights {step}".encode())
            if index:
                sha = hashlib.sha256(f"weights {step}".encode()).hexdigest() if good else "0" * 64
                (d / f"checkpoint_{step:06d}.json").write_text(json.dumps({"step": step, "full_sha256": sha}))
        return d
    good = train("GOOD", [0, 3]); bad = train("BAD", [3], good=False); noidx = train("NOINDEX", [3], index=False); none = train("NONE", [])
    done = train("DONE", [6]); (done / "results.json").write_text("{}")
    (good / "checkpoint_000006.pt.tmp").write_bytes(b"torn")                      # a write cut before its rename: not a checkpoint
    q = tmp_path / "queue.json"
    q.write_text(json.dumps([entry(n) for n in ("GOOD", "BAD", "NOINDEX", "NONE", "DONE")] + [{**E("AFTER", depends=["GOOD"])}]))
    rt = tmp_path / "runtime"; rt.mkdir()
    rec = [sys.executable, str(R9 / "qrecover.py"), str(q), "power cut", "--runtime", str(rt), "--runs", str(runs)]
    dry = subprocess.run(rec + ["--dry-run"], capture_output=True, text=True)
    assert dry.returncode == 0 and json.loads(q.read_text())[0]["status"] == "RUNNING" and bad.exists()      # a dry run changes nothing
    r = subprocess.run(rec, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    by = {e["id"]: e for e in json.loads(q.read_text())}
    assert by["GOOD"]["status"] == "PENDING" and good.exists() and "continues from checkpoint_000003.pt" in by["GOOD"]["interruptions"][0]["action"]
    assert by["GOOD"]["command"] == entry("GOOD")["command"]                      # the launcher resumes by itself: the command is not edited
    assert by["BAD"]["status"] == "PENDING" and not bad.exists() and len(list((runs / "BAD").glob("train_interrupted_*"))) == 1
    assert by["NOINDEX"]["status"] == "PENDING" and not noidx.exists() and len(list((runs / "NOINDEX").glob("train_interrupted_*"))) == 1
    assert by["NONE"]["status"] == "PENDING" and none.exists()                    # the launcher moves a checkpoint-less partial aside itself
    assert by["DONE"]["status"] == "RUNNING"                                      # result present: left for review, never restarted
    assert by["AFTER"]["status"] == "PENDING"
    assert subprocess.run(rec, capture_output=True, text=True).returncode == 0   # idempotent: only DONE is still RUNNING
    assert {e["id"]: e["status"] for e in json.loads(q.read_text())} == {i: e["status"] for i, e in by.items()}
    # the entry with a result is resolved by a decision, not by a restart
    stale = subprocess.run([sys.executable, str(R9 / "qstale.py"), str(q), "finished before the cut; result kept", "--runtime", str(rt), "DONE"], capture_output=True, text=True)
    assert stale.returncode == 0, stale.stderr
    e = {x["id"]: x for x in json.loads(q.read_text())}["DONE"]
    assert e["status"] == "HELD" and e["held_reason"].startswith("STALE: ") and e["interruptions"][-1]["result_file_present"] is True
    assert len(list(tmp_path.glob("queue.json.before_qstale_*"))) == 1
    assert subprocess.run([sys.executable, str(R9 / "qstale.py"), str(q), "x", "--runtime", str(rt), "GOOD"], capture_output=True, text=True).returncode == 5   # not RUNNING


def test_power_recover_does_not_start_a_lane_whose_recovery_failed(tmp_path):    # LO-20
    import shutil
    import pytest
    if not shutil.which("flock"):
        pytest.skip("power_recover.sh needs the flock command (Linux workers); this test runs there")
    r9, qdir = tmp_path / "r9", tmp_path / "queues"
    r9.mkdir(); qdir.mkdir()
    (r9 / "lanes.env").write_text('LANES="ok alive broken"\nPEER=none\nCOMMIT=test\nRETRY_LANE=ok\n')
    (r9 / "qrecover.py").write_text("import sys\nlane = sys.argv[1].rsplit('_', 1)[1][:-5]\nsys.exit({'ok': 0, 'alive': 3, 'broken': 4}[lane])\n")
    (r9 / "start.sh").write_text(f'#!/usr/bin/env bash\necho "$1" >> {tmp_path}/started.txt\n')
    env = {**os.environ, "UPB_R9": str(r9), "UPB_QDIR": str(qdir), "UPB_START_WORKER": str(r9 / "start.sh"), "UPB_SIDE_SERVICES": "0"}
    r = subprocess.run(["bash", str(R9 / "power_recover.sh"), "test"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "started.txt").read_text().split() == ["ok", "alive"]
    assert "ALERT lane broken: qrecover.py exit 4, worker NOT started" in (r9 / "power_recover.log").read_text()


def test_queue_editors_lock_the_resolved_path(tmp_path):                         # LO-16
    real = tmp_path / "real"; real.mkdir()
    q = real / "queue.json"
    q.write_text(json.dumps([{"id": "A", "status": "PENDING", "command": "x", "timeout_s": 5}, {"id": "F", "status": "FAILED", "command": "x", "result_sha256": "abc",
                                                                                                 "artifact_state": "UNVERIFIED", "killed": "TIMEOUT", "returncode": -15}]))
    (tmp_path / "link").symlink_to(real)
    alias = str(tmp_path / "link" / "queue.json")
    run = lambda tool, *a, stdin=None: subprocess.run([sys.executable, str(R9 / tool), alias, *a], input=stdin, capture_output=True, text=True)  # noqa: E731
    assert run("qadd.py", stdin=json.dumps([{"id": "B", "status": "PENDING", "command": "x"}])).returncode == 0
    assert run("qhold.py", "reason", "B").returncode == 0
    assert run("qtimeout.py", "9", "reason", "A").returncode == 0
    assert run("qenv.py", "reason", "X=1", "A").returncode == 0
    r = run("qretry.py", "infrastructure", "F")
    assert r.returncode == 0, r.stderr
    assert (real / "queue.json.lock").exists() and not list(tmp_path.glob("link/*.lock.*"))
    assert sorted(p.name for p in real.iterdir() if "lock" in p.name) == ["queue.json.lock"]      # one lock file, at the resolved path
    f = {e["id"]: e for e in json.loads(q.read_text())}["F"]
    h = f["history"][0]                                                            # LO-15: the whole previous outcome is kept
    assert f["status"] == "PENDING" and h["result_sha256"] == "abc" and h["artifact_state"] == "UNVERIFIED" and h["killed"] == "TIMEOUT" and h["returncode"] == -15
    assert "result_sha256" not in f and "killed" not in f


def test_a_repeated_gate_job_does_not_fail_on_entries_it_already_released(tmp_path):
    ledger, gate, q = tmp_path / "ledger.json", tmp_path / "gate.json", tmp_path / "queue.json"
    ledger.write_text("{}")
    sha = hashlib.sha256(ledger.read_bytes()).hexdigest()
    gate.write_text(json.dumps({"status": "COMPLETE", "stage": "C9", "evidence_checked": True, "ledger_sha256": sha, "generated_at": "t"}))
    hold = "LEDGER: release only through the audit-ledger gate (C9)"
    q.write_text(json.dumps([{"id": "E1", "status": "HELD", "held_reason": hold, "command": "eval"}, {"id": "E2", "status": "HELD", "held_reason": hold, "command": "eval"}]))
    rel = lambda *ids: subprocess.run([sys.executable, str(R9 / "qrelease.py"), str(q), str(gate), "C9", str(ledger), "LEDGER", *ids], capture_output=True, text=True)  # noqa: E731
    assert rel("E1").returncode == 0                                               # the gate job was cut after releasing E1
    r = rel("E1", "E2")                                                            # the queue runs it again after the recovery
    assert r.returncode == 0 and "already released by this gate ['E1']" in r.stdout, r.stderr
    assert {e["id"]: e["status"] for e in json.loads(q.read_text())} == {"E1": "PENDING", "E2": "PENDING"}
    data = json.loads(q.read_text()); data[0]["releases"][-1]["gate"]["ledger_sha256"] = "other"; data[1].update(status="HELD", held_reason="SERIAL"); q.write_text(json.dumps(data))
    assert rel("E1").returncode != 0 and rel("E2").returncode != 0                 # another ledger's release, another hold: still refused

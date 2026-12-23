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
        # NEXT is listed FIRST, so that it is the entry admission meets before DEP (second review: the PENDING case was not tested)
        q = [{**E("NEXT", depends=["DEP"]), "allow_dependency_status": ["PASS", "PENDING", "RUNNING", "HELD"]}, {**E("DEP", waiting), "depends": ["BLOCKER"]}, E("BLOCKER", "HELD")]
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


def worker(d, seconds, gpu_lock=None, wait=True, scope=False):
    args = [sys.executable, str(WORKER), "--queue", str(d / "queue.json"), "--runtime", str(d / "runtime"), "--root", str(d / "root"),
            "--coord", str(d / "coord"), "--worker", d.name, "--commit", "test", "--poll-s", "0.2", "--max-runtime-s", str(seconds)]
    args += ["--job-scope", "systemd"] if scope else []
    args += ["--gpu-lock", str(gpu_lock)] if gpu_lock else ["--no-gpu-lock"]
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
                "started_at": "2099-01-01T00:00:00+00:00", "worker_host": "h"}       # as an earlier worker leaves it: no attempt id while RUNNING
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
    # no heartbeat, no reboot since the entries "started": no evidence that their jobs are dead -> nothing is recovered
    r = subprocess.run(rec, capture_output=True, text=True)
    assert r.returncode == 4 and "no evidence" in r.stdout and all(e["status"] in ("RUNNING", "PENDING") and "interruptions" not in e for e in json.loads(q.read_text()))
    assert good.exists() and bad.exists()
    rec += ["--assume-dead", "test: the processes were checked by hand"]
    dry = subprocess.run(rec + ["--dry-run"], capture_output=True, text=True)
    assert dry.returncode == 0 and json.loads(q.read_text())[0]["status"] == "RUNNING" and bad.exists()      # a dry run changes nothing
    r = subprocess.run(rec, capture_output=True, text=True)
    assert r.returncode == 5 and "unresolved RUNNING" in r.stderr, r.stderr      # DONE has a result: recovered what it could, and says a lease remains (no worker may start)
    by = {e["id"]: e for e in json.loads(q.read_text())}
    assert by["GOOD"]["status"] == "PENDING" and good.exists() and "continues from checkpoint_000003.pt" in by["GOOD"]["interruptions"][0]["action"]
    assert by["GOOD"]["command"] == entry("GOOD")["command"]                      # the launcher resumes by itself: the command is not edited
    assert by["BAD"]["status"] == "PENDING" and not bad.exists() and len(list((runs / "BAD").glob("train_interrupted_*"))) == 1
    assert by["NOINDEX"]["status"] == "PENDING" and not noidx.exists() and len(list((runs / "NOINDEX").glob("train_interrupted_*"))) == 1
    assert by["NONE"]["status"] == "PENDING" and none.exists()                    # the launcher moves a checkpoint-less partial aside itself
    assert by["DONE"]["status"] == "RUNNING"                                      # result present: left for review, never restarted
    assert by["AFTER"]["status"] == "PENDING"
    assert subprocess.run(rec, capture_output=True, text=True).returncode == 5   # idempotent: only DONE is still RUNNING
    assert {e["id"]: e["status"] for e in json.loads(q.read_text())} == {i: e["status"] for i, e in by.items()}
    # the entry with a result is resolved by a decision, not by a restart
    stale = subprocess.run([sys.executable, str(R9 / "qstale.py"), str(q), "finished before the cut; result kept", "--runtime", str(rt), "DONE"], capture_output=True, text=True)
    assert stale.returncode == 0, stale.stderr
    e = {x["id"]: x for x in json.loads(q.read_text())}["DONE"]
    assert e["status"] == "HELD" and e["held_reason"].startswith("STALE: ") and e["interruptions"][-1]["result_file_present"] is True
    assert subprocess.run(rec, capture_output=True, text=True).returncode == 0   # nothing RUNNING is left: a worker may start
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
    gate.write_text(json.dumps({"status": "COMPLETE", "stage": "C9", "evidence_checked": True, "ledger_sha256": sha, "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime())}))
    hold = "LEDGER: release only through the audit-ledger gate (C9)"
    q.write_text(json.dumps([{"id": "E1", "status": "HELD", "held_reason": hold, "command": "eval"}, {"id": "E2", "status": "HELD", "held_reason": hold, "command": "eval"}]))
    rel = lambda *ids: subprocess.run([sys.executable, str(R9 / "qrelease.py"), str(q), str(gate), "C9", str(ledger), "LEDGER", *ids], capture_output=True, text=True)  # noqa: E731
    assert rel("E1").returncode == 0                                               # the gate job was cut after releasing E1
    r = rel("E1", "E2")                                                            # the queue runs it again after the recovery
    assert r.returncode == 0 and "already released by this gate ['E1']" in r.stdout, r.stderr
    assert {e["id"]: e["status"] for e in json.loads(q.read_text())} == {"E1": "PENDING", "E2": "PENDING"}
    # an entry held again with the same reason is NOT released by an old gate file: the gate must be computed again
    data = json.loads(q.read_text()); data[1].update(status="HELD", held_reason=hold); q.write_text(json.dumps(data))
    old = json.loads(gate.read_text()); old["generated_at"] = "2026-12-09T00:00:00Z"; gate.write_text(json.dumps(old))
    r = rel("E2")
    assert r.returncode != 0 and "compute it again" in r.stderr and json.loads(q.read_text())[1]["status"] == "HELD"
    old.pop("generated_at"); gate.write_text(json.dumps(old))
    assert rel("E2").returncode != 0
    data = json.loads(q.read_text()); data[0]["releases"][-1]["gate"]["ledger_sha256"] = "other"; data[1].update(status="HELD", held_reason="SERIAL"); q.write_text(json.dumps(data))
    assert rel("E1").returncode != 0 and rel("E2").returncode != 0                 # another ledger's release, another hold: still refused


def test_launcher_passes_the_machine_gpu_lock_and_the_worker_refuses_to_start_without_a_choice(tmp_path):
    """Second infrastructure review, finding 1: the option existed and no launcher passed it."""
    sh = (R9 / "start_worker.sh").read_text()
    assert "--gpu-lock $GPULOCK" in sh and "GPULOCK=$REMOTE/worker-runtime/machine_gpu.lock" in sh and "qrecover.py $QUEUE" in sh
    d = lane(tmp_path, "a"); (d / "queue.json").write_text("[]")
    base = [sys.executable, str(WORKER), "--queue", str(d / "queue.json"), "--runtime", str(d / "runtime"), "--root", str(d / "root"), "--coord", str(d / "coord"),
            "--worker", "a", "--commit", "t", "--max-runtime-s", "1"]
    r = subprocess.run(base, capture_output=True, text=True)
    assert r.returncode == 2 and "--gpu-lock FILE is required" in r.stderr
    assert subprocess.run(base + ["--no-gpu-lock"], capture_output=True, text=True).returncode == 0
    assert subprocess.run(base + ["--gpu-lock", str(tmp_path / "g.lock")], capture_output=True, text=True).returncode == 0
    assert json.loads((d / "runtime" / "heartbeat.json").read_text())["gpu_lock"] == str((tmp_path / "g.lock").resolve())


def test_a_worker_never_steps_over_a_running_lease_and_names_the_attempt_before_the_process(tmp_path):
    """Finding 4 and 6: a worker that died after marking an entry RUNNING leaves a lease; the next worker must not run
    later entries past it. The attempt id and resolved result path are in the queue from the moment of dispatch."""
    d = lane(tmp_path, "a"); log = tmp_path / "log.txt"
    # started_at must be after this machine's boot: qrecover's boot-time death evidence compares it to the
    # boot time, so a fixed past date silently becomes "evidence" on any machine booted later (CI runners).
    import datetime as _dt
    now = _dt.datetime.now(_dt.timezone.utc).isoformat()
    (d / "queue.json").write_text(json.dumps([{**timed("LEASE", log, 1), "status": "RUNNING", "started_at": now}, timed("LATER", log, 1)]))
    worker(d, 3)
    assert statuses(d) == {"LEASE": "RUNNING", "LATER": "PENDING"} and not log.exists()
    assert "unrecovered RUNNING entries ['LEASE']" in json.loads((d / "runtime" / "heartbeat.json").read_text())["waiting"]
    rec = [sys.executable, str(R9 / "qrecover.py"), str(d / "queue.json"), "test", "--runtime", str(d / "runtime"), "--runs", str(tmp_path / "runs")]
    assert subprocess.run(rec, capture_output=True, text=True).returncode == 4                    # no evidence of death: fail closed
    assert subprocess.run(rec + ["--assume-dead", "checked"], capture_output=True, text=True).returncode == 0
    worker(d, 8)
    assert statuses(d) == {"LEASE": "PASS", "LATER": "PASS"}
    e = json.loads((d / "queue.json").read_text())[1]
    assert e["run_id"].startswith("LATER-") and e["result_file_resolved"] == str(d.resolve() / "runtime" / "runs" / e["run_id"] / "result.json") and Path(e["result_file_resolved"]).exists()
    # a worker that died before creating the attempt directory left positive evidence: the lease is recovered without a statement
    q = json.loads((d / "queue.json").read_text())
    q.append({**timed("NEVER-STARTED", log, 1), "status": "RUNNING", "run_id": "NEVER-STARTED-x", "started_at": now})
    (d / "queue.json").write_text(json.dumps(q))
    r = subprocess.run(rec, capture_output=True, text=True)
    assert r.returncode == 0 and statuses(d)["NEVER-STARTED"] == "PENDING", r.stdout + r.stderr


def test_the_queue_is_read_and_written_through_a_final_symlink(tmp_path):                      # finding 14
    d = lane(tmp_path, "a"); log = tmp_path / "log.txt"
    real = d / "archive.json"; real.write_text(json.dumps([timed("J", log, 0)]))
    (d / "queue.json").symlink_to(real)
    worker(d, 5)
    assert (d / "queue.json").is_symlink() and json.loads(real.read_text())[0]["status"] == "PASS"
    assert (d / "archive.json.lock").exists() and not (d / "queue.json.lock").exists()


def test_retry_is_for_technical_failures_only(tmp_path):                                        # finding 10
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"id": "CRASH", "status": "FAILED", "taxonomy": "TECHNICAL_FAILURE", "command": "x"}, {"id": "VERDICT", "status": "FAIL", "taxonomy": "FAIL", "command": "x"},
                             {"id": "INC", "status": "INCONCLUSIVE", "taxonomy": "INCONCLUSIVE", "command": "x"}, {"id": "TECH-INC", "status": "INCONCLUSIVE", "taxonomy": "TECHNICAL_FAILURE", "command": "x"},
                             {"id": "PRE", "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "PREFLIGHT_FAILED", "command": "x"},
                             {"id": "DEP", "status": "BLOCKED", "taxonomy": "BLOCKED", "blocked_origin": "dependency", "blocked_kind": "DEPENDENCY_RETRYABLE", "command": "x"}]))
    run = lambda *a: subprocess.run([sys.executable, str(R9 / "qretry.py"), str(q), "reason", *a], capture_output=True, text=True)  # noqa: E731
    for refused in ("VERDICT", "INC", "PRE", "DEP"):
        r = run(refused)
        assert r.returncode != 0 and "not a technical failure" in r.stderr, refused
    assert run("CRASH", "TECH-INC").returncode == 0
    assert run("--override-verdict", "owner decision 2026-12-10", "VERDICT").returncode == 0
    by = {e["id"]: e for e in json.loads(q.read_text())}
    assert by["CRASH"]["status"] == by["TECH-INC"]["status"] == by["VERDICT"]["status"] == "PENDING" and by["INC"]["status"] == "INCONCLUSIVE"
    assert by["VERDICT"]["history"][0]["override_verdict"] == "owner decision 2026-12-10" and "override_verdict" not in by["CRASH"]["history"][0]


def test_may_start_contains_every_entry_any_combination_of_outcomes_can_start():               # finding 15
    """Exhaustive: for small queues, EVERY assignment of outcomes to the entries is played through the worker's own
    functions; whatever starts in any of them must be in may_start (an over-approximation must never miss)."""
    import itertools
    outcomes = list(dr.OUTCOMES)

    def play(queue, choice):
        q = copy.deepcopy(queue); started = []
        for _ in range(3 * len(q) + 3):
            qw.quarantine_malformed(q); qw.apply_reconciliation(q)
            entry, hard = qw.admission(q)
            for e, _r in hard:
                e.update(status="BLOCKED", taxonomy="BLOCKED", raw_status="NOT_ADMITTED")
            if entry is None:
                if not hard:
                    break
                continue
            started.append(entry["id"])
            entry.update(dr.OUTCOMES[choice[entry["id"]]]); entry["run_id"] = "r"
            entry["artifact_state"] = sorted(dr.artifact_states(entry, choice[entry["id"]]))[0]
        return started

    queues = [
        [{"id": "C", "status": "PENDING", "requires": [{"id": "MISSING"}]}, {"id": "D", "status": "PENDING", "depends": ["C"], "allow_dependency_status": ["BLOCKED"]}],   # the review's example
        [{"id": "C", "status": "PENDING", "depends": ["GONE"]}, {"id": "D", "status": "PENDING", "depends": ["C"], "allow_dependency_status": ["BLOCKED"]}],
        [{"id": "X", "status": "PENDING", "command": "first"}, {"id": "X", "status": "HELD", "command": "duplicate"}, E("Y", depends=["X"])],
        [E("A"), {**E("B", depends=["A"]), "allow_dependency_status": ["FAIL", "BLOCKED"]}, {**E("C", depends=["B"]), "allow_dependency_status": ["PASS", "INCONCLUSIVE"]},
         {**E("D", depends=["A", "C"]), "allow_dependency_status": ["PASS", "FAILED", "BLOCKED"]}],
        [{**E("P"), "expect": {"f": 1}}, {**E("Q"), "requires": ["P"]}, {**E("R", depends=["Q"]), "allow_dependency_status": ["BLOCKED", "PASS"]}, {**E("S", "HELD", depends=["P"])}, E("T", depends=["S"])],
        [E("F", "FAILED", taxonomy="TECHNICAL_FAILURE"), E("G", depends=["F"]), {**E("H", depends=["G"]), "allow_dependency_status": ["BLOCKED"]}, {**E("I", depends=["H"]), "allow_dependency_status": ["PASS", "FAIL"]}],
    ]
    for queue in queues:
        ids = [e["id"] for e in queue if isinstance(e, dict)]
        may = set(dr.may_start(qw, queue))
        seen = set()
        for combo in itertools.product(outcomes, repeat=len(set(ids))):
            seen |= set(play(queue, dict(zip(sorted(set(ids)), combo))))
        assert seen <= may, (queue, sorted(seen - may))
    assert dr.may_start(qw, queues[0]) == ["D"] and dr.may_start(qw, queues[2]) == ["X", "Y"]
    assert "T" not in dr.may_start(qw, queues[4]) and "S" not in dr.may_start(qw, queues[4])     # still exact enough to exclude what hangs on a hold


def test_budget_counts_interrupted_attempts_and_rejects_a_senseless_authorisation(tmp_path):   # findings 17, 18
    bg = load(R9 / "v3" / "budget_guard.py", "budget_guard_v2")
    import datetime as dt
    now = dt.datetime.now(dt.timezone.utc)
    iso = lambda h: (now - dt.timedelta(hours=h)).isoformat()  # noqa: E731
    stamp = lambda h: (now - dt.timedelta(hours=h)).strftime("%Y%m%dT%H%M%SZ")  # noqa: E731
    q, out, auth = tmp_path / "q.json", tmp_path / "o.json", tmp_path / "a.json"
    q.write_text(json.dumps([{"id": "R10-A", "started_at": iso(1), "finished_at": iso(0.5), "interruptions": [{"started_at": iso(9), "at": stamp(3)}]},     # 0.5 + 6
                             {"id": "R10-B", "status": "PENDING", "interruptions": [{"started_at": iso(5), "at": stamp(4)}]}]))                            # 1, not running now
    assert bg.main([str(out), "26", "0", "R10", str(q)], ceiling_file=str(tmp_path / "none.json")) == 0
    assert abs(json.loads(out.read_text())["used_h"] - 7.5) < 0.02
    for bad in ({"ceiling_h": float("inf"), "authorised": "x"}, {"ceiling_h": 36, "authorised": "x", "peer_margin_h": -5}, {"ceiling_h": 9999, "authorised": "x"}):
        auth.write_text(json.dumps(bad))
        # never raises the ceiling; and, since the review of 2026-12-10 (finding 4), an authorisation file that exists and is invalid refuses
        assert bg.main([str(out), "26", "0", "R10", str(q)], ceiling_file=str(auth)) == 4 and json.loads(out.read_text())["ceiling_h"] == 26, bad
    # a peer snapshot older than 20 minutes: the unseen time is charged
    peer = tmp_path / "peer"; peer.mkdir(); (peer / "p.json").write_text("[]")
    (peer / "snapshot_at.txt").write_text(str(int(now.timestamp() - 2 * 3600)))
    assert bg.main([str(out), "26", "0", "R10", str(q), str(peer / "p.json")], ceiling_file=str(tmp_path / "none.json")) == 0
    r = json.loads(out.read_text())
    assert abs(r["used_h"] - 9.5) < 0.05 and r["stale_peer_snapshots_charged_h"]
    # a non-object element is corruption, not zero hours: the guard refuses (hardened in 0f9ba44e)
    q.write_text(json.dumps([{"id": "R10-A", "started_at": iso(1), "finished_at": iso(0.5)}, "not an object"]))
    assert bg.main([str(out), "26", "0", "R10", str(q)], ceiling_file=str(tmp_path / "none.json")) == 4 \
        and str(q) in json.loads(out.read_text())["unreadable"]


def test_order_only_dependencies_can_be_dropped_and_nothing_else(tmp_path):
    """Own finding 2026-12-10 18:15: on the worker without dependency propagation a stage waiting for 'the previous
    gate, whatever its outcome' is stranded when that gate never runs. The order comes from the list."""
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"id": "R10n-A-SMOKE", "status": "FAILED"}, {"id": "R10n-A-GATE", "status": "PENDING", "depends": ["R10n-A-SMOKE"], "allow_dependency_status": ["PASS"]},
                             {"id": "R10n-B-SMOKE", "status": "PENDING", "depends": ["R10n-A-GATE"], "allow_dependency_status": ["PASS", "FAILED", "BLOCKED"]},
                             {"id": "R10n-B-GATE", "status": "PENDING", "depends": ["R10n-B-SMOKE"], "allow_dependency_status": ["PASS"]},
                             {"id": "R10n-B-TRAIN", "status": "HELD", "depends": ["R10n-B-GATE"]},
                             {"id": "R10n-C-EVAL", "status": "PENDING", "depends": ["R10n-A-GATE"], "allow_dependency_status": ["PASS"]},          # another stage, and it must pass
                             {"id": "R10n-D-EVAL", "status": "PENDING", "depends": ["R10n-A-GATE"], "allow_dependency_status": ["PASS", "FAILED"],
                              "requires": [{"id": "R10n-A-GATE", "artifact_state": "READY"}]}]))                                                   # needs what it produces
    run = lambda *a: subprocess.run([sys.executable, str(R9 / "ops" / "qundepend.py"), str(q), "order only", *a], capture_output=True, text=True)  # noqa: E731
    v1_admission = lambda: next((e["id"] for e in json.loads(q.read_text()) if e["status"] == "PENDING" and all(  # noqa: E731
        {x["id"]: x["status"] for x in json.loads(q.read_text())}[d] in e.get("allow_dependency_status", []) for d in e.get("depends", []))), None)
    assert v1_admission() is None                                                   # stranded: nothing can ever start
    for refused in ("R10n-B-GATE:R10n-B-SMOKE", "R10n-B-TRAIN:R10n-B-GATE", "R10n-B-SMOKE:R10n-OTHER", "R10n-NONE:R10n-A-GATE",
                    "R10n-C-EVAL:R10n-A-GATE", "R10n-D-EVAL:R10n-A-GATE"):         # review of 2026-12-10, finding 6: a real dependency of another stage
        assert run(refused).returncode == 5, refused
    assert run("R10n-B-SMOKE:R10n-A-GATE").returncode == 0
    by = {e["id"]: e for e in json.loads(q.read_text())}
    assert by["R10n-B-SMOKE"]["depends"] == [] and by["R10n-B-SMOKE"]["depends_history"][0]["depends"] == ["R10n-A-GATE"]
    assert by["R10n-B-GATE"]["depends"] == ["R10n-B-SMOKE"] and v1_admission() == "R10n-B-SMOKE" and len(list(tmp_path.glob("q.json.before_qundepend_*"))) == 1


def test_queue_editors_work_around_malformed_items_and_never_add_one(tmp_path):                # second review, finding 13
    q = tmp_path / "q.json"
    junk = ["not an object", {"status": "PENDING"}, {"id": 7, "status": "PENDING"}]
    q.write_text(json.dumps(junk + [{"id": "A", "status": "PENDING", "command": "x", "timeout_s": 5}, {"id": "F", "status": "FAILED", "taxonomy": "TECHNICAL_FAILURE", "command": "x"},
                                    {"id": "H", "status": "HELD", "held_reason": "LEDGER: release only through the audit-ledger gate (S)", "command": "eval"}]))
    run = lambda tool, *a, stdin=None: subprocess.run([sys.executable, str(R9 / tool), str(q), *a], input=stdin, capture_output=True, text=True)  # noqa: E731
    assert run("qhold.py", "reason", "A").returncode == 0 and run("qtimeout.py", "9", "reason", "A").returncode == 0 and run("qenv.py", "reason", "X=1", "A").returncode == 0
    assert run("qretry.py", "infrastructure", "F").returncode == 0
    ledger, gate = tmp_path / "l.json", tmp_path / "g.json"
    ledger.write_text("{}")
    gate.write_text(json.dumps({"status": "COMPLETE", "stage": "S", "evidence_checked": True, "ledger_sha256": hashlib.sha256(b"{}").hexdigest(), "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime())}))
    assert run("qrelease.py", str(gate), "S", str(ledger), "LEDGER", "H").returncode == 0
    assert run("qadd.py", stdin=json.dumps([{"id": "NEW", "status": "PENDING", "command": "x", "depends": ["A"]}])).returncode == 0
    for bad in ([{"status": "PENDING"}], ["x"], [{"id": "NOSTATUS"}]):
        assert run("qadd.py", stdin=json.dumps(bad)).returncode != 0
    after = json.loads(q.read_text())
    assert after[:3] == junk and {e["id"]: e["status"] for e in after[3:]} == {"A": "HELD", "F": "PENDING", "H": "PENDING", "NEW": "PENDING"}
    rec = subprocess.run([sys.executable, str(R9 / "qrecover.py"), str(q), "test", "--runtime", str(tmp_path / "rt"), "--runs", str(tmp_path / "runs")], capture_output=True, text=True)
    assert rec.returncode == 0 and json.loads(q.read_text()) == after


# --- per-job control groups (second infrastructure review, finding 3). Linux with a systemd user manager only. -------------

def _scopes_available():
    import shutil
    if not shutil.which("systemd-run"):
        return False
    env = {**os.environ, "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")}
    return subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit=upbtest-{os.getpid()}-{int(time.time() * 1000)}", "true"], capture_output=True, env=env).returncode == 0


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _wait_file(path, seconds=20):
    t0 = time.time()
    while time.time() - t0 < seconds and not (path.exists() and path.read_text().strip()):
        time.sleep(0.1)
    return int(path.read_text().strip())


def _lane_name(tmp_path, base):
    return f"{base}{abs(hash(str(tmp_path))) % 10 ** 8}"        # scope names are machine-wide: unique per test run


ESCAPE = "import os,sys,time; os.closerange(3,256); open(sys.argv[1],'w').write(str(os.getpid())); time.sleep(float(sys.argv[2]))"


def test_a_process_that_escapes_session_group_and_descriptors_is_still_killed_and_reported(tmp_path):
    import pytest
    if not _scopes_available():
        pytest.skip("needs a systemd user manager (Linux workers); this test runs there")
    d = lane(tmp_path, _lane_name(tmp_path, "s"))
    pid_left, pid_timeout = tmp_path / "left.pid", tmp_path / "timeout.pid"
    esc = tmp_path / "escape.py"; esc.write_text(ESCAPE.replace("; ", "\n"))
    leave = (f"sh -c 'setsid nohup {sys.executable} {esc} {pid_left} 300 > /dev/null 2>&1 < /dev/null & "
             'sleep 1; printf %s "{{\\"status\\": \\"COMPLETE\\"}}" > {run_dir}/result.json\'')
    hang = f"sh -c 'setsid nohup {sys.executable} {esc} {pid_timeout} 300 > /dev/null 2>&1 < /dev/null & sleep 300'"
    (d / "queue.json").write_text(json.dumps([
        {"id": "LEAVES", "status": "PENDING", "command": leave, "result_file": "{run_dir}/result.json", "pass_statuses": ["COMPLETE"], "timeout_s": 60},
        {"id": "HANGS", "status": "PENDING", "command": hang, "result_file": "{run_dir}/result.json", "pass_statuses": ["COMPLETE"], "timeout_s": 4}]))
    r = worker(d, 40, tmp_path / "gpu.lock", scope=True)
    assert r.returncode == 0, r.stderr
    q = {e["id"]: e for e in json.loads((d / "queue.json").read_text())}
    assert q["LEAVES"]["status"] == "PASS" and q["LEAVES"]["left_processes"] and q["LEAVES"]["left_processes"][0]["killed"] is True
    assert q["HANGS"]["status"] == "FAILED" and q["HANGS"]["killed"] == "TIMEOUT"
    for f in (pid_left, pid_timeout):
        pid = _wait_file(f, 1)
        deadline = time.time() + 10
        while time.time() < deadline and _alive(pid):
            time.sleep(0.2)
        assert not _alive(pid), f"{f.name}: a process that left its session, group and descriptors survived"
    assert json.loads((d / "runtime" / "heartbeat.json").read_text())["job_scope"] == "systemd"


def test_a_job_that_dropped_its_lock_descriptors_still_holds_the_gpu_through_its_control_group(tmp_path):
    import pytest
    if not _scopes_available():
        pytest.skip("needs a systemd user manager (Linux workers); this test runs there")
    a, b, c = (lane(tmp_path, _lane_name(tmp_path, x)) for x in "abc")
    gpu, log, pidf = tmp_path / "gpu.lock", tmp_path / "log.txt", tmp_path / "orphan.pid"
    esc = tmp_path / "escape.py"; esc.write_text(ESCAPE.replace("; ", "\n"))
    orphan = f"exec setsid {sys.executable} {esc} {pidf} 40"       # new session and group, every inherited descriptor closed
    (a / "queue.json").write_text(json.dumps([{"id": "ESCAPED", "status": "PENDING", "command": orphan, "result_file": "{run_dir}/result.json", "pass_statuses": ["COMPLETE"], "timeout_s": 120}]))
    (b / "queue.json").write_text(json.dumps([timed("B1", log, 1)]))
    (c / "queue.json").write_text(json.dumps([timed("C1", log, 1)]))
    pa = worker(a, 120, gpu, wait=False, scope=True)
    pid = _wait_file(pidf)
    os.kill(pa.pid, signal.SIGKILL); pa.wait()                                   # the worker dies; its job lives, holding NO lock descriptor
    try:
        assert _alive(pid)
        probe = qw.try_flock(gpu, "probe")
        assert probe is not None, "the descriptor-based lock is expected to be FREE here (that is the gap)"
        probe.close()
        qlive = load(R9 / "qlive.py", "qlive_scopes")
        assert any("control groups" in r for r in qlive.alive_reasons(str(a / "runtime")))
        rec = subprocess.run([sys.executable, str(R9 / "qrecover.py"), str(a / "queue.json"), "test", "--runtime", str(a / "runtime"), "--runs", str(tmp_path / "runs")], capture_output=True, text=True)
        assert rec.returncode == 4 and "alive" in rec.stderr
        worker(b, 4, gpu, scope=True)                                             # a supervised worker of another lane: the GPU is not free
        assert statuses(b)["B1"] == "PENDING" and "control groups" in json.loads((b / "runtime" / "heartbeat.json").read_text())["waiting"]
        worker(c, 6, gpu)                                                         # the mutation: without supervision the job starts beside the orphan
        assert statuses(c)["C1"] == "PASS"
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.time() + 10
    while time.time() < deadline and load(R9 / "qlive.py", "qlive_scopes2").alive_reasons(str(a / "runtime")):
        time.sleep(0.3)
    worker(b, 6, gpu, scope=True)
    assert statuses(b)["B1"] == "PASS"                                            # the group emptied: the GPU is free again


def test_the_worker_refuses_supervision_it_cannot_provide(tmp_path):
    d = lane(tmp_path, "a"); (d / "queue.json").write_text("[]")
    env = {**os.environ, "PATH": str(tmp_path), "XDG_RUNTIME_DIR": str(tmp_path / "none")}      # no systemd-run reachable
    r = subprocess.run([sys.executable, str(WORKER), "--queue", str(d / "queue.json"), "--runtime", str(d / "runtime"), "--root", str(d / "root"), "--coord", str(d / "coord"),
                        "--worker", "a", "--commit", "t", "--max-runtime-s", "1", "--no-gpu-lock", "--job-scope", "systemd"], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and not (d / "runtime" / "heartbeat.json").exists()


def test_second_round_review_corrections():
    """Round 2 of the infrastructure review: a requirement pinned to the run in progress, an empty override, auxiliary
    state of another shape, lane tokens that cannot collide."""
    q = [{"id": "PROD", "status": "RUNNING", "run_id": "R1", "expect": {"f": 1}}, {"id": "CONS", "status": "PENDING", "requires": [{"id": "PROD", "run_id": "R1"}]},
         {"id": "OTHER", "status": "PENDING", "requires": [{"id": "PROD", "run_id": "R0"}]}]
    assert dr.may_start(qw, q) == ["CONS"]                                         # the run in progress may satisfy its own pin; another run id cannot
    assert qw.lane_token("foo-bar") != qw.lane_token("foo_bar") and qw.scope_name("gpu", "a", "X-1", "main") != qw.scope_name("gpu", "a", "X_1", "main")
    ql = load(R9 / "qlive.py", "qlive_r2")
    assert ql.lane_token("foo-bar") == qw.lane_token("foo-bar")                    # one formula on both sides
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        Path(d, "heartbeat.json").write_text("[]"); Path(d, "last_job.json").write_text('"x"')
        assert ql.alive_reasons(d) == [] and ql.death_evidence(d, {"id": "E", "started_at": "2099-01-01T00:00:00+00:00"}) is None    # no crash, and no evidence
        Path(d, "last_job.json").write_text(json.dumps({"lane": "zz", "job_scope": "systemd", "entry": "E", "child_pid": 999999999}))
        env_backup = os.environ.get("PATH")
        os.environ["PATH"] = d                                                     # no systemctl reachable: the manager cannot be asked
        try:
            assert any("UNKNOWN" in r for r in ql.alive_reasons(d))                # a supervised lane whose manager is silent is not declared dead
            assert ql.death_evidence(d, {"id": "E", "started_at": "2099-01-01T00:00:00+00:00"}) is None
        finally:
            os.environ["PATH"] = env_backup
    with tempfile.TemporaryDirectory() as d:
        qp = Path(d, "q.json"); qp.write_text(json.dumps([{"id": "V", "status": "FAIL", "taxonomy": "FAIL", "command": "x"}, {"id": "W", "status": "FAILED", "taxonomy": "FAIL", "command": "x"}]))
        run = lambda *a: subprocess.run([sys.executable, str(R9 / "qretry.py"), str(qp), "r", *a], capture_output=True, text=True)  # noqa: E731
        assert run("--override-verdict", " ", "V").returncode != 0 and run("W").returncode != 0      # empty reason; FAILED with a verdict taxonomy
        assert json.loads(qp.read_text())[0]["status"] == "FAIL"


def test_final_checkpoint_only_touches_unstarted_trainings_and_nothing_else_in_them(tmp_path):
    spec = importlib.util.spec_from_file_location("qsfo", R9 / "ops" / "qsave_final_only.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    base = "bash /r/v3/run_acq3_train.sh RUN /p.pt --scope joint --steps 1000 --save-every 500,1000 --max-donor-rows 3000 --seed 1 --twin-weight 1.0"
    assert m.rewrite(base) == base.replace("--save-every 500,1000", "--save-every 1000 --no-initial-save")
    # review of 2026-12-10, finding 3: a command that continues after the training keeps the flag on the training
    for tail in (" && bash /r/acq/run_acq_eval.sh OUT CK L", " 2>&1 | tee train.log", "; echo done"):
        new = m.rewrite(base + tail)
        assert new.endswith(tail) and "--save-every 1000 --no-initial-save --max-donor-rows" in new, tail
    assert m.rewrite("bash wait.sh --steps 1000 --save-every 500,1000 && " + base.replace(" --steps 1000 --save-every 500,1000", "")) is None   # another program's options
    assert m.rewrite(base + " && " + base) is None and m.rewrite(base.replace("--save-every 500,1000", "--save-every=500,1000")) is None
    assert m.rewrite(base.replace("--steps 1000 --save-every 500,1000", "--steps 2000 --save-every 1000,2000")).count("--save-every 2000 ") == 1
    assert m.rewrite(m.rewrite(base)) is None                                         # idempotent
    assert m.rewrite("bash /r/acq/run_acq_eval.sh OUT CK LABEL") is None and m.rewrite(base.replace("--steps 1000", "--steps 1500")) is None   # not a training / last save is not the last step
    q = tmp_path / "q.json"
    entries = [{"id": "RUN", "status": "RUNNING", "command": base}, {"id": "HELD", "status": "HELD", "command": base, "held_reason": "LEDGER"}, {"id": "PEND", "status": "PENDING", "command": base},
               {"id": "DONE", "status": "PASS", "command": base}, {"id": "EVAL", "status": "PENDING", "command": "bash /r/acq/run_acq_eval.sh OUT CK L"}, "junk"]
    q.write_text(json.dumps(entries))
    run = lambda *a: subprocess.run([sys.executable, str(R9 / "ops" / "qsave_final_only.py"), str(q), "disk", *a], capture_output=True, text=True)  # noqa: E731
    assert run("--dry-run").returncode == 0 and json.loads(q.read_text()) == entries
    assert run().returncode == 0
    after = json.loads(q.read_text())
    assert [e["command"] == base for e in after[:5]] == [True, False, False, True, False] and after[4] == entries[4] and after[5] == "junk"
    assert after[1]["command_history"][0]["command"] == base and after[1]["held_reason"] == "LEDGER" and after[1]["status"] == "HELD"
    assert len(list(tmp_path.glob("q.json.before_qsave_final_only_*"))) == 1
    # the explicit-recipe check of the stage gates still accepts the reduced command
    spec2 = importlib.util.spec_from_file_location("cac", R9 / "v3" / "check_arm_commands.py")
    cac = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(cac)
    full = after[1]["command"].replace("--seed 1", "--max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4 --seed 1")
    assert cac.problems_of({"command": full, "preflight": "DIGEST audit_ledger.py gate L S x"}, "S", "DIGEST") == []


def test_pruning_removes_only_checkpoint_files_of_finished_validation_runs_and_refuses_anything_in_use(tmp_path):
    spec = importlib.util.spec_from_file_location("prune", R9 / "ops" / "prune_validation_artifacts.py")
    pr = importlib.util.module_from_spec(spec); spec.loader.exec_module(pr)
    runs = tmp_path / "runs"
    old = time.time() - 7200

    def run_dir(name, finished=True, fresh=False, index=True):
        t = runs / name / "train"; t.mkdir(parents=True)
        for f, body in (("checkpoint_000002.pt", b"weights"), ("config.json", b"{}"), ("train_telemetry.jsonl", b"{}\n"), ("checkpoint_000002.pt.tmp", b"torn")):
            (t / f).write_bytes(body)
        if index:
            (t / "checkpoint_000002.json").write_text(json.dumps({"full_sha256": hashlib.sha256(b"weights").hexdigest()}))
        if finished:
            (t / "results.json").write_text("{}")
        if not fresh:
            for root, _, fs in os.walk(runs / name):
                for f in fs:
                    os.utime(os.path.join(root, f), (old, old))
        return t
    smoke, cpu, noidx = run_dir("ACQ3-STAGE-C1-A0ANC"), run_dir("ACQ3-CPURESUME-HYB2A"), run_dir("ACQ3-R5EQ-X-V5", index=False)
    science, unfinished, fresh, used = run_dir("R10-FLAT-A4K"), run_dir("ACQ3-STAGE-C2-HEAD", finished=False), run_dir("ACQ3-SMOKE-NEW", fresh=True), run_dir("ACQ3-SMOKE-USEDA")
    for other in ("W2-FLAT", "_moved_aside", "ACQ-FLAT-A4K"):
        run_dir(other)
    ledger, q, man = tmp_path / "ledger.json", tmp_path / "queue_x.json", tmp_path / "manifest.json"
    ledger.write_text(json.dumps({"evidence": {"S": {"kind": "run", "path": "runs/ACQ3-STAGE-C1-A0ANC/smoke.json", "config": "runs/ACQ3-STAGE-C1-A0ANC/train/config.json"}}}))
    q.write_text(json.dumps([{"id": "RESUME", "status": "HELD", "command": f"bash t.sh X --resume {runs}/ACQ3-SMOKE-USEDA/train/checkpoint_000002.pt"}, {"id": "DONE", "status": "PASS", "command": f"x {smoke}/checkpoint_000002.pt"}]))
    args = [str(runs), str(man), str(ledger), str(tmp_path / "queue_*.json")]
    assert pr.main(args + ["--apply"]) == 4                                           # a HELD entry resumes from a selected checkpoint: nothing is removed
    assert (used / "checkpoint_000002.pt").exists() and (smoke / "checkpoint_000002.pt").exists() and json.loads(man.read_text())["refusals"]
    q.write_text(json.dumps([{"id": "DONE", "status": "PASS", "command": f"x {smoke}/checkpoint_000002.pt"}]))       # only a finished entry names a file: not a reason to keep it
    assert pr.main(args) == 0 and (smoke / "checkpoint_000002.pt").exists()            # without --apply: manifest only
    assert pr.main(args + ["--apply"]) == 0
    m = json.loads(man.read_text())
    assert m["applied"] and {f["run"] for f in m["files"]} == {"ACQ3-STAGE-C1-A0ANC", "ACQ3-CPURESUME-HYB2A", "ACQ3-R5EQ-X-V5", "ACQ3-SMOKE-USEDA"}
    assert all(f["sha256"] and f["removed"] for f in m["files"]) and any(f["sha256_from"] == "computed before removal" for f in m["files"])
    for t in (smoke, cpu, noidx, used):
        assert sorted(p.name for p in t.iterdir() if p.suffix in (".pt", ".tmp")) == [] and (t / "config.json").exists() and (t / "train_telemetry.jsonl").exists() and (t / "results.json").exists()
    assert (smoke / "checkpoint_000002.json").exists()                                # the index (sha256) stays
    for t in (science, unfinished, fresh, runs / "W2-FLAT" / "train", runs / "_moved_aside" / "train", runs / "ACQ-FLAT-A4K" / "train"):
        assert (t / "checkpoint_000002.pt").exists(), t                               # science, unfinished, recent, parents, moved-aside: never touched
    assert any("not finished" in s for s in m["skipped"]) and any("20 minutes" in s for s in m["skipped"])
    ledger.write_text(json.dumps({"evidence": {"BAD": {"kind": "run", "path": "runs/X/train/checkpoint_000002.pt"}}}))
    run_dir("ACQ3-STAGE-C9-X")
    assert pr.main(args + ["--apply"]) == 4 and (runs / "ACQ3-STAGE-C9-X" / "train" / "checkpoint_000002.pt").exists()   # evidence that names a checkpoint file: refused


def test_third_review_corrections_of_the_undeployed_worker(tmp_path, monkeypatch):
    """Review of the fixes, 2026-12-10 (findings 11, 12, 17): a silent manager BEFORE the command crashed the worker
    with the entry RUNNING; death evidence looked up the control groups of the EMPTY lane name when the record held
    none (nothing matches: a living supervised job was declared dead); an id was read as the override reason."""
    import io
    def silent(pattern):
        raise OSError("manager silent")
    monkeypatch.setattr(qw, "active_scopes", silent)
    qw.run_command.left = []
    out = io.StringIO()
    assert qw.run_command("true", str(tmp_path), dict(os.environ), out, 5, lambda *a, **k: None, scope="upbjob-x-y-main.scope") == (125, "SCOPE_UNKNOWN")
    assert "command not started" in out.getvalue() and qw.run_command.left[0]["killed"] is False
    ql = load(R9 / "qlive.py", "qlive_r3")
    rt = tmp_path / "lane-name"; rt.mkdir()
    (rt / "last_job.json").write_text(json.dumps({"job_scope": "systemd", "entry": "E", "child_pid": 999999999}))      # no lane recorded
    asked = []
    monkeypatch.setattr(ql, "lane_scopes", lambda lane, supervised=False: asked.append(lane) or ["upbgpu-x.scope"])
    assert ql.death_evidence(str(rt), {"id": "E", "started_at": "2099-01-01T00:00:00+00:00"}) is None and asked == ["lane-name"]
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"id": "A", "status": "FAIL"}]))
    for args in (["--override-verdict"], ["--override-verdict", "A"]):
        r = subprocess.run([sys.executable, str(R9 / "qretry.py"), str(q), "why", *args], capture_output=True, text=True)
        assert r.returncode != 0 and "usage" in r.stderr and "Traceback" not in r.stderr, args
    assert json.loads(q.read_text()) == [{"id": "A", "status": "FAIL"}]


def test_pruning_a_tree_of_returned_smokes_keeps_evidence_and_refuses_anything_still_named(tmp_path):
    """Owner authorisation 2026-12-10 21:10: the returned smoke tests of 2026-12-09 (smoke / sub-run / train)."""
    pr = load(R9 / "ops" / "prune_validation_artifacts.py", "prune_tree")
    tree, runs, old = tmp_path / "smokes_returned", tmp_path / "runs", time.time() - 7200
    for smoke, subs in (("R9-V2-SMOKE-A", ("first", "straight")), ("R9-V2-SMOKE-B", ("first",))):
        for sub in subs:
            t = tree / smoke / sub / "train"; t.mkdir(parents=True)
            for f, body in (("checkpoint_000003.pt", b"w3"), ("checkpoint_000003.json", json.dumps({"full_sha256": hashlib.sha256(b"w3").hexdigest()}).encode()), ("config.json", b"{}"), ("results.json", b"{}")):
                (t / f).write_bytes(body)
        (tree / smoke / "process.log").write_text("log"); (tree / smoke / "eval_raw").mkdir(); (tree / smoke / "eval_raw" / "a.wav").write_bytes(b"RIFF")
    (tree / "R9-V2-SMOKE-B" / "first" / "train" / "results.json").unlink()                # an unfinished sub-run is left alone
    for root, _, fs in os.walk(tree):
        for f in fs:
            os.utime(os.path.join(root, f), (old, old))
    child = runs / "R10-X" / "train"; child.mkdir(parents=True)
    child.joinpath("config.json").write_text(json.dumps({"parent": f"{tree}/R9-V2-SMOKE-A/first/train/checkpoint_000003.pt"}))
    ledger, q, man = tmp_path / "ledger.json", tmp_path / "queue_x.json", tmp_path / "m.json"
    ledger.write_text(json.dumps({"evidence": {}})); q.write_text("[]")
    args = [str(tree), str(man), str(ledger), str(tmp_path / "queue_*.json"), "--tree", "A: completed smoke test (returned)", "--genealogy", str(runs)]
    assert pr.main(args + ["--apply"]) == 4 and "run configuration" in json.loads(man.read_text())["refusals"][0]      # a run was started from it: nothing removed
    child.joinpath("config.json").write_text("{}")
    q.write_text(json.dumps([{"id": "E", "status": "HELD", "command": "bash eval.sh smokes_returned/R9-V2-SMOKE-A/first"}]))
    assert pr.main(args + ["--apply"]) == 4 and len(list(tree.rglob("*.pt"))) == 3
    q.write_text(json.dumps([{"id": "E", "status": "PASS", "command": "bash eval.sh smokes_returned/R9-V2-SMOKE-A/first"}]))
    assert pr.main(args) == 0 and len(list(tree.rglob("*.pt"))) == 3                       # manifest only
    assert pr.main(args + ["--apply"]) == 0
    m = json.loads(man.read_text())
    assert m["applied"] and sorted(f["run"] for f in m["files"]) == ["R9-V2-SMOKE-A/first", "R9-V2-SMOKE-A/straight"] and all(f["sha256"] for f in m["files"])
    assert [str(p.relative_to(tree)) for p in tree.rglob("*.pt")] == ["R9-V2-SMOKE-B/first/train/checkpoint_000003.pt"] and m["skipped"] == ["R9-V2-SMOKE-B/first: not finished"]
    assert len(list(tree.rglob("*.json"))) == 8 and (tree / "R9-V2-SMOKE-A" / "process.log").exists() and (tree / "R9-V2-SMOKE-A" / "eval_raw" / "a.wav").exists()

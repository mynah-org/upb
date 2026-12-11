"""Broker and tick wrapper of the persistent coordinator: refusals and failure handling. The broker's decisions are
pure; its command line is exercised with stub queue tools in a temporary directory. The tick wrapper needs Linux
tools (flock, GNU df) and is skipped where they are missing."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("broker", ROOT / "tools" / "coordinator" / "broker.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)


def entry(i, **kw):
    return {"id": i, "status": "PENDING", "depends": [], "command": "python3 /x/budget_guard.py o 80 1 R10 q p > /dev/null && bash run.sh", "result_file": f"/r/{i}.json", "estimate_h": 1.0, "expected_gib": 0.001, **kw}


PLAN = {"schema": "upb-broker-plan/1", "title": "t", "entries": [entry("A"), entry("B", depends=["A"]), entry("C", depends=["Z"]), entry("D", command="bash unguarded.sh"), entry("E", status="RUNNING")]}


def test_only_an_approved_plan_counts_and_comments_do_not_approve():
    sha = "a" * 64
    assert B.approved(sha, f"# {sha}  approved by me on 2026-12-12\n{sha}  approved by the owner on 2026-12-12\n") == "the owner on 2026-12-12"
    for line in (f"# {sha}  approved by me on 2026-12-12", sha, f"{sha}  # revoked", f"{sha}  DO NOT RUN", f"{sha}  owner, 2026-12-12", "b" * 64 + "  approved by the owner on 2026-12-12", f"{sha} approved by x on 2026-12-12"):
        assert B.approved(sha, line + "\n") is None, line


def test_selection_refuses_ids_outside_the_plan_queued_ids_unknown_dependencies_and_unguarded_gpu_entries():
    chosen, p = B.select(PLAN, ["A", "B"], set())
    assert [e["id"] for e in chosen] == ["A", "B"] and p == []
    assert B.select(PLAN, ["A", "X"], set())[1] == ["X is not in the plan"]
    assert "A is already in a queue" in B.select(PLAN, ["A"], {"A"})[1] and "A is already in a queue" in B.select(PLAN, ["A"], set(), {"A"})[1]
    assert any("dependency A" in x for x in B.select(PLAN, ["B"], set(), {"A"})[1])          # a dependency that only the PEER's queue holds never comes true here
    for cmd in ("# budget_guard.py\nbash train.sh", "python3 /x/budget_guard.py o 80 1 R10 q p; bash train.sh", "bash train.sh && python3 /x/budget_guard.py o 80 1 R10 q p"):
        assert any("budget_guard" in x for x in B.select({**PLAN, "entries": [entry("G-GATE", command=cmd)]}, ["G-GATE"], set())[1]), cmd
    for bad in (float("nan"), True, -1, float("inf"), "1"):
        assert B.select({**PLAN, "entries": [entry("A", expected_gib=bad)]}, ["A"], set())[1] and B.select({**PLAN, "entries": [entry("A", estimate_h=bad)]}, ["A"], set())[1]
    import pytest as _p
    with _p.raises(ValueError):
        B.load_plan(b'{"schema": "upb-broker-plan/1", "entries": [{"id": "A", "estimate_h": NaN}]}')
    assert B.select(PLAN, ["--flag"], set())[1]
    assert any("dependency Z" in x for x in B.select(PLAN, ["C"], set())[1])
    assert any("budget_guard" in x for x in B.select(PLAN, ["D"], set())[1])
    assert any("status RUNNING" in x for x in B.select(PLAN, ["E"], set())[1])
    assert B.select(PLAN, ["B"], set())[1] and B.select(PLAN, ["B"], {"A"})[1] == []          # a dependency must be queued or released with it
    assert B.select({"entries": []}, ["A"], set())[1] == ["not a upb-broker-plan/1"]
    assert B.select({**PLAN, "entries": [entry("A", estimate_h=None)]}, ["A"], set())[1]


def test_release_is_refused_on_pause_stale_peer_budget_and_disk():
    ok = {"status": "COMPLETE"}
    ch = [entry("A", expected_gib=30)]
    assert B.decide(ch, ok, 500, 150, 60, 1200, False) == []
    assert B.decide(ch, ok, 500, 150, 60, 1200, True) == ["pause file present"]
    assert B.decide(ch, ok, 500, 150, None, 1200, False) and B.decide(ch, ok, 500, 150, 5000, 1200, False)
    assert B.decide(ch, {"status": "FAILED", "used_h": 79, "stage_estimate_h": 2, "ceiling_h": 80}, 500, 150, 60, 1200, False)
    assert B.decide(ch, {"status": "UNREADABLE"}, 500, 150, 60, 1200, False)
    assert B.decide(ch, ok, 170, 150, 60, 1200, False) and B.decide(ch, ok, 181, 150, 60, 1200, False) == []


def setup(tmp, budget_status="COMPLETE", snapshot_age=10):
    (tmp / "q.json").write_text(json.dumps([{"id": "OLD", "status": "PASS"}]))
    (tmp / "peer.json").write_text(json.dumps([{"id": "PEER1", "status": "RUNNING"}]))
    (tmp / "snap.txt").write_text(str(time.time() - snapshot_age))
    (tmp / "guard.py").write_text("import json,sys\njson.dump({'status': %r, 'used_h': 1, 'ceiling_h': 80, 'stage_estimate_h': float(sys.argv[3])}, open(sys.argv[1], 'w'))\n" % budget_status)
    (tmp / "qadd.py").write_text("import json,sys\nq=json.load(open(sys.argv[1])); q+=json.load(sys.stdin); json.dump(q, open(sys.argv[1], 'w')); print('added', len(q))\n")
    (tmp / "qhold.py").write_text("import sys\nprint('held', sys.argv[3:])\n")
    plan = tmp / "plan.json"; plan.write_text(json.dumps(PLAN))
    (tmp / "approvals.txt").write_text(hashlib.sha256(plan.read_bytes()).hexdigest() + "  approved by the owner on 2026-12-12\n")
    cfg = {"queue": str(tmp / "q.json"), "peer_snapshot": str(tmp / "peer.json"), "peer_snapshot_time": str(tmp / "snap.txt"), "budget_guard": str(tmp / "guard.py"),
           "qadd": str(tmp / "qadd.py"), "qhold": str(tmp / "qhold.py"), "approvals": str(tmp / "approvals.txt"), "log": str(tmp / "log" / "broker.jsonl"), "pause_file": str(tmp / "PAUSE"),
           "heartbeat": str(tmp / "hb.json"), "ceiling_h": 80, "prefix": "R10", "disk_path": str(tmp), "disk_reserve_gib": 0, "max_snapshot_age_s": 1200}
    (tmp / "cfg.json").write_text(json.dumps(cfg))
    return plan


def call(tmp, *args):
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "coordinator" / "broker.py"), *args], capture_output=True, text=True, env={**os.environ, "UPB_BROKER_CONFIG": str(tmp / "cfg.json")})
    return p.returncode, p.stdout + p.stderr


def queued(tmp):
    return [e["id"] for e in json.loads((tmp / "q.json").read_text())]


def test_command_line_releases_an_approved_plan_and_logs_every_call(tmp_path):
    plan = setup(tmp_path)
    assert call(tmp_path, "release", str(plan), "A", "B")[0] == 0 and queued(tmp_path) == ["OLD", "A", "B"]
    added = json.loads((tmp_path / "q.json").read_text())[1]
    assert "estimate_h" not in added and "approved by the owner on 2026-12-12" in added["released"]["by"]
    assert call(tmp_path, "release", str(plan), "A")[0] == 4 and queued(tmp_path) == ["OLD", "A", "B"]          # already queued
    assert call(tmp_path, "status", str(tmp_path / "status.json"))[0] == 0
    st = json.loads((tmp_path / "status.json").read_text())
    assert st["this_queue"]["counts"] == {"PASS": 1, "PENDING": 2} and st["peer_queue"]["not_final"] == [{"id": "PEER1", "status": "RUNNING"}] and st["paused"] is False
    assert call(tmp_path, "hold", "test", "A")[0] == 0
    log = [json.loads(x) for x in (tmp_path / "log" / "broker.jsonl").read_text().splitlines()]
    assert [r["command"] for r in log] == ["release", "release", "status", "hold"] and "refused" in log[1]


@pytest.mark.parametrize("case", ["unapproved", "edited_plan", "paused", "stale_peer", "budget", "peer_unreadable"])
def test_command_line_refusals_change_nothing(tmp_path, case):
    plan = setup(tmp_path, budget_status="FAILED" if case == "budget" else "COMPLETE", snapshot_age=99999 if case == "stale_peer" else 10)
    if case == "unapproved":
        (tmp_path / "approvals.txt").write_text("")
    elif case == "edited_plan":
        plan.write_text(json.dumps({**PLAN, "title": "changed after the approval"}))
    elif case == "paused":
        (tmp_path / "PAUSE").write_text("x")
    elif case == "peer_unreadable":
        (tmp_path / "peer.json").write_text("{not json")
    rc, out = call(tmp_path, "release", str(plan), "A")
    assert rc == 4 and "REFUSED" in out and queued(tmp_path) == ["OLD"]


LINUX = shutil.which("flock") is not None and subprocess.run(["df", "--output=avail", "/"], capture_output=True).returncode == 0


@pytest.mark.skipif(not LINUX, reason="the tick wrapper needs flock and GNU df (worker only)")
def test_tick_skips_refuses_and_pauses(tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True, capture_output=True)   # noqa: E731
    g("init", "-q"); (repo / "STATE.md").write_text("s\n"); (repo / "task.md").write_text("do\n"); g("add", "."); g("commit", "-qm", "x")
    agent = tmp_path / "agent.sh"
    q = tmp_path / "q.json"; q.write_text(json.dumps([{"id": "A", "status": "PENDING"}]))
    env = {**os.environ, "UPB_TICK_STATE": str(tmp_path / "state"), "UPB_TICK_AGENT": str(agent), "UPB_TICK_RESERVE_GIB": "0", "UPB_TICK_MAX_TURNS": "3", "UPB_TICK_QUEUES": str(q)}
    tick = lambda: subprocess.run(["bash", str(ROOT / "tools" / "coordinator" / "tick.sh"), "task.md"], cwd=repo, env=env, capture_output=True, text=True).returncode   # noqa: E731
    agent.write_text("#!/bin/bash\nexit 0\n")
    assert tick() == 0 and tick() == 3                              # a turn, then nothing changed
    q.write_text(json.dumps([{"id": "A", "status": "PASS"}]))
    assert tick() == 0                                              # a queue state changed: a turn
    (repo / "dirty.txt").write_text("x"); assert tick() == 4; (repo / "dirty.txt").unlink()
    q.write_text(json.dumps([{"id": "A", "status": "FAILED"}])); agent.write_text("#!/bin/bash\nexit 4\n")
    assert tick() == 4                                              # first failed turn (third turn of the day)
    assert tick() == 4                                              # daily cap reached: refused before the agent runs
    env["UPB_TICK_MAX_TURNS"] = "9"
    assert tick() == 5 and (tmp_path / "state" / "PAUSE").exists() and tick() == 4      # second failure: paused; later ticks refuse
    (tmp_path / "state" / "PAUSE").unlink(); agent.write_text("#!/bin/bash\nexit 5\n"); (tmp_path / "state" / "failures").write_text("0")
    assert tick() == 5 and "authentication" in (tmp_path / "state" / "PAUSE").read_text()
    # a turn that commits (write mode) must not trigger the next tick by its own commit
    (tmp_path / "state" / "PAUSE").unlink(); (tmp_path / "state" / "failures").write_text("0")
    agent.write_text("#!/bin/bash\necho more >> STATE.md; git -c user.name=t -c user.email=t@t commit -qam turn\n")
    assert tick() == 0 and tick() == 3
    # an unreadable failure counter is the fail-closed value: the next failed turn pauses
    q.write_text(json.dumps([{"id": "A", "status": "PENDING"}])); agent.write_text("#!/bin/bash\nexit 4\n"); (tmp_path / "state" / "failures").write_text("")
    assert tick() == 5
    for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines():
        json.loads(line)                                             # the log stays one JSON object per line
    (tmp_path / "state" / "PAUSE").unlink(); (tmp_path / "state" / f"turns_{time.strftime('%Y%m%d', time.gmtime())}").write_text("")
    q.write_text(json.dumps([{"id": "A", "status": "PASS"}, {"id": "B", "status": "PENDING"}]))
    assert tick() == 4                                              # an unreadable turn counter counts as the cap

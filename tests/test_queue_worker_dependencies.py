"""Dependency propagation of the queue worker (safeguards v2), on simulated queues and with a real worker process
on an isolated temporary queue. Before v2 an entry behind a dependency that ended in a non-accepted status stayed
PENDING for ever (R3 implementation audit D-05; it stalled worker 2 on 2026-12-10)."""
import copy
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts" / "queue_worker.py"
spec = importlib.util.spec_from_file_location("queue_worker", WORKER)
qw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qw)


def E(i, status="PENDING", depends=(), **kw):
    return {"id": i, "status": status, "depends": list(depends), "allow_dependency_status": ["PASS"], **kw}


def run_pass(queue):
    blocked, unblocked = qw.apply_reconciliation(queue)
    return {e["id"] for e in blocked}, {e["id"] for e in unblocked}


def statuses(queue):
    return {e["id"]: e["status"] for e in queue}


def test_failure_propagates_transitively_with_the_right_kind():
    q = [E("SMOKE", "FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="NO_RESULT", run_id="r1"),
         E("TRAIN", depends=["SMOKE"]), E("EVAL", depends=["TRAIN"]), E("EVAL-EMA", depends=["EVAL"]), E("OTHER")]
    blocked, unblocked = run_pass(q)
    assert blocked == {"TRAIN", "EVAL", "EVAL-EMA"} and not unblocked
    by = {e["id"]: e for e in q}
    assert by["TRAIN"]["blocked_kind"] == "DEPENDENCY_RETRYABLE" and by["TRAIN"]["blocked_by"][0] == {"id": "SMOKE", "status": "FAILED", "run_id": "r1", "kind": "RETRYABLE"}
    assert by["EVAL"]["blocked_kind"] == by["EVAL-EMA"]["blocked_kind"] == "DEPENDENCY_TRANSITIVE"
    assert by["OTHER"]["status"] == "PENDING" and qw.admission(q)[0]["id"] == "OTHER"


def test_a_verdict_is_definitive_and_a_crash_is_retryable():
    verdicts = [dict(status="FAIL", taxonomy="FAIL"), dict(status="INCONCLUSIVE", taxonomy="INCONCLUSIVE"),
                dict(status="BLOCKED", taxonomy="BLOCKED", raw_status="NOT_ADMITTED"),
                # a gate that exits non-zero AND reports one of its fail statuses judged and said no
                dict(status="FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="FAILED", fail_statuses=["FAILED"])]
    crashes = [dict(status="FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="NO_RESULT", fail_statuses=["FAILED"]),
               dict(status="FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="WORKER_EXCEPTION"),
               dict(status="INCONCLUSIVE", taxonomy="TECHNICAL_FAILURE", raw_status="COMPLETE")]
    for fields, kind in [(f, "DEPENDENCY_DEFINITIVE") for f in verdicts] + [(f, "DEPENDENCY_RETRYABLE") for f in crashes]:
        q = [{**E("DEP"), **fields}, E("X", depends=["DEP"])]
        run_pass(q)
        assert q[1]["status"] == "BLOCKED" and q[1]["blocked_kind"] == kind, fields
    q = [E("A", "FAIL", taxonomy="FAIL"), E("B", "FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="NO_RESULT"), E("X", depends=["A", "B"])]
    run_pass(q)
    assert q[2]["blocked_kind"] == "DEPENDENCY_DEFINITIVE" and len(q[2]["blocked_by"]) == 2    # one verdict is enough


def test_accepted_statuses_and_live_dependencies_do_not_block():
    q = [E("A", "FAIL", taxonomy="FAIL"), {**E("TOLERANT", depends=["A"]), "allow_dependency_status": ["PASS", "FAIL"]},
         {"id": "LEGACY", "status": "PENDING", "depends": ["A"]},                  # no allow list: the legacy default accepts FAIL
         E("P"), E("R", "RUNNING"), E("H", "HELD", held_reason="AUDIT"),
         E("WAITS", depends=["P", "R", "H"])]
    assert run_pass(q) == (set(), set())
    assert qw.admission(q)[0]["id"] == "TOLERANT"


def test_hold_is_never_changed_whatever_the_dependencies_did():
    q = [E("SMOKE", "FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="FAILED", fail_statuses=["FAILED"]),
         E("R10-TRAIN", "HELD", depends=["SMOKE"], held_reason="AUDIT"), E("R10-EVAL", "HELD", depends=["R10-TRAIN"], held_reason="AUDIT"),
         E("DONE", "PASS", depends=["SMOKE"]), E("RUN", "RUNNING", depends=["SMOKE"])]
    before = copy.deepcopy(q)
    assert run_pass(q) == (set(), set()) and q == before
    q[0].update(status="PASS", taxonomy="PASS")                 # and nothing releases a hold either
    assert run_pass(q) == (set(), set()) and statuses(q)["R10-TRAIN"] == "HELD"


def test_authorised_retry_of_the_dependency_reopens_the_whole_chain():
    q = [E("SMOKE", "FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="NO_RESULT", run_id="r1"),
         E("TRAIN", depends=["SMOKE"]), E("EVAL", depends=["TRAIN"]), E("EVAL-EMA", depends=["EVAL"])]
    run_pass(q)
    assert set(statuses(q).values()) == {"FAILED", "BLOCKED"}
    q[0].update(status="PENDING"); q[0].pop("taxonomy"); q[0].pop("run_id")      # qretry
    blocked, unblocked = run_pass(q)
    assert not blocked and unblocked == {"TRAIN", "EVAL", "EVAL-EMA"}
    assert set(statuses(q).values()) == {"PENDING"}
    assert all("blocked_origin" not in e and "blocked_by" not in e and "taxonomy" not in e for e in q[1:])
    assert q[1]["block_history"][0]["blocked_kind"] == "DEPENDENCY_RETRYABLE" and "unblocked_at" in q[1]["block_history"][0]
    assert qw.admission(q)[0]["id"] == "SMOKE"                  # the chain waits for the retried dependency
    q[0].update(status="FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="NO_RESULT", run_id="r2")   # the retry fails too
    run_pass(q)
    assert statuses(q)["EVAL-EMA"] == "BLOCKED" and q[1]["blocked_by"][0]["run_id"] == "r2" and len(q[1]["block_history"]) == 1


def test_only_dependency_blocks_are_reopened():
    q = [E("DEP", "PASS"),
         E("PREFLIGHT", "BLOCKED", depends=["DEP"], taxonomy="BLOCKED", raw_status="NOT_ADMITTED", blocked_reason="required producer missing"),
         E("HUMAN", "BLOCKED", depends=["DEP"], blocked_reason="set by hand")]
    before = copy.deepcopy(q)
    assert run_pass(q) == (set(), set()) and q == before


def test_the_pass_is_idempotent_and_survives_a_restart():
    q = [E("A", "FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="NO_RESULT"), E("B", depends=["A"]), E("C", depends=["B"]),
         E("D", "FAIL", taxonomy="FAIL"), E("F", depends=["D", "C"]), E("G", "HELD", depends=["A"], held_reason="SERIAL"), E("Z")]
    run_pass(q)
    snapshot = json.loads(json.dumps(q))                        # what a restarted worker reads from disk
    for _ in range(3):
        assert run_pass(snapshot) == (set(), set())
        assert json.loads(json.dumps(snapshot)) == json.loads(json.dumps(q))
    assert qw.reconcile_dependencies(q) == ([], [])


def test_reboot_recovery_does_not_block_dependents_of_an_interrupted_job():
    # power cut: TRAIN was RUNNING; qrecover.py puts it back to PENDING. Its dependents must wait at every stage.
    q = [E("SMOKE", "PASS"), E("TRAIN", "RUNNING", depends=["SMOKE"]), E("EVAL", depends=["TRAIN"]), E("EVAL-EMA", depends=["EVAL"])]
    assert run_pass(q) == (set(), set())                        # worker restarts, the entry still says RUNNING
    q[1]["status"] = "PENDING"; q[1]["interruptions"] = [{"reason": "power cut"}]
    assert run_pass(q) == (set(), set()) and qw.admission(q)[0]["id"] == "TRAIN"


def test_cycles_and_unknown_dependencies_terminate():
    q = [E("A", depends=["B"]), E("B", depends=["A"]), E("C", depends=["NOPE"])]
    assert run_pass(q) == (set(), set())
    entry, blocked = qw.admission(q)
    assert entry is None and [b["id"] for b, _ in blocked] == ["C"]             # the existing rule for a missing id
    q = [E("A", "BLOCKED", depends=["B"], blocked_origin="dependency"), E("B", "BLOCKED", depends=["A"], blocked_origin="dependency")]
    assert run_pass(q) == (set(), set())                        # a dependency cycle of blocks stays blocked, no oscillation


def test_long_chain_reaches_the_fixed_point_in_one_pass_both_ways():
    n = 60
    q = [E("N0", "FAILED", taxonomy="TECHNICAL_FAILURE", raw_status="NO_RESULT")] + [E(f"N{i}", depends=[f"N{i - 1}"]) for i in range(1, n)]
    q = q[:1] + q[:0:-1]                                        # worst order: dependents listed before their dependencies
    assert len(run_pass(q)[0]) == n - 1 and qw.reconcile_dependencies(q) == ([], [])
    q[0].update(status="PENDING")
    assert len(run_pass(q)[1]) == n - 1 and qw.reconcile_dependencies(q) == ([], [])


# --- a real worker process on an isolated queue ------------------------------------------------------------------------

def start_worker(tmp, seconds=6):
    args = [sys.executable, str(WORKER), "--queue", str(tmp / "queue.json"), "--runtime", str(tmp / "runtime"), "--root", str(tmp / "root"),
            "--coord", str(tmp / "coord"), "--worker", "sim", "--commit", "test", "--poll-s", "0.2", "--max-runtime-s", str(seconds), "--no-gpu-lock"]
    return subprocess.run(args, capture_output=True, text=True, timeout=120)


def cmd(result_status=None, rc=0):
    """Shell command for the worker (it interpolates {run_dir}; literal braces are doubled)."""
    write = ""
    if result_status:
        write = 'printf %s "{{\\"status\\": \\"' + result_status + '\\"}}" > {run_dir}/result.json; '
    return "sh -c '" + write + "exit " + str(rc) + "'"


def job(i, depends=(), result_status="COMPLETE", rc=0, **kw):
    return {**E(i, depends=depends), "command": cmd(result_status, rc), "result_file": "{run_dir}/result.json",
            "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 30, **kw}


def test_real_worker_blocks_the_chain_keeps_holds_and_reopens_after_a_retry(tmp_path):
    for d in ("runtime", "root", "coord"):
        (tmp_path / d).mkdir()
    queue = [job("SMOKE", result_status=None, rc=1),                       # crashes without a result: retryable
             job("TRAIN", depends=["SMOKE"]), job("EVAL", depends=["TRAIN"]),
             {**job("HOLD", depends=["SMOKE"]), "status": "HELD", "held_reason": "AUDIT"},
             job("GATE", result_status="FAILED", rc=4), job("AFTER-GATE", depends=["GATE"]),   # a check that says no
             job("FREE")]
    (tmp_path / "queue.json").write_text(json.dumps(queue))
    r = start_worker(tmp_path, seconds=14)
    assert r.returncode == 0, r.stderr
    q = {e["id"]: e for e in json.loads((tmp_path / "queue.json").read_text())}
    assert {i: e["status"] for i, e in q.items()} == {"SMOKE": "FAILED", "TRAIN": "BLOCKED", "EVAL": "BLOCKED", "HOLD": "HELD",
                                                      "GATE": "FAILED", "AFTER-GATE": "BLOCKED", "FREE": "PASS"}
    assert q["TRAIN"]["blocked_kind"] == "DEPENDENCY_RETRYABLE" and q["EVAL"]["blocked_kind"] == "DEPENDENCY_TRANSITIVE"
    assert q["AFTER-GATE"]["blocked_kind"] == "DEPENDENCY_DEFINITIVE" and q["HOLD"]["held_reason"] == "AUDIT"
    ledger = [json.loads(x) for x in (tmp_path / "runtime" / "runtime_registry.jsonl").read_text().splitlines()]
    assert sum(x.get("raw_status") == "DEPENDENCY_NOT_SATISFIED" for x in ledger) == 3          # each block recorded once

    # authorised retry of the crashed dependency with a corrected command (what qretry.py does to the entry)
    queue = json.loads((tmp_path / "queue.json").read_text())
    for e in queue:
        if e["id"] == "SMOKE":
            for k in ("run_id", "returncode", "raw_status", "started_at", "finished_at", "taxonomy", "result_sha256", "artifact_state"):
                e.pop(k, None)
            e.update(status="PENDING", command=cmd("COMPLETE", 0))
    (tmp_path / "queue.json").write_text(json.dumps(queue))
    r = start_worker(tmp_path, seconds=14)                       # a new worker process: also the restart case
    assert r.returncode == 0, r.stderr
    q = {e["id"]: e for e in json.loads((tmp_path / "queue.json").read_text())}
    assert {i: e["status"] for i, e in q.items()} == {"SMOKE": "PASS", "TRAIN": "PASS", "EVAL": "PASS", "HOLD": "HELD",
                                                      "GATE": "FAILED", "AFTER-GATE": "BLOCKED", "FREE": "PASS"}
    assert len(q["TRAIN"]["block_history"]) == 1 and "blocked_by" not in q["TRAIN"]
    before = (tmp_path / "queue.json").read_text()
    assert start_worker(tmp_path, seconds=3).returncode == 0    # idle worker on a settled queue: nothing is rewritten
    assert (tmp_path / "queue.json").read_text() == before


def test_dry_run_lists_entries_that_would_start_after_the_blocks():
    # worker 1, 2026-12-10: an entry that ACCEPTS blocked dependencies became admissible once they were blocked, and ran
    spec2 = importlib.util.spec_from_file_location("qdryrun", ROOT / "experiments" / "r9" / "qdryrun.py")
    dr = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(dr)
    q = [E("SMOKE", "FAIL", taxonomy="FAIL"), E("TRAIN", depends=["SMOKE"]), E("EVAL", depends=["TRAIN"]),
         {**E("SELECT", depends=["EVAL"]), "allow_dependency_status": ["PASS", "FAILED", "BLOCKED"]},
         E("NEXT-STAGE", depends=["SELECT"]), E("HELD", "HELD", depends=["SMOKE"], held_reason="AUDIT")]
    before = json.loads(json.dumps(q))
    res = dr.simulate(qw, q)
    assert q == before                                           # the queue is not touched
    assert res["would_block"][:2] == ["TRAIN", "EVAL"] and "NEXT-STAGE" in res["would_block"]
    assert res["would_start"] == ["SELECT", "NEXT-STAGE"]        # SELECT starts; NEXT-STAGE too if SELECT passes
    assert "HELD" not in res["would_start"] + res["would_block"]
    assert dr.simulate(qw, [E("A", "PASS"), E("B", depends=["A"])])["would_start"] == ["B"]     # an ordinary pending entry

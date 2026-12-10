"""The serial gate releases one held entry at a time, in order, and only when nothing is running."""
import json
import subprocess
import sys
from pathlib import Path

GATE = Path(__file__).resolve().parents[1] / "experiments" / "r9" / "ops" / "serial_gate.py"


def run(order):
    return subprocess.run([sys.executable, str(GATE), str(order), "--once"], capture_output=True, text=True, check=True).stdout


def test_releases_in_order_and_waits_for_running(tmp_path):
    qa, qb = tmp_path / "a.json", tmp_path / "b.json"
    qa.write_text(json.dumps([{"id": "A1", "status": "RUNNING"}, {"id": "A2", "status": "HELD", "held_reason": "SERIAL"},
                              {"id": "A3", "status": "HELD", "held_reason": "historical"}]))
    qb.write_text(json.dumps([{"id": "B1", "status": "HELD", "held_reason": "SERIAL"}]))
    order = tmp_path / "order.json"
    order.write_text(json.dumps([[str(qb), "B1"], [str(qa), "A3"], [str(qa), "A2"]]))
    run(order)                                            # A1 is running: nothing may be released
    assert json.loads(qb.read_text())[0]["status"] == "HELD"
    a = json.loads(qa.read_text()); a[0]["status"] = "PASS"; qa.write_text(json.dumps(a))
    assert "released B1" in run(order)
    assert json.loads(qb.read_text())[0]["status"] == "PENDING"
    run(order)                                            # B1 released but not started yet: still busy
    assert json.loads(qa.read_text())[1]["status"] == "HELD"
    b = json.loads(qb.read_text()); b[0]["status"] = "PASS"; qb.write_text(json.dumps(b))
    assert "released A2" in run(order)                    # A3 is held for another reason: skipped, never released
    a = json.loads(qa.read_text())
    assert a[1]["status"] == "PENDING" and a[2]["status"] == "HELD" and a[2]["held_reason"] == "historical"


def test_entry_behind_a_failed_dependency_neither_blocks_the_gate_nor_is_released(tmp_path):
    # 2026-12-10: a released entry whose dependency had FAILED stayed PENDING for ever and kept the machine idle
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"id": "SMOKE", "status": "FAILED"},
                             {"id": "RETRO", "status": "PENDING", "gate": "released_by_gate:SERIAL", "depends": ["SMOKE"]},
                             {"id": "DEAD", "status": "HELD", "held_reason": "SERIAL", "depends": ["SMOKE"]},
                             {"id": "NEXT", "status": "HELD", "held_reason": "SERIAL"}]))
    order = tmp_path / "order.json"
    order.write_text(json.dumps([[str(q), "RETRO"], [str(q), "DEAD"], [str(q), "NEXT"]]))
    assert "released NEXT" in run(order)
    s = {e["id"]: e["status"] for e in json.loads(q.read_text())}
    assert s == {"SMOKE": "FAILED", "RETRO": "PENDING", "DEAD": "HELD", "NEXT": "PENDING"}


def test_released_entry_waiting_for_a_live_dependency_keeps_the_gate_busy(tmp_path):
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"id": "TRAIN", "status": "PENDING", "gate": "released_by_gate:SERIAL"},
                             {"id": "NEXT", "status": "HELD", "held_reason": "SERIAL"}]))
    order = tmp_path / "order.json"
    order.write_text(json.dumps([[str(q), "TRAIN"], [str(q), "NEXT"]]))
    run(order)
    assert json.loads(q.read_text())[1]["status"] == "HELD"


def test_missing_queue_file_is_an_empty_lane(tmp_path):
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"id": "X", "status": "HELD", "held_reason": "SERIAL"}]))
    order = tmp_path / "order.json"
    order.write_text(json.dumps([[str(tmp_path / "absent.json"), "Y"], [str(q), "X"]]))
    assert "released X" in run(order)


def test_any_final_status_that_the_entry_does_not_accept_is_a_dead_dependency(tmp_path):
    for final in ("FAILED", "BLOCKED", "INCONCLUSIVE", "FAIL", "TIMEOUT"):
        q = tmp_path / f"{final}.json"
        q.write_text(json.dumps([{"id": "DEP", "status": final},
                                 {"id": "WAITS", "status": "PENDING", "gate": "released_by_gate:SERIAL", "depends": ["DEP"]},
                                 {"id": "NEXT", "status": "HELD", "held_reason": "SERIAL"}]))
        order = tmp_path / f"order_{final}.json"
        order.write_text(json.dumps([[str(q), "WAITS"], [str(q), "NEXT"]]))
        assert "released NEXT" in run(order), final

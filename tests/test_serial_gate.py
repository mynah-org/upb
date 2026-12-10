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

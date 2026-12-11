"""qredepend.py: dependencies of entries that have not started can be repaired; nothing else can (pure, subprocess)."""
import json
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "experiments" / "r9" / "qredepend.py"


def run(q, *args):
    return subprocess.run([sys.executable, str(TOOL), str(q), "test", *args], capture_output=True, text=True)


def test_only_waiting_entries_change_and_a_refusal_writes_nothing(tmp_path):
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"id": "G", "status": "PASS"}, {"id": "A", "status": "HELD", "depends": ["G"]}, {"id": "B", "status": "PENDING", "depends": ["A"], "allow_dependency_status": ["PASS"], "command": "c"},
                             {"id": "R", "status": "RUNNING", "depends": ["G"]}]))
    before = q.read_text()
    for bad in (("R", "G", "PASS"), ("B", "NOPE", "PASS"), ("B", "B", "PASS"), ("Z", "G", "PASS"), ("B", "G")):
        assert run(q, *bad).returncode != 0 and q.read_text() == before
    assert run(q, "B", "G", "PASS,FAILED,BLOCKED").returncode == 0
    b = json.loads(q.read_text())[2]
    assert b["depends"] == ["G"] and b["allow_dependency_status"] == ["PASS", "FAILED", "BLOCKED"] and b["command"] == "c" and b["status"] == "PENDING"
    assert b["depends_history"][0]["depends"] == ["A"] and b["depends_history"][0]["reason"] == "test"

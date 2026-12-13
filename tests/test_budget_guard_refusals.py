"""The campaign budget guard itself refuses what it cannot count (implementation review of 13 December)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("budget_guard_t", ROOT / "experiments" / "r9" / "v3" / "budget_guard.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)


def run(tmp_path, queue, estimate="1"):
    q = tmp_path / "q.json"; q.write_text(json.dumps(queue))
    ceil = tmp_path / "c.json"; ceil.write_text(json.dumps({"ceiling_h": 10, "authorised": "test"}))
    out = tmp_path / "out.json"
    rc = g.main([str(out), "0", estimate, "SA", str(q)], ceiling_file=str(ceil))
    return rc, json.loads(out.read_text())


DONE = {"id": "SA-a", "status": "PASS", "started_at": "2026-12-13T10:00:00+00:00", "finished_at": "2026-12-13T11:00:00+00:00"}


def test_a_readable_queue_under_the_ceiling_is_admitted(tmp_path):
    rc, res = run(tmp_path, [DONE])
    assert rc == 0 and res["status"] == "COMPLETE" and res["used_h"] == pytest.approx(1.0 + res["peer_margin_h"], abs=0.01)


@pytest.mark.parametrize("queue", [{}, {"entries": [DONE]}, "text", 3])
def test_a_queue_that_is_not_a_list_of_entries_is_not_zero_hours(tmp_path, queue):
    rc, res = run(tmp_path, queue)
    assert rc != 0 and res["status"] == "FAILED" and res["unreadable"]


def test_an_entry_that_started_and_never_finished_refuses(tmp_path):
    rc, res = run(tmp_path, [DONE, {"id": "SA-b", "status": "FAILED", "started_at": "2026-12-13T10:00:00+00:00"}])
    assert rc != 0 and res["status"] == "FAILED" and res["started_without_finish"]


@pytest.mark.parametrize("estimate", ["-1", "nan", "inf"])
def test_the_guard_itself_refuses_an_estimate_that_is_negative_or_not_finite(tmp_path, estimate):
    rc, res = run(tmp_path, [DONE], estimate)
    assert rc != 0 and res["status"] == "FAILED"

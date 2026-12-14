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


def test_stdout_diagnostic_emits_a_verdict_without_a_sidecar(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    q = tmp_path / "q.json"; q.write_text(json.dumps([DONE]))
    ceil = tmp_path / "c.json"; ceil.write_text(json.dumps({"ceiling_h": 10, "authorised": "test"}))
    assert g.main(["-", "0", "1", "SA", str(q)], ceiling_file=str(ceil)) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["status"] == "COMPLETE" and not (tmp_path / "-.tmp").exists()


def test_dev_stdout_emits_failed_verdict_without_sidecar(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    q = tmp_path / "q.json"; q.write_text(json.dumps([DONE]))
    ceil = tmp_path / "c.json"; ceil.write_text(json.dumps({"ceiling_h": 0.1, "authorised": "test"}))
    assert g.main(["/dev/stdout", "0", "1", "SA", str(q)], ceiling_file=str(ceil)) != 0
    res = json.loads(capsys.readouterr().out)
    assert res["status"] == "FAILED" and not Path("/dev/stdout.tmp").exists()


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


@pytest.mark.parametrize("ceiling", ["0", "-1", "nan", "inf", "-inf", "501"])
def test_command_ceiling_is_sane_even_without_authorisation_file(tmp_path, ceiling):
    q = tmp_path / "q.json"; q.write_text(json.dumps([DONE]))
    out = tmp_path / "out.json"
    assert g.main([str(out), ceiling, "1", "SA", str(q)], ceiling_file=str(tmp_path / "missing.json")) != 0
    assert json.loads(out.read_text())["status"] == "FAILED"


@pytest.mark.parametrize("ceiling", ["-1", "nan", "inf", "-inf", "501"])
def test_malformed_command_ceiling_cannot_be_overridden_by_valid_authorisation(tmp_path, ceiling):
    q = tmp_path / "q.json"; q.write_text(json.dumps([DONE]))
    auth = tmp_path / "c.json"; auth.write_text(json.dumps({"ceiling_h": 10, "authorised": "test"}))
    out = tmp_path / "out.json"
    assert g.main([str(out), ceiling, "1", "SA", str(q)], ceiling_file=str(auth)) != 0
    assert json.loads(out.read_text())["reason"] == "invalid_command_ceiling"


def test_zero_sentinel_with_corrupt_authorisation_fails_closed(tmp_path):
    q = tmp_path / "q.json"; q.write_text(json.dumps([DONE]))
    auth = tmp_path / "c.json"; auth.write_text("not-json")
    out = tmp_path / "out.json"
    assert g.main([str(out), "0", "1", "SA", str(q)], ceiling_file=str(auth)) != 0
    assert json.loads(out.read_text())["status"] == "FAILED"


def test_invalid_command_ceiling_on_stdout_still_emits_verdict(tmp_path, capsys):
    q = tmp_path / "q.json"; q.write_text(json.dumps([DONE]))
    assert g.main(["-", "nan", "1", "SA", str(q)], ceiling_file=str(tmp_path / "missing.json")) != 0
    assert json.loads(capsys.readouterr().out)["reason"] == "invalid_command_ceiling"


def test_atomic_write_leaves_no_temporary_verdict(tmp_path):
    rc, _ = run(tmp_path, [DONE])
    assert rc == 0 and not (tmp_path / "out.json.tmp").exists()


def test_unfinished_history_is_not_counted_as_zero(tmp_path):
    rc, res = run(tmp_path, [{"id": "SA-a", "status": "PASS", "history": [{"started_at": DONE["started_at"]}]}])
    assert rc != 0 and res["started_without_finish"]


@pytest.mark.parametrize("queue", [["corrupt", 123, None], [DONE, "corrupt"]])
def test_corrupt_queue_elements_are_not_silently_zero_hours(tmp_path, queue):
    rc, res = run(tmp_path, queue)
    assert rc != 0 and res["status"] == "FAILED" and res["unreadable"]


@pytest.mark.parametrize("auth", [
    {"ceiling_h": 10, "authorised": None},
    {"ceiling_h": True, "authorised": "test"},
    {"ceiling_h": 10, "peer_margin_h": True, "authorised": "test"},
])
def test_invalid_authorisation_types_fail_closed(tmp_path, auth):
    q = tmp_path / "q.json"; q.write_text(json.dumps([DONE]))
    ceiling = tmp_path / "c.json"; ceiling.write_text(json.dumps(auth))
    out = tmp_path / "out.json"
    rc = g.main([str(out), "0", "1", "SA", str(q)], ceiling_file=str(ceiling))
    assert rc != 0 and json.loads(out.read_text())["status"] == "FAILED"

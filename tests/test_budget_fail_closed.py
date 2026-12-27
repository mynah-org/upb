"""The standalone budget wrapper refuses what it cannot count (independent review of 13 December, finding 01)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("upb_budget", ROOT / "standalone" / "budget.py")
budget = importlib.util.module_from_spec(spec); spec.loader.exec_module(budget)


def world(tmp_path, monkeypatch, peer_stdout="[]", peer_rc=0):
    rt = tmp_path / "rt"; (rt / "queues").mkdir(parents=True)
    camp = tmp_path / "campaign.json"; camp.write_text("[]"); (rt / "queues" / "standalone.json").write_text("[]")
    import time
    snap = tmp_path / "peer" / "campaign.json"; snap.parent.mkdir(); snap.write_text("[]"); (snap.parent / "snapshot_at.txt").write_text(f"{int(time.time())}\n")
    ceil = tmp_path / "ceiling.json"; ceil.write_text(json.dumps({"ceiling_h": 10, "authorised": "test"}))
    for k, v in {"UPB_RUNTIME": rt, "UPB_CAMPAIGN_QUEUE": camp, "UPB_PEER_CAMPAIGN_SNAPSHOT": snap, "UPB_PEER_SSH": "peer", "UPB_BUDGET_CEILING": ceil}.items():
        monkeypatch.setenv(k, str(v))
    calls = []

    class R:
        returncode = peer_rc; stdout = peer_stdout; stderr = "cat: no such file"
    monkeypatch.setattr(budget.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), R())[1])
    return rt, camp, calls, tmp_path / "out.json"


def test_a_readable_world_is_admitted_and_the_peer_command_has_no_fallback(tmp_path, monkeypatch):
    rt, camp, calls, out = world(tmp_path, monkeypatch)
    assert budget.main(["0.5", str(out)]) == 0
    assert "echo" not in calls[0][-1] and "||" not in calls[0][-1]            # an unreadable peer history is not turned into an empty one


@pytest.mark.parametrize("estimate", ["-1", "nan", "inf", "-inf"])
def test_an_estimate_that_is_negative_or_not_finite_is_refused(tmp_path, monkeypatch, estimate):
    rt, camp, calls, out = world(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="estimate"):
        budget.main([estimate, str(out)])


def test_a_missing_local_standalone_queue_is_refused(tmp_path, monkeypatch):
    rt, camp, calls, out = world(tmp_path, monkeypatch)
    (rt / "queues" / "standalone.json").unlink()
    with pytest.raises(SystemExit, match="not readable"):
        budget.main(["0.5", str(out)])


def test_a_peer_history_that_cannot_be_read_is_refused(tmp_path, monkeypatch):
    for stdout, rc in (("", 1), ("", 0), ("<html>error</html>", 0), ("{}", 0)):
        rt, camp, calls, out = world(tmp_path / f"w{len(stdout)}{rc}", monkeypatch, peer_stdout=stdout, peer_rc=rc)
        with pytest.raises(SystemExit, match="refused"):
            budget.main(["0.5", str(out)])


def test_a_local_queue_that_is_not_a_list_is_refused(tmp_path, monkeypatch):
    rt, camp, calls, out = world(tmp_path, monkeypatch)
    camp.write_text("{}")
    with pytest.raises(SystemExit, match="not a list"):
        budget.main(["0.5", str(out)])

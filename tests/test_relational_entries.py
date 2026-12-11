"""Entries of the relational shuffled parent: held, guarded, isolated, canary before the parent (pure)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rel", ROOT / "experiments" / "r9" / "next" / "make_relational_entries.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
E = R.entries()


def test_both_entries_are_held_guarded_and_write_only_under_the_staging():
    assert [e["id"] for e in E] == ["R10u-RELP-CANARY", "R10u-RELP-TRAIN"]
    for e in E:
        assert e["status"] == "HELD" and e["held_reason"]
        assert "budget_guard.py" in e["command"] and " 60 " in e["command"]
        assert e["result_file"].startswith(R.G + "/runs/PARENT/") and "test ! -e" in e["preflight"]
        assert "STARTED" in e["fail_statuses"]                       # a marker left at STARTED is a crash, not a result


def test_the_canary_is_a_short_run_that_can_never_pass_as_a_parent():
    canary, train = E
    assert "--stop-at 20" in canary["command"] and canary["pass_statuses"] == ["STOPPED_EARLY"]
    assert "--stop-at" not in train["command"] and train["pass_statuses"] == ["COMPLETE"]
    assert train["depends"] == ["R10u-RELP-CANARY"] and "W2-REL1-CANARY" in canary["command"] and "W2-REL1 " in train["command"]

"""Overnight chain of 2026-12-11/12: nothing starts by itself, every GPU command is guarded, a failed optional
experiment does not stop the lane, and no arm is trained on a parent that did not finish (pure)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("night5", ROOT / "experiments" / "r9" / "next" / "make_night5_entries.py")
N = importlib.util.module_from_spec(spec); spec.loader.exec_module(N)
W1, W2 = N.worker1(), N.worker2()
ALL = W1 + W2
BY = {e["id"]: e for e in ALL}


def test_everything_is_held_and_unique_and_guarded():
    assert len(BY) == len(ALL) and all(e["status"] == "HELD" and e["held_reason"] for e in ALL)
    for e in ALL:
        if any(k in e["command"] for k in ("run_xz_eval.sh", "run_parent_map.sh", "run_wave2_train.sh")) or e["id"].endswith("-GATE"):
            # the ceiling on the command is a fallback: the guard reads the owner's authorisation file (80 h) when it is valid
            assert "budget_guard.py" in e["command"] and (" 80 " in e["command"] or " 60 " in e["command"]), e["id"]
        if "run_acq3_train.sh" in e["command"]:
            assert e["held_reason"].startswith("LEDGER") and "audit_ledger.py gate" in e["preflight"], e["id"]


def test_dependencies_exist_and_the_lane_goes_on_after_a_failure():
    known = set(BY) | {"R10u-RELP-CANARY", "R10r-XZ2-HYBRID-XJ"}
    for e in ALL:
        assert set(e["depends"]) <= known, e["id"]
    for lane in (W1, W2):                                           # each lane is one chain: the first entry of every block accepts any final state of the previous one
        starts = [e for e in lane if e["id"].endswith(("-PARENT",)) or e["id"] in ("R10n-XZS-GATE", "R10n-XJF-GATE") or e["id"].startswith("R10u-FETCH-")]
        assert starts and all("FAILED" in e["allow_dependency_status"] for e in starts)


def test_no_arm_is_trained_on_a_parent_that_did_not_finish_and_holdouts_are_as_declared():
    for g, p in (("R10n-RELS-GATE", "R10u-REL1-PARENT"), ("R10n-RELT-GATE", "R10u-REL2-PARENT"), ("R10n-P2H-GATE", "R10u-P2H-PARENT")):
        assert BY[g]["depends"] == [p] and BY[g]["allow_dependency_status"] == ["PASS"]
    assert "--exclude-donor-segments zˤ,sˤ" in BY["R10n-XZS-R10-HYBRID-XZS-TRAIN"]["command"] and "--exclude-donor-segments zˤ,sˤ" in BY["R10n-XZS-R10-FLAT-XZS-TRAIN"]["command"]
    assert "sˤ:s" not in BY["R10n-XZS-R10-FLAT-XZS-TRAIN"]["command"] and "zˤ:z" not in BY["R10n-XZS-R10-FLAT-XZS-TRAIN"]["command"]
    assert "--exclude-donor-segments zˤ,ðˤ" in BY["R10n-XJF-R10-FLAT-XJ-TRAIN"]["command"] and "W2-FLAT/train/checkpoint_008000.pt" in BY["R10n-XJF-R10-FLAT-XJ-TRAIN"]["command"]
    assert "--seed 20261212" in BY["R10u-P2H-PARENT"]["command"] and "W2-HYBRID-P2" in BY["R10u-P2H-PARENT"]["command"]
    assert "map_relational_free.json" in BY["R10u-REL1-PARENT"]["command"] and "map_relational_bounded.json" in BY["R10u-REL2-PARENT"]["command"]
    for k in ("REL1", "REL2"):
        assert f"/runs/PARENT/W2-{k}/train/checkpoint_008000.pt" in BY[f"R10n-{'RELS' if k == 'REL1' else 'RELT'}-R10-{k}-XZ-TRAIN"]["command"]


def test_no_block_waits_on_an_entry_that_the_ledger_may_hold_for_ever():
    """A ledger-held arm stays HELD when its gate never passes; the worker cascades BLOCKED only through PENDING
    entries. So the first entry of a block may depend on gates, parents and hand-released entries, never on an arm."""
    for e in ALL:
        if not e["held_reason"].startswith("LEDGER"):
            for d in e["depends"]:
                assert d not in BY or not BY[d]["held_reason"].startswith("LEDGER"), (e["id"], d)


def test_held_out_lists_and_margin_lists_agree_exactly():
    """No arm may keep a margin pair on a segment it holds out (the margin would train the held-out contrast)."""
    import shlex
    for e in ALL:
        if "run_acq3_train.sh" not in e["command"]:
            continue
        t = shlex.split(e["command"])
        held = set(t[t.index("--exclude-donor-segments") + 1].split(",")) if "--exclude-donor-segments" in t else set()
        pairs = {p.split(":")[0] for p in t[t.index("--twin-pairs") + 1].split(",")} if "--twin-pairs" in t else set()
        assert not held & pairs, (e["id"], held & pairs)
        want = {"XZ-TRAIN": {"zˤ"}, "XJ-TRAIN": {"zˤ", "ðˤ"}, "XZS-TRAIN": {"zˤ", "sˤ"}, "A4K-TRAIN": set()}
        assert held == next(v for k, v in want.items() if e["id"].endswith(k)), e["id"]

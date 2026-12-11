"""Drift of the atomic <unk> row (ledger NR5-04): the arithmetic, on small vectors. Pure Python."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "r9" / "next"))
import unk_drift as ud  # noqa: E402


class V(list):
    def __sub__(self, o): return V(a - b for a, b in zip(self, o))
    def __mul__(self, o): return V(a * b for a, b in zip(self, o))
    def sum(self): return float(sum(list(self)))


norm = lambda v: math.sqrt(sum(a * a for a in v))                     # noqa: E731
cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / (norm(a) * norm(b))   # noqa: E731
PV = {"z": 2, "s": 3}
AV = {"z": 2, "s": 3, "sˤ": 4}
PT = [V([0, 0]), V([1, 0]), V([0, 1]), V([0, -1])]


def test_a_move_towards_the_marked_member_is_measured_along_the_pair_direction():
    at = [V([0, 0]), V([1, 2]), V([0, 1.5]), V([0, -1]), V([0, 3])]       # <unk> moved by (0, 2); sˤ - s = (0, 4)
    r = ud.report(PV, PT, AV, at, ["zˤ"], [("sˤ", "s")], cos, norm)
    assert r["status"] == "COMPLETE" and r["unk"]["move"] == 2.0 and r["pairs"][0]["unk_move_along_marked_minus_plain"] == 2.0
    assert r["mean_move_towards_marked"] == 2.0 and r["new_rows_in_arm"] == ["sˤ"]
    assert r["pairs"][0]["unk_cosine_marked_after"] > r["pairs"][0]["unk_cosine_marked_before"]
    away = [V([0, 0]), V([1, -2]), V([0, 1.5]), V([0, -1]), V([0, 3])]
    assert ud.report(PV, PT, AV, away, ["zˤ"], [("sˤ", "s")], cos, norm)["mean_move_towards_marked"] == -2.0


def test_the_move_is_read_against_the_typical_row():
    at = [V([0, 0]), V([1, 2]), V([0, 2]), V([0, -1]), V([0, 3])]       # z moved by 1, s by 0: median of shared rows = 1
    r = ud.report(PV, PT, AV, at, ["zˤ"], [("sˤ", "s")], cos, norm)
    assert r["unk"]["median_move_of_shared_rows"] == 1.0 and r["unk"]["move_relative_to_median"] == 2.0 and r["unk"]["shared_rows"] == 2


def test_a_held_out_segment_with_a_row_or_no_readable_pair_fails():
    at = [V([0, 0]), V([1, 2]), V([0, 1.5]), V([0, -1]), V([0, 3])]
    assert ud.report(PV, PT, AV, at, ["sˤ"], [("sˤ", "s")], cos, norm)["status"] == "FAILED"
    r = ud.report(PV, PT, AV, at, ["zˤ"], [("zˤ", "z")], cos, norm)
    assert r["status"] == "FAILED" and r["pairs"][0]["status"] != "ok" and r["mean_move_towards_marked"] is None


def test_rows_refuses_another_arm_and_a_table_of_the_wrong_size():
    import pytest

    class T:
        def __init__(self, n): self.shape = (n, 2)
        def double(self): return self
    with pytest.raises(ValueError):
        ud.rows({"cpe_config": {"arm": "flat_v2"}}, "raw")
    with pytest.raises(ValueError):
        ud.rows({"cpe_config": {"arm": "atomic_fixed", "atomic_vocab": ["z"]}, "cpe": {"atomic.weight": T(5)}}, "raw")
    with pytest.raises(ValueError):
        ud.rows({"cpe_config": {"arm": "atomic_fixed", "atomic_vocab": ["z"]}, "cpe": {"atomic.weight": T(3)}, "ema": {}}, "ema")
    v, t = ud.rows({"cpe_config": {"arm": "atomic_fixed", "atomic_vocab": ["z"]}, "cpe": {"atomic.weight": T(3)}}, "raw")
    assert v == {"z": 2}


def test_without_shared_rows_there_is_no_typical_move_to_read_against():
    at = [V([0, 0]), V([1, 2]), V([0, 1]), V([0, 3])]
    r = ud.report({"a": 2}, [V([0, 0]), V([1, 0]), V([5, 5])], {"s": 2, "sˤ": 3}, at, ["zˤ"], [("sˤ", "s")], cos, norm)
    assert r["status"] == "FAILED" and any("no typical row" in p for p in r["problems"])
    same = [V([0, 0]), V([1, 2]), V([0, 1]), V([0, -1]), V([0, 3])]     # shared rows that did not move at all: median 0
    assert ud.report(PV, PT, AV, same, ["zˤ"], [("sˤ", "s")], cos, norm)["status"] == "FAILED"


def test_a_geminate_or_stressed_row_of_the_held_out_segment_is_a_row_of_it():
    at = [V([0, 0]), V([1, 2]), V([0, 1.5]), V([0, -1]), V([0, 3]), V([1, 1])]
    for extra in ("zˤː", "ˈzˤ"):
        r = ud.report(PV, PT, {**AV, extra: 5}, at, ["zˤ"], [("sˤ", "s")], cos, norm)
        assert r["status"] == "FAILED" and any("not held out" in p for p in r["problems"])

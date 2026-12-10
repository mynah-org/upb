"""Reuse readout: the deletion column and missing values (defect found 2026-12-10: a key the scorer never writes
was read, so every table printed `del 0.000`)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "reuse_table", Path(__file__).resolve().parents[1] / "experiments" / "r9" / "acq" / "reuse" / "reuse_table.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
C = "upb_true_cfg2"


def test_deletion_rate_comes_from_count_and_reference_length():
    items = [{"condition": C, "per": 0.5, "del": 2, "n": 10, "sub": 3, "ins": 0},
             {"condition": C, "per": 0.1, "del": 0, "n": 20, "sub": 2, "ins": 0},
             {"condition": "upb_null_cfg2", "per": 1.0, "del": 9, "n": 9}]
    assert rt.content_summary(items, C) == "  zipa PER 0.300 del 0.100 (n=2)"


def test_missing_values_are_reported_not_averaged_as_zero():
    items = [{"condition": C, "per": 0.4, "del": 4, "n": 10}, {"condition": C, "per": None, "del": 0, "n": 0},
             {"condition": C, "per": 0.2, "n": 10}]
    assert rt.content_summary(items, C) == "  zipa PER 0.400 del 0.400 (n=1, 2 not measured)"
    assert rt.content_summary(items[1:2], C) == "  zipa not measured (1 items)"
    assert rt.content_summary([], C) == ""

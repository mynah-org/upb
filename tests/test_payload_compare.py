"""Strict comparison of run payloads (v3/payload_compare.py deep_diff): no key of either side may stay uncompared
(operations review 2026-12-10, LO-12: the first comparator iterated the nested optimiser keys of one side only)."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parents[1]
PATH = next(p for p in (HERE / "experiments" / "r9" / "v3" / "payload_compare.py", HERE / "payload_compare.py") if p.exists())
spec = importlib.util.spec_from_file_location("payload_compare", PATH)
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def payload():
    return {"step": 6, "model": {"w": torch.arange(4.0)}, "optimizer": {"state": {0: {"step": torch.tensor(6.0), "exp_avg": torch.ones(2)}}, "param_groups": [{"lr": 1e-5, "params": [0]}]},
            "rng_python": (3, (1, 2), None), "config": {"out": "/a", "seed": 1, "options": {"steps": 6}}, "ema": None}


def test_identical_payloads_have_no_difference_and_run_naming_fields_can_be_ignored():
    a, b = payload(), payload()
    b["config"]["out"] = "/b"
    assert pc.deep_diff(a, b, ignore={"config.out"}) == []
    assert pc.deep_diff(a, b) == ["config.out: '/a' against '/b'"]


@pytest.mark.parametrize("name", ["extra_nested_optimizer_key", "missing_nested_key", "tensor_value", "tensor_dtype", "tensor_shape", "list_length",
                                  "tuple_leaf", "type_change", "extra_top_level_key", "none_against_value", "int_key_against_missing"])
def test_every_kind_of_difference_is_reported(name):
    a, b = payload(), payload()
    if name == "extra_nested_optimizer_key":
        b["optimizer"]["state"][0]["max_exp_avg_sq"] = torch.zeros(2)          # the case the first comparator missed
    elif name == "missing_nested_key":
        del b["optimizer"]["state"][0]["exp_avg"]
    elif name == "tensor_value":
        b["model"]["w"] = b["model"]["w"] + 1e-7
    elif name == "tensor_dtype":
        b["model"]["w"] = b["model"]["w"].double()
    elif name == "tensor_shape":
        b["model"]["w"] = b["model"]["w"][:3]
    elif name == "list_length":
        b["optimizer"]["param_groups"].append({})
    elif name == "tuple_leaf":
        b["rng_python"] = (3, (1, 9), None)
    elif name == "type_change":
        b["step"] = 6.0
    elif name == "extra_top_level_key":
        b["clip_stats"] = {}
    elif name == "none_against_value":
        b["ema"] = {}
    elif name == "int_key_against_missing":
        b["optimizer"]["state"][1] = {}
    assert pc.deep_diff(a, b), name
    assert pc.deep_diff(b, a), name                                           # symmetric: either side's extra is seen

"""Pure helper contracts for experiments/s1/build_dose.py."""
import importlib.util
import sys
import types
from pathlib import Path


BUILD = Path(__file__).resolve().parents[1] / "experiments" / "s1" / "build_dose.py"


def load_builder():
    stit = types.ModuleType("stit")
    stit.receipt = types.ModuleType("stit.receipt")
    stit.select = types.ModuleType("stit.select")
    old = {name: sys.modules.get(name) for name in ("stit", "stit.receipt", "stit.select")}
    sys.modules.update({"stit": stit, "stit.receipt": stit.receipt, "stit.select": stit.select})
    try:
        spec = importlib.util.spec_from_file_location("build_dose_helpers", BUILD)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, value in old.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def test_source_receipt_hash_helpers_fail_closed_on_empty_or_malformed_records():
    builder = load_builder()
    assert builder.source_sha_problem("A" * 64, "A" * 64) is None
    for recorded, parsed in ((None, None), ("", ""), (None, "A" * 64), ("A" * 64, None)):
        assert builder.source_sha_problem(recorded, parsed)
    assert builder.recorded_source_sha({"sources": [{"sha256": "A" * 64}]}) == "A" * 64
    for receipt in ({}, {"sources": []}, {"sources": None}, {"sources": [None]}, {"sources": [{"name": "x"}]}):
        assert builder.recorded_source_sha(receipt) is None

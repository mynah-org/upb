"""Strict holdout filter (pure Python)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("filter_holdout", Path(__file__).parents[1] / "experiments/r9/v2/filter_holdout.py")
fh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fh)


def test_every_variant_of_the_symbol_counts():
    for ipa in ("baɲo", "baɲːo", "ˈɲoki", "aɲʲa", "soɲ"):
        assert fh.contains(ipa, "ɲ"), ipa
    assert not fh.contains("onjon manjare", "ɲ")          # the n+j sequence is an alias, not the phone
    assert fh.contains("ɡato", "ɡ") and fh.contains("gato", "ɡ") and fh.contains("ˈɡːʷa", "ɡ")
    assert not fh.contains("kato ŋa", "ɡ")

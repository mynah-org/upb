"""Pure tests for the E-F detectors / #319 replay helpers (no audio, no torch)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ef_detectors import clean_strict, endrep_loose4, endrep_strict, percentile


def test_clean_strict_keeps_length_drops_stress():
    assert clean_strict(["p", "ˈ", "a", "ˌ", "ː"]) == ["p", "a", "ː"]


def test_endrep_strict_detects_final_word_repeat():
    ref = ["a", "n", "ˈ", "h", "aʊ", "ə", "r"]
    hyp = ["a", "n", "h", "aʊ", "ə", "r", "a", "n", "h", "aʊ", "ə", "r"]
    # k=6 repeat of ref suffix; stress token in ref sits inside the suffix, so
    # use a stress-free ref for the strict equality definition
    assert endrep_strict(hyp, ["a", "n", "h", "aʊ", "ə", "r"]) == 6
    assert endrep_strict(["x", "y", "z"], ["x", "y", "z"]) is None


def test_endrep_strict_no_false_positive_on_normal():
    assert endrep_strict(["p", "a", "t", "a"], ["p", "a", "t", "a"]) is None


def test_endrep_loose4_requires_four_phones():
    # a 3-phone near-repeat must not fire the loose4 detector
    assert endrep_loose4(["a", "b", "x", "a", "b", "y"], ["a", "b", "x", "a", "b", "y"]) is None
    assert endrep_loose4(["a", "b", "c", "d", "a", "b", "c", "e"],
                         ["a", "b", "c", "d", "a", "b", "c", "d"]) == 4


def test_percentile_linear():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 25) == 5.0
    assert percentile([], 50) is None

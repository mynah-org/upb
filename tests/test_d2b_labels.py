"""Pure tests for D2B label helpers (d2b_labels.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reviews",
                                "20261223_night"))
from d2b_labels import (build_vocab, collapse_greedy, encode_phones,  # noqa: E402
                        phone_error_rate)


def test_vocab_blank_zero_sorted_deterministic():
    v = build_vocab(["ʃ", "a", "a", "ʊ̃"])
    assert v["<pad>"] == 0
    assert v == build_vocab(["ʊ̃", "ʃ", "a"])
    assert set(v) == {"<pad>", "ʃ", "a", "ʊ̃"}


def test_encode_and_oov_fails_closed():
    v = build_vocab(["a", "ʃ"])
    assert encode_phones(["ʃ", "a"], v) == [v["ʃ"], v["a"]]
    try:
        encode_phones(["x"], v)
        raise AssertionError("OOV must raise")
    except KeyError:
        pass


def test_collapse_greedy_blank_and_repeats():
    # 0 1 1 0 2 2 0 1 -> [1, 2, 1]
    assert collapse_greedy([0, 1, 1, 0, 2, 2, 0, 1]) == [1, 2, 1]
    assert collapse_greedy([0, 0, 0]) == []
    assert collapse_greedy([]) == []


def test_per_known_values():
    assert phone_error_rate([1, 2, 3], [1, 2, 3]) == 0.0
    assert phone_error_rate([1, 2, 3], [1, 2]) == 1 / 3
    assert phone_error_rate([1, 2, 3], [1, 9, 3]) == 1 / 3
    assert phone_error_rate([1, 2, 3], [3, 2, 1]) == 2 / 3
    assert phone_error_rate([], []) == 0.0
    assert phone_error_rate([], [1]) == 1.0

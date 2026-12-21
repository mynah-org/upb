"""Pure tests for experiments/prosody/anchored_span.py (Track C v2)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "prosody"))

import pytest  # noqa: E402
from anchored_span import (  # noqa: E402
    AnchoredSpanError, a1_span, a2_span, classify_pair,
    distant_suffix_span, splice_wrong_modifier,
)

HOST = [10, 11, 12, 13, 14, 15, 16, 17]
MOD_INS = [10, 11, 12, 99, 98, 13, 14, 15, 16, 17]  # 2-token insertion at lo=3


def test_classify_insertion():
    al = classify_pair(HOST, MOD_INS)
    assert al.verdict == "INSERTION_2TOK"
    assert al.common_prefix == 3
    assert al.common_suffix == 5
    assert al.mid_host == ()
    assert al.mid_mod == (99, 98)


def test_classify_identical_and_substitution():
    assert classify_pair(HOST, HOST).verdict == "IDENTICAL"
    sub = HOST[:]
    sub[3] = 77
    assert classify_pair(HOST, sub).verdict == "SUBSTITUTION_SPAN"


def test_classify_complex():
    bad = HOST[:3] + [99] + HOST[3:]
    bad[0] = 42
    assert classify_pair(HOST, bad).verdict == "COMPLEX_DIFF"


def test_a1_span_k1_k2_and_bounds():
    al = classify_pair(HOST, MOD_INS)
    assert a1_span(al, 1) == ((3,), (5,))
    assert a1_span(al, 2) == ((3, 4), (5, 6))
    with pytest.raises(AnchoredSpanError):
        a1_span(al, 0)
    with pytest.raises(AnchoredSpanError):
        a1_span(al, 6)  # common suffix is 5


def test_a2_span_segment_final():
    al = classify_pair(HOST, MOD_INS)
    assert a2_span(al) == ((2,), (4,))


def test_non_insertion_refused():
    al = classify_pair(HOST, HOST)
    with pytest.raises(AnchoredSpanError):
        a1_span(al, 1)
    with pytest.raises(AnchoredSpanError):
        a2_span(al)


def test_insertion_at_zero_refused():
    al = classify_pair([1, 2, 3], [9, 8, 1, 2, 3])
    assert al.verdict == "INSERTION_2TOK"
    with pytest.raises(AnchoredSpanError):
        a1_span(al, 1)


def test_distant_suffix_control():
    al = classify_pair(HOST, MOD_INS)
    # lo=3, suffix len 5: start=3+4=7 -> host pos 7, mod pos 9 (in range)
    assert distant_suffix_span(al, 1, 4) == ((7,), (9,))
    # too-short suffix -> None (missing-sample stratum, not a guess)
    short = classify_pair([10, 11, 12, 13], [10, 11, 12, 99, 98, 13])
    assert distant_suffix_span(short, 1, 4) is None


def test_splice_wrong_modifier_roundtrip():
    wrong = splice_wrong_modifier(HOST, 3, [55, 56])
    al = classify_pair(HOST, wrong)
    assert al.verdict == "INSERTION_2TOK"
    assert al.mid_mod == (55, 56)
    with pytest.raises(AnchoredSpanError):
        splice_wrong_modifier(HOST, 3, [55])
    with pytest.raises(AnchoredSpanError):
        splice_wrong_modifier(HOST, 0, [55, 56])


# --- CPE segment substitution path -------------------------------------------
def test_segment_substitution_single_diff():
    from anchored_span import segment_suffix_span, substitution_span
    host = ["a", "b", "xx", "d", "e"]
    mod = ["a", "b", "yy", "d", "e"]
    al = classify_pair(host, mod)
    assert al.verdict == "SUBSTITUTION_SPAN"
    assert substitution_span(al) == (2,)
    assert segment_suffix_span(al, 1) == ((3,), (3,))
    assert segment_suffix_span(al, 2) == ((3, 4), (3, 4))
    with pytest.raises(AnchoredSpanError):
        segment_suffix_span(al, 3)  # past end


def test_segment_substitution_width2_refused():
    from anchored_span import substitution_span
    al = classify_pair(["a", "b", "c", "d"], ["a", "x", "y", "d"])
    with pytest.raises(AnchoredSpanError):
        substitution_span(al)


def test_segment_distant_span_substitution():
    from experiments.prosody.anchored_span import segment_distant_span, AnchoredSpanError
    host = ["a", "b", "c", "d", "e", "f", "g", "h"]
    mod = ["a", "b", "X", "d", "e", "f", "g", "h"]
    al = classify_pair(host, mod)
    assert segment_distant_span(al, 1) == ((6,), (6,))          # diff 2 + gap 4
    assert segment_distant_span(al, 2) == ((6, 7), (6, 7))
    assert segment_distant_span(al, 1, min_gap=1) == ((3,), (3,))
    with pytest.raises(AnchoredSpanError):                       # suffix too short
        segment_distant_span(al, 1, min_gap=6)
    with pytest.raises(AnchoredSpanError):                       # insertion pair: wrong geometry
        hi = classify_pair(["a", "b", "c"], ["a", "b", "x", "y", "c"])
        segment_distant_span(hi, 1)

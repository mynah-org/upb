"""Pure tests for the PT nasal exporter/count/driver (no audio, no model).
Run locally: python3 -m pytest -q reviews/20261217_ptnasal/test_pt_nasal.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import bootstrap_ci
import count_pt
import diag_strata
import pt_nasal_export as E
import run_pt as R

A_TILDE = "ɐ̃"
A = "ɐ"
U_TILDE = "ũ"
U_TILDE_NFD = "ũ"
UTILDE = "ʊ̃"
UTIL = "ʊ"
OTILDE = "õ"
O = "o"
U = "u"


def test_codepoints():
    assert [hex(ord(c)) for c in R.A_TILDE] == ["0x250", "0x303"]
    assert [hex(ord(c)) for c in R.U_TILDE_SEG] == ["0x169"]
    assert [hex(ord(c)) for c in R.U_TILDE_NFD] == ["0x75", "0x303"]
    assert R.CELLS["utilde"]["pos_syms"] == [U_TILDE, U_TILDE_NFD]
    assert count_pt.PAIRS["pt"][0] == (A_TILDE, A)
    assert [hex(ord(c)) for c in count_pt.PAIRS["pt"][1][0]] == ["0x28a", "0x303"]
    assert [hex(ord(c)) for c in count_pt.PAIRS["pt"][3][0]] == ["0xf5"]


def _vocab():
    syms = [A, "u", UTIL, O, "k", "t", "ŋ", U_TILDE]
    return {s: i + 1 for i, s in enumerate(syms)}


def test_tilde_neutral_timing_for_unselected_nasal():
    # UTILDE and OTILDE are count-only (no vocab symbol): they must time by plain base,
    # never abstain the file.
    voc = _vocab()
    assert UTILDE not in voc and OTILDE not in voc
    ids, owner, rules = E.to_ids_neutral(["k", UTILDE, OTILDE, A_TILDE, U_TILDE], voc,
                                         {A_TILDE: A, U_TILDE: U})
    assert ids is not None
    assert ids == [voc["k"], voc[UTIL], voc[O], voc[A], voc["u"]]
    assert owner == [0, 1, 2, 3, 4]
    assert rules.get("nasal_tilde_neutral_base", 0) >= 2


def test_neutral_ids_label_independent():
    voc = _vocab()
    neutral = {A_TILDE: A, U_TILDE: U}
    a = E.to_ids_neutral(["k", A_TILDE, "t"], voc, neutral)
    b = E.to_ids_neutral(["k", A, "t"], voc, neutral)
    assert a[0] == b[0] and a[1] == b[1]
    c = E.to_ids_neutral([U_TILDE, UTILDE], voc, neutral)
    d = E.to_ids_neutral([U, UTIL], voc, neutral)
    assert c[0] == d[0] and c[1] == d[1]


def test_unmappable_non_tilde_fails_closed():
    ids, owner, rules = E.to_ids_neutral(["k", "☃"], _vocab(), {})
    assert ids is None and owner is None


def test_token_plans_nasal_adjacency():
    _pairs, _neutral, member = E.parse_pairs(f"{A_TILDE}:{A},{U_TILDE}:{U}", "pt")
    phones = [["k", A_TILDE, "ŋ", "t"], [A, UTILDE], ["s", U_TILDE]]
    plans = E.token_plans({}, phones, member)
    by_seg = {p["seg"]: p for p in plans}
    assert by_seg[A_TILDE]["next_is_nasal_cons"] is True
    assert by_seg[A_TILDE]["nasal_adjacent_word"] is True
    assert by_seg[A]["next_is_nasal_vowel"] is True       # oral twin before UTILDE
    assert by_seg[A]["nasal_adjacent_word"] is True
    assert by_seg[U_TILDE]["word_final"] is True
    assert by_seg[U_TILDE]["nasal_adjacent_word"] is False  # prev s, no next


def test_count_plan_row_nasal_strata():
    row = {"filename": "f", "language": "pt", "speaker": "sp1"}
    phones = [["k", A_TILDE, "ŋ"], [A, "u"]]
    plans = count_pt.plan_row(row, phones)
    segs = [p["seg"] for p in plans]
    assert segs == [A_TILDE, A, U]  # u is the plain twin of the utilde pair
    assert plans[0]["strata"]["next_is_nasal_cons"] is True
    assert plans[0]["strata"]["nasal_adjacent_word"] is True
    assert plans[1]["strata"]["nasal_adjacent_word"] is False


def test_bootstrap_feature_duplicate_utilde_forms():
    row = {"max_post": {U_TILDE: 0.10, U_TILDE_NFD: 0.50, U: 0.01}, "max_post_floor": 0.001}
    both = bootstrap_ci.feature(row, [U_TILDE, U_TILDE_NFD])
    one = bootstrap_ci.feature(row, [U_TILDE])
    import math
    assert abs(both - (math.log(0.5) - math.log(0.01))) < 1e-12
    assert abs(one - (math.log(0.10) - math.log(0.50))) < 1e-12
    # diag port agrees
    assert abs(diag_strata.feature(row, [U_TILDE, U_TILDE_NFD]) - both) < 1e-12

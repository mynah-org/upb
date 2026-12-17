#!/usr/bin/env python3
"""Pure tests for count_cells.plan_row (no STIT, no audio): run `python3 -m pytest -q <this file>` locally."""
import count_cells as cc


def test_de_prev_classes():
    row = {"language": "de", "speaker": "de-1", "filename": "f1"}
    phones = [["ɪ", "ç"], ["n", "ɑ", "x"]]  # ich after front vowel; ach after back vowel
    plans = cc.plan_row(row, phones)
    assert [(p["seg"], p["prev_word_class"], p["half"]) for p in plans] == [
        ("ç", "vowel_front", cc.half_of("de-1")), ("x", "vowel_back", cc.half_of("de-1"))]
    assert plans[0]["j"] == 1 and plans[1]["j"] == 4
    assert plans[0]["position"] == "final" and plans[1]["position"] == "final"


def test_es_intervocalic_and_utt_prev():
    row = {"language": "es", "speaker": "es-1", "filename": "f2"}
    phones = [["p", "e", "ɾ", "o"], ["β", "a"], ["a", "ð", "e"]]
    plans = cc.plan_row(row, phones)
    by_seg = {p["seg"]: p for p in plans}
    assert by_seg["ɾ"]["strata"]["intervocalic_within_word"] is True
    assert by_seg["β"]["prev_word_seg"] is None and by_seg["β"]["prev_utt_seg"] == "o"
    assert by_seg["β"]["strata"]["postvocalic_utt"] is True
    assert by_seg["ð"]["strata"]["intervocalic_within_word"] is True


def test_utt_initial_lenition():
    row = {"language": "es", "speaker": "es-1", "filename": "f3"}
    plans = cc.plan_row(row, [["b", "a", "ɣ", "o"]])
    b = [p for p in plans if p["seg"] == "b"][0]
    assert b["strata"]["utt_initial"] is True and b["strata"]["word_initial"] is True
    g = [p for p in plans if p["seg"] == "ɣ"][0]
    assert g["strata"]["intervocalic_within_word"] is True


def test_language_gate():
    row = {"language": "de", "speaker": "de-1", "filename": "f4"}
    assert cc.plan_row(row, [["β", "a"]]) == []  # es pair segment in a de row: not planned

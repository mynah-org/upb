#!/usr/bin/env python3
"""Pure tests for contrast_export core (no torch/audio/STIT): `python3 -m pytest -q <this file>` locally."""
import contrast_export as ce

VOC = {"t": 1, "s": 2, "ʃ": 3, "d": 4, "ʒ": 5, "z": 6, "x": 62, "ç": 64, "ɾ": 15, "r": 31,
       "β": 45, "b": 26, "ð": 22, "ɣ": 57, "ɡ": 35, "a": 7, "e": 8, "o": 9, "ɪ": 10}


def test_pair_codepoints():
    pairs, neutral, member = ce.parse_pairs("ç:x,ɾ:r,β:b,ð:d,ɣ:ɡ", "es")
    assert pairs == [("ç", "x"), ("ɾ", "r"), ("β", "b"), ("ð", "d"), ("ɣ", "ɡ")]
    assert [ord(c) for c in "çxɾβðɣɡ"] == [0xE7, 0x78, 0x27E, 0x3B2, 0xF0, 0x263, 0x261]
    assert neutral == {"ç": "x", "ɾ": "r", "β": "b", "ð": "d", "ɣ": "ɡ"}
    assert member["ɾ"] == ("ɾ|r", "marked") and member["r"] == ("ɾ|r", "plain")


def test_neutral_ids_label_independent():
    """Swapping ç<->x (or β<->b) in the phone list must not change ids/owner: timing is label-blind."""
    _, neutral, _ = ce.parse_pairs("ç:x,β:b", "de")
    a = ce.to_ids_neutral(["ɪ", "ç", "a", "β"], VOC, neutral)
    b = ce.to_ids_neutral(["ɪ", "x", "a", "b"], VOC, neutral)
    assert a[0] == b[0] and a[1] == b[1]
    assert a[0] == [VOC["ɪ"], VOC["x"], VOC["a"], VOC["b"]]


def test_unmapped_fails_closed():
    _, neutral, _ = ce.parse_pairs("ç:x", "de")
    ids, owner, rules = ce.to_ids_neutral(["ɪ", "☃"], VOC, neutral)
    assert ids is None and "unmapped" in rules


def test_affricate_equiv_and_length_strip():
    _, neutral, _ = ce.parse_pairs("ç:x", "de")
    ids, owner, rules = ce.to_ids_neutral(["t͡s", "aː"], VOC, neutral)
    assert ids == [VOC["t"], VOC["s"], VOC["a"]] and owner == [0, 0, 1]


def test_window_matches_identity_py():
    # centres far apart: window is centre +-6; close centres clamp at midpoints (identity.window port)
    assert ce.window([10, 30, 90], 1, 200) == (24, 36)
    assert ce.window([10, 16, 90], 1, 200) == (14, 22)
    assert ce.window([None, 5, None], 0, 200) is None
    assert ce.window([None, 5, None], 1, 200) == (0, 11)


def test_token_plans_strata():
    _, _, member = ce.parse_pairs("ɾ:r,β:b", "es")
    row = {"language": "es"}
    plans = ce.token_plans(row, [["p", "e", "ɾ", "o"], ["β", "a"]], member)
    assert [p["seg"] for p in plans] == ["ɾ", "β"]
    assert plans[0]["intervocalic_within_word"] is True and plans[0]["j"] == 2
    assert plans[1]["word_initial"] is True and plans[1]["postvocalic_utt"] is True
    assert plans[1]["prev_utt_seg"] == "o" and plans[1]["prev_word_class"] == "start"


def test_frames_from_path():
    frames = ce.frames_from_path([0, 0, -1, 1, 1, None], [0, 1])
    assert frames == {0: [0, 1], 1: [3, 4]}

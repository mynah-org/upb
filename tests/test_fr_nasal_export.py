import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "fr_nasal_export", ROOT / "experiments/prosody/fr_nasal_export.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp = load()

VOCAB = {"a": 9, "\u0251": 59, "\u0254": 40, "\u025b": 14, "\u0153": 75,
         "t": 6, "s": 20, "\u0283": 38, "\u0292": 65, "z": 30, "n": 11, "m": 12}


def test_pairs_and_neutral_codepoints():
    # nasal vowels are base + combining tilde U+0303 (panel and vocab spelling)
    assert [o for _, o in exp.PAIRS] == ["a", "\u0254", "\u025b", "\u0153"]
    for nasal, oral in exp.PAIRS:
        assert [hex(ord(c)) for c in nasal[1:]] == ["0x303"]
        assert exp.NEUTRAL[nasal] == oral
        assert exp.kind_key_pair(nasal)[0] == "nasal"
        assert exp.kind_key_pair(oral)[0] == "oral"


def test_oral_twin_of_atilde_is_a_not_ascript():
    # this frontend writes the oral twin of ɑ̃ as "a"; key still merges under ɑ
    assert exp.kind_key_pair("a") == ("oral", "\u0251", "\u0251\u0303|a")
    assert exp.kind_key_pair("\u0251\u0303") == ("nasal", "\u0251", "\u0251\u0303|a")
    assert exp.kind_key_pair("\u0251")[2] == "\u0251\u0303|a"


def test_neutral_ids_label_independent():
    # swapping the label under test must not move/retime the token: same ids,
    # same owner, for ɑ̃ and for its oral twin a (and likewise for the others)
    for nasal, oral in exp.PAIRS:
        ids_n, owner_n, _ = exp.to_ids_neutral(["t", nasal, "n"], VOCAB)
        ids_o, owner_o, _ = exp.to_ids_neutral(["t", oral, "n"], VOCAB)
        assert ids_n == ids_o == [VOCAB["t"], VOCAB[oral], VOCAB["n"]]
        assert owner_n == owner_o == [0, 1, 2]


def test_to_ids_unmapped_fails_closed():
    ids, owner, rules = exp.to_ids_neutral(["t", "\u0294"], VOCAB)  # ʔ not in stub vocab
    assert ids is None and owner is None
    assert rules == {"unmapped": "\u0294"}


def test_to_ids_unlength_and_affricate_equiv_share_phone_index():
    ids, owner, rules = exp.to_ids_neutral(["a\u02d0"], VOCAB)
    assert (ids, owner) == ([VOCAB["a"]], [0]) and rules == {"unlength": 1}
    ids, owner, rules = exp.to_ids_neutral(["t\u0361\u0283"], VOCAB)
    assert ids == [VOCAB["t"], VOCAB["\u0283"]] and owner == [0, 0]
    assert rules == {"equiv_position_only": 1}


def test_neutral_phones_replaces_nasal_with_oral_twin_only():
    phones = ["t", "\u0251\u0303", "a", "\u0254\u0303", "\u025b", "\u0153\u0303"]
    assert exp.neutral_phones(phones) == ["t", "a", "a", "\u0254", "\u025b", "\u0153"]


def test_frames_and_spans_ignore_blank_and_group_by_owner():
    frames = exp.frames_from_path([0, 0, -1, 1, 2, -1, 2], [0, 1, 1])
    assert frames == {0: [0, 1], 1: [3, 4, 6]}
    assert exp.spans_of(frames) == {"0": [0, 1], "1": [3, 6]}


def test_plan_row_uses_panel_tokens_and_rejects_mismatch():
    phones_by_word = [["t", "\u0251\u0303"], ["n", "\u0254"]]
    row = {"tokens": [{"j": 1, "seg": "\u0251\u0303", "kind": "nasal", "key": "\u0251"},
                      {"j": 3, "seg": "\u025b", "kind": "oral", "key": "\u025b"},   # mismatch: segmented ɔ
                      {"j": 9, "seg": "a"},                                          # out of range
                      {"j": 0, "seg": "t"}]}                                         # not a pair member
    selected, problems = exp.plan_row(row, phones_by_word)
    assert [t["sym"] for t in selected] == ["\u0251\u0303"]
    assert selected[0]["pair"] == "\u0251\u0303|a" and selected[0]["position"] == "final"
    assert [p["reason"] for p in problems] == ["seg_mismatch", "j_out_of_range", "not_a_pair_member"]


def test_eligible_tokens_exclude_nasal_adjacent_within_word():
    # mirrors count_panels.fr_tokens: neighbours within the same word only
    phones_by_word = [["s", "\u0251\u0303", "n", "a"], ["\u025b\u0303", "t", "\u0153"]]
    toks = exp.eligible_tokens(phones_by_word)
    # ɑ̃ at j1 is followed by n -> excluded; a at j3 preceded by n -> excluded;
    # ɛ̃ at j4 (word-initial, next t) and œ at j6 (prev t) are eligible
    assert [(t["j"], t["sym"], t["kind"]) for t in toks] == [(4, "\u025b\u0303", "nasal"), (6, "\u0153", "oral")]


def test_token_rec_schema_matches_identity_extract_inputs():
    plan = {"j": 5, "sym": "\u0251\u0303", "seg": "\u0251\u0303", "kind": "nasal", "key": "\u0251",
            "pair": "\u0251\u0303|a", "word_index": 2, "position": "final"}
    rec = exp.token_rec("fr_nasal_panel", "reference", "utt1", "utt1.flac", plan, "ok", centre=42)
    assert rec["rec"] == "token" and rec["j"] == 5 and rec["sym"] == "\u0251\u0303"
    assert rec["centre_frame"] == 42 and rec["centre_s"] == 0.84
    frec = exp.file_rec("fr_nasal_panel", "reference", "utt1", "utt1.flac",
                        exp.neutral_phones(["t", "\u0251\u0303"]), "ok")
    # file phones are the neutral sequence identity_extract re-aligns with;
    # the true segment survives only in the token record
    assert frec["phones"] == ["t", "a"] and frec["status"] == "ok"


def test_unlocated_token_rec_has_no_centre():
    plan = {"j": 5, "sym": "\u0153\u0303", "seg": "\u0153\u0303", "kind": "nasal", "key": "\u0153",
            "pair": "\u0153\u0303|\u0153", "word_index": 0, "position": "initial"}
    rec = exp.token_rec("m", "reference", "f", "f.flac", plan, "unlocated")
    assert rec["status"] == "unlocated" and "centre_frame" not in rec

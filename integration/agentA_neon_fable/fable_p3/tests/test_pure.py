#!/usr/bin/env python3
"""Pure-Python contract tests (no torch, no model). Run: python3 tests/test_pure.py"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_iface import metrics  # noqa: E402
from upb_iface.data import DataError, apply_holdout, assign_prompts, holdout_candidates, read_manifest  # noqa: E402
from upb_iface.ipa import (FEATURE_NAMES, SegmentationConfig, UnknownSymbol, active_features, feature_dict,  # noqa: E402
                           phone_string, segment_features, segment_text, segment_word)
from upb_iface.vocab import (MARKER, ContractError, InterfaceVocab, MissingRow, check_word_additivity,  # noqa: E402
                             native_id)

SEP = SegmentationConfig()
ATT = SegmentationConfig(stress="attach")
SEQ = SegmentationConfig(sequential_modifiers=("ː", "ʰ"))


def toy_tokenizer():
    """A small Unigram tokenizer with word-initial variants, multi-phone pieces and gaps."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    pieces = ["<unk>", MARKER, "a", "e", "o", "r", "ɾ", "p", "t", "ˈ", "ː", "ro", "pe",
              MARKER + "p", MARKER + "a", MARKER + "pe", MARKER + "ˈ", "rː", "s", MARKER + "s"]
    tok = Tokenizer(models.Unigram([(p, -float(len(p) == 1) - 1.0) for p in pieces], unk_id=0, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement=MARKER, prepend_scheme="always")
    return tok, len(pieces)


def test_segmentation():
    assert segment_word("pˈerːo", SEP) == ["p", "ˈ", "e", "rː", "o"]
    assert segment_word("pˈerːo", ATT) == ["p", "ˈe", "rː", "o"]
    assert segment_word("pˈerːo", SEQ) == ["p", "ˈ", "e", "r", "ː", "o"]
    assert segment_word("tʰa", SEP) == ["tʰ", "a"] and segment_word("tʰa", SEQ) == ["t", "ʰ", "a"]
    assert segment_word("t͡ʃa", SEP) == ["t͡ʃ", "a"]  # tie bar
    assert segment_word("t‍ʃa", SEP) == ["t‍ʃ", "a"]  # zero-width joiner
    assert segment_word("a˥˩", SEP) == ["a˥˩"]
    assert segment_word("ˈr̝a", SEP) == ["ˈ", "r̝", "a"]  # Czech ř: diacritic stays on its base
    # composed and decomposed input give the same segments
    assert segment_word("ã", SEP) == segment_word(unicodedata.normalize("NFC", "ã"), SEP) == ["ã"]
    assert segment_text("a  b\tc", SEP) == [["a"], ["b"], ["c"]]
    assert segment_text("aga", SegmentationConfig(char_map=(("g", "ɡ"),))) == [["a", "ɡ", "a"]]
    assert segment_text("aga", SEP) == [["a", "g", "a"]]  # nothing is rewritten implicitly


def test_features():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert segment_features("g") == segment_features("ɡ")
    g = feature_dict("ɡ")
    assert g["place_velar"] and g["manner_stop"] and g["voiced"] and g["is_consonant"]
    # distinctions that the earlier pilot lost
    assert active_features("r") != active_features("ɾ")
    assert feature_dict("r")["manner_trill"] and feature_dict("ɾ")["manner_tap"]
    assert active_features("e") != active_features("ɛ") and active_features("o") != active_features("ɔ")
    assert active_features("t") ^ active_features("d") == {"voiced"}
    assert active_features("a") ^ active_features("aː") == {"long"}
    assert active_features("t") ^ active_features("tʰ") == {"aspirated"}
    aff = feature_dict("t͡ʃ")
    assert aff["manner_affricate"] and aff["place_postalveolar"] and not aff["manner_stop"] and not aff["voiced"]
    assert feature_dict("ã")["nasalized"] and feature_dict("ã")["nasalized"]
    tone = feature_dict("a˥˩")
    assert tone["tone_start_5"] and tone["tone_end_1"]
    stress = feature_dict("ˈ")
    assert stress["is_stress"] and stress["stress_primary"] and not stress["is_vowel"]
    assert feature_dict("ˈe")["stress_primary"] and not feature_dict("ˈe")["is_stress"]
    assert feature_dict("a", word_initial=True)["word_initial"] and not feature_dict("a")["word_initial"]
    # height is a thermometer: neighbouring heights share bits
    assert active_features("ɛ") < active_features("e") < active_features("i")
    try:
        segment_features("a€")
    except UnknownSymbol:
        pass
    else:
        raise AssertionError("unknown symbol accepted")
    assert segment_features("€", allow_unknown=True)[FEATURE_NAMES.index("unknown_symbol")] == 1.0
    assert phone_string("pˈerːo, aga") == ["p", "e", "r", "ː", "o", "a", "ɡ", "a"]
    assert phone_string("pˈerːo", keep_length=False) == ["p", "e", "r", "o"]


def test_vocab():
    tok, n = toy_tokenizer()
    texts = ["pˈerːo", "pˈeɾo", "sa", "pero"]
    assert check_word_additivity(tok, texts + ["pˈerːo sa"], SEP) == []
    v = InterfaceVocab.build(texts, tok, n, SEP)
    assert v.rows[MARKER + "p"].native and v.rows[MARKER + "p"].id == tok.token_to_id(MARKER + "p")
    assert v.rows["rː"].native  # a compact segment that already is a pretrained piece
    assert v.rows["ˈ"].id == tok.token_to_id("ˈ")
    assert native_id(tok, "s", True, n) == tok.token_to_id(MARKER + "s")
    # ids of created rows are contiguous after the pretrained table; the pad row is last
    created = [r.id for r in v.created]
    assert created == list(range(n + 1, n + 1 + len(created))) and v.pad_id == v.total_rows - 1
    assert all(r.id < n for r in v.rows.values() if r.native)
    assert v.compact_ids("pˈerːo") == [v.rows[k].id for k in (MARKER + "p", "ˈ", "e", "rː", "o")]
    # order independence and round trip
    v2 = InterfaceVocab.build(list(reversed(texts)), tok, n, SEP)
    assert v.to_json() == v2.to_json()
    again = InterfaceVocab.from_json(json.loads(json.dumps(v.to_json(), ensure_ascii=False)))
    assert again.to_json() == v.to_json()
    again.validate(tok)
    tampered = v.to_json()
    tampered["rows"][0]["id"] += 1
    for bad in (tampered, {**v.to_json(), "schema": "x"}):
        try:
            InterfaceVocab.from_json(bad)
        except ContractError:
            continue
        raise AssertionError("tampered contract accepted")
    try:
        v.compact_ids("ta")  # "t" was not in the contract corpus
    except MissingRow:
        pass
    else:
        raise AssertionError("missing row encoded silently")
    # mixed segmentation: p=0 is exactly the tokenizer, p=1 exactly the compact ids
    rng = random.Random(0)
    assert v.mixed_ids("pˈerːo sa", tok, rng, 0.0)[0] == tok.encode("pˈerːo sa").ids
    assert v.mixed_ids("pˈerːo sa", tok, rng, 1.0)[0] == v.compact_ids("pˈerːo sa")
    assert tok.encode("pero").tokens == [MARKER + "pe", "ro"]  # the toy tokenizer does use multi-phone pieces
    seen = {tuple(v.mixed_ids("pero pero", tok, rng, 0.5)[0]) for _ in range(80)}
    assert len(seen) == 4, seen
    assert v.mixed_ids("pero pero", tok, rng, 0.5)[2] == 2
    # a different tokenizer must be rejected
    from tokenizers import Tokenizer, models, pre_tokenizers
    other = Tokenizer(models.Unigram([(p, -1.0) for p in ["<unk>", MARKER, "a"] + ["x%d" % i for i in range(n - 3)]],
                                     unk_id=0, byte_fallback=False))
    other.pre_tokenizer = pre_tokenizers.Metaspace(replacement=MARKER, prepend_scheme="always")
    try:
        v.validate(other)
    except ContractError:
        pass
    else:
        raise AssertionError("foreign tokenizer accepted")
    # P2 geometry: no segment shares a row with a pretrained piece; language tokens get rows
    p2 = InterfaceVocab.build(texts, tok, n, SEP, reuse_native=False, languages=["es", "it"])
    assert all(not r.native and r.id > n for r in p2.rows.values())
    assert p2.rows["rː"].init_kind == "native" and p2.rows["rː"].init_ids == [tok.token_to_id("rː")]
    assert p2.with_language([5], "es") == [p2.lang_tokens["es"], 5] and p2.pad_id == max(p2.lang_tokens.values()) + 1
    InterfaceVocab.from_json(p2.to_json()).validate(tok)


def test_marker_normaliser_does_not_alias_internal_rows():
    """A normaliser that prepends the marker must not make an internal lookup hit the word-initial row."""
    from tokenizers import normalizers
    tok, n = toy_tokenizer()
    tok.normalizer = normalizers.Prepend(MARKER)
    assert tok.normalizer.normalize_str("s").startswith(MARKER)
    assert native_id(tok, "s", False, n) == tok.token_to_id("s")
    assert native_id(tok, "s", True, n) == tok.token_to_id(MARKER + "s")
    # a segment that exists only as a word-initial piece must not be found for an internal position
    from tokenizers import Tokenizer, models, pre_tokenizers
    pieces = ["<unk>", MARKER, "a", MARKER + "q"]
    t2 = Tokenizer(models.Unigram([(x, -1.0) for x in pieces], unk_id=0, byte_fallback=False))
    t2.pre_tokenizer = pre_tokenizers.Metaspace(replacement=MARKER, prepend_scheme="always")
    t2.normalizer = normalizers.Prepend(MARKER)
    assert native_id(t2, "q", True, len(pieces)) == 3 and native_id(t2, "q", False, len(pieces)) is None


def test_acquisition_plan():
    from upb_iface.acqplan import PlanError, Spec, build_plan, context_class
    spec = Spec.from_json({"name": "es_trill", "target": "r", "twin": "ɾ", "languages": ["es"],
                           "donors": [{"language": "it", "symbol": "rː"}], "transfer_languages": ["pt"]})
    assert spec.locator() == "a" and Spec("v", "e", "ɛ", ("it",)).locator() == "s"
    words = ["pˈero", "kˈaro", "rˈosa", "tˈoro", "mˈaro", "bˈaro", "rˈata", "sˈera", "dˈuro", "pˈura"]

    def rows(prefix, speakers, n, lang, make):
        return [{"filename": f"{prefix}{i}", "audio": f"/a/{prefix}{i}.wav", "language": lang,
                 "speaker": f"{prefix}{speakers[i % len(speakers)]}", "ipa": make(i)} for i in range(n)]

    train = (rows("t", "ABCDE", 120, "es", lambda i: f"la {words[i % 10]} ˈes {words[(i * 3 + 1) % 10]} aki")
             + rows("u", "ABCD", 40, "es", lambda i: f"la pˈeɾa ˈes mˈia {i % 7}".replace(str(i % 7), "si"))
             + rows("d", "AB", 30, "it", lambda i: "il kˈarːo va")
             + rows("r", "ABC", 80, "it", lambda i: "la kˈaza ˈɛ mˈia")
             + rows("p", "AB", 10, "pt", lambda i: "o kˈaro"))
    evals = (rows("e", "XYZ", 60, "es", lambda i: f"la {words[i % 10]} aki")
             + rows("f", "XY", 20, "es", lambda i: "la pˈeɾa aki")
             + rows("g", "XY", 12, "pt", lambda i: "o kˈaro aki")
             + rows("h", "XY", 30, "it", lambda i: "la kˈaza aki"))
    plan = build_plan(train, evals, spec, SEP, replay_rows=60)
    roles, audit = plan["roles"], plan["audit"]
    novel = set(plan["novel_words"])
    assert novel and len(novel) < audit["target_word_types"]
    # no training text contains a reserved word; every novel evaluation row contains only reserved words
    assert not any(set(it["text"].split()) & novel for it in roles["train_target"])
    assert all(it["focus_word"] in novel for it in roles["eval_novel_word"])
    assert all(it["focus_word"] not in novel for it in roles["eval_seen_word"])
    it = roles["train_target"][0]
    assert it["twin"] != it["text"] and it["twin"].replace("ɾ", "r") == it["text"]
    assert it["locator"] != it["text"] and it["control"] not in (None, it["text"], it["twin"])
    d = roles["train_donor"][0]
    assert d["text"] == "il kˈaro va" and d["twin"] == "il kˈaɾo va"  # donor geminate relabelled to the target
    assert all(x["language"] == "it" for x in roles["train_replay"])  # the transfer language is never trained
    assert roles["eval_transfer_target"] and roles["eval_twin"] and audit["dropped"]["train_transfer_language"] == 10
    assert context_class("la kˈaro", SEP, (1, 3)) == "V_V" and context_class("rˈosa", SEP, (0, 0)) == "#_'"
    try:
        build_plan(train, train, spec, SEP)
    except PlanError:
        pass
    else:
        raise AssertionError("speaker overlap accepted")


def test_data():
    rows = [{"filename": f"u{i}", "audio": f"/old/u{i}.wav", "ipa": ipa, "language": "it", "speaker": spk}
            for i, (ipa, spk) in enumerate([("pˈero", "A"), ("sa", "A"), ("pˈerːo", "B"), ("sa ɡa", "B"), ("ta", "C")])]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "m.jsonl"
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        loaded = read_manifest(path, path_map=[("/old/", "/new/")])
        assert loaded[0]["audio"] == "/new/u0.wav" and len(loaded) == 5
        path.write_text(json.dumps({"filename": "x"}) + "\n", encoding="utf-8")
        try:
            read_manifest(path)
        except DataError:
            pass
        else:
            raise AssertionError("incomplete row accepted")
    kept, dropped = assign_prompts(rows, rows, 1)
    assert dropped == ["u4"] and all(k["prompt_filename"] != k["filename"] for k in kept)
    assert {k["filename"]: k["prompt_filename"] for k in kept} == {"u0": "u1", "u1": "u0", "u2": "u3", "u3": "u2"}
    assert assign_prompts(list(reversed(rows)), rows, 1)[0][0]["prompt_filename"] == "u2"  # order independent
    split = apply_holdout(rows, rows, {"rː"}, SEP)
    assert [r["filename"] for r in split["eval_heldout"]] == ["u2"] and split["removed_train_rows"] == 1
    cands = holdout_candidates(rows * 10, SEP, min_count=5, min_support=1)
    assert all(c["min_feature_support"] >= 1 for c in cands)


def test_metrics():
    assert metrics.edit_distance(list("pero"), list("perro")) == 1
    assert metrics.error_rate([(list("abc"), list("abc")), (list("abc"), list("axc"))]) == 1 / 6
    assert metrics.realised_at(list("pero"), list("pedo"), 2) == "d"
    assert metrics.realised_at(list("pero"), list("peo"), 2) is None
    c = metrics.window_concentration([0, 0, 5, 5, 0, 0, 0, 0], 2)
    assert c["share"] == 1.0 and c["start"] == 2 and c["chance"] == 0.25
    assert metrics.window_concentration([1] * 10, 2)["share"] == 0.2
    d = metrics.paired_bootstrap_delta([1.0, 2.0, 3.0], [0.0, 1.0, 2.0])
    assert d["mean_delta"] == 1.0 and d["ci95"] == [1.0, 1.0]
    assert metrics.sign_test_p(10, 10) < 0.01 and metrics.sign_test_p(5, 10) == 1.0


def test_edits():
    from upb_iface import edits
    text = "il pˈero ˈe kˈaro"
    assert edits.canonical(text, SEP) == text
    occ = edits.occurrences(text, SEP, "r")
    assert occ == [(1, 3), (3, 3)]
    assert edits.substitute(text, SEP, occ[0], "ɾ") == "il pˈeɾo ˈe kˈaro"
    assert edits.substitute(text, SEP, occ[1], "rː") == "il pˈero ˈe kˈarːo"
    # the phone index points at the edited phone in the scoring string
    assert phone_string(text)[edits.phone_index(text, SEP, occ[0])] == "r"
    assert phone_string(text)[edits.phone_index(text, SEP, occ[1])] == "r"
    assert edits.phone_index(text, SEP, (1, 1)) is None  # a stress mark has no base phone
    assert edits.base_phone("rː") == "r" and edits.base_phone("ˈ") is None
    assert 0.0 < edits.position_fraction(text, SEP, occ[0]) < edits.position_fraction(text, SEP, occ[1]) < 1.0
    # an edit of a decomposed string is applied to its canonical form
    assert edits.substitute("a\u0303ta", SEP, (0, 1), "d") == "ãda"
    assert json.loads(Path(__file__).resolve().parents[1].joinpath("examples/contrasts.json").read_text())[0]["control"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: PASS")

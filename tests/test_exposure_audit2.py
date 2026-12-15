"""Exposure audit, second version (ledger NCR-06). Pure Python."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "r9" / "next"))
import exposure_audit2 as ea  # noqa: E402
import holdouts  # noqa: E402


def one(rows, segs=("zˤ",), **k):
    return ea.audit({"c": rows}, list(segs), **k)["corpora"]["c"]


def test_segments_are_encoder_segments_not_substrings():
    r = one([{"ipa": "d͡z a z a"}, {"ipa": "a zˤ a"}, {"ipa": "a zˤː a"}], segs=("zˤ", "z"))
    assert r["hits"] == {"zˤ": 2, "z": 1}          # the affricate holds no plain z; the geminate counts with its singleton


def test_every_phone_field_is_scanned_not_the_first():
    r = one([{"ipa": "a z a", "ipa_g2p": "a zˤ a"}])
    assert r["hits"]["zˤ"] == 1 and r["rows_with_a_hit"] == 1


def test_equivalent_spellings_are_exposure_each_under_its_name():
    r = one([{"ipa": "a zˁ a"}, {"ipa": "a zʕ a"}, {"ipa": "a z̙ a"}, {"ipa": "A Zˤ A"}])
    assert r["hits"]["zˤ"] == 4 and r["rows_with_a_hit"] == 4
    assert any("sequence" in k for k in r["hits_by_kind"]) and any("upper case" in k for k in r["hits_by_kind"])


def test_plain_text_is_not_a_hit():
    r = one([{"ipa": "a z a s a", "text": "aza sa"}], orth={"zˤ": "ẓ"})
    assert r["hits"] == {"zˤ": 0} and r["rows_with_a_hit"] == 0


def test_orthography_is_scanned_for_declared_equivalents():
    r = one([{"ipa": "a z a", "text": "aẒa"}], orth={"zˤ": "ẓ"})
    assert r["hits"]["zˤ"] == 1 and r["hits_by_kind"] == {"zˤ in orthography": 1}


def test_an_unread_corpus_or_a_row_without_phones_makes_the_audit_incomplete():
    assert ea.audit({"c": [{"ipa": "a"}]}, ["zˤ"])["complete"] is True
    assert ea.audit({"c": [{"ipa": "a"}]}, ["zˤ"], not_audited=["base model"])["complete"] is False
    assert ea.audit({"c": [{"text": "a"}]}, ["zˤ"])["complete"] is False
    assert ea.audit({"c": []}, ["zˤ"])["complete"] is False


def test_joint_holdout_counts_each_segment_apart():
    r = one([{"ipa": "a ðˤ a zˤ a"}, {"ipa": "ðˤ"}], segs=("zˤ", "ðˤ"))
    assert r["hits"] == {"zˤ": 1, "ðˤ": 2}


def test_declarations_are_checked():
    with pytest.raises(ValueError):
        ea.audit({"c": []}, [])
    with pytest.raises(ValueError):
        ea.audit({"c": []}, ["zˤ"], orth={"sˤ": "ṣ"})


def test_output_feeds_the_holdout_gate():
    a = ea.audit({"parent_training": [{"ipa": "a z a"}], "acquisition_kept": [{"ipa": "a zˁ a"}]}, ["zˤ"])
    assert holdouts.exposure_reasons(a, ["zˤ"])                        # the alternative spelling is exposure: not READY
    b = ea.audit({"parent_training": [{"ipa": "a z a"}], "acquisition_kept": [{"ipa": "a s a"}]}, ["zˤ"])
    assert holdouts.exposure_reasons(b, ["zˤ"]) == []


def test_rows_the_audit_could_not_search_block_the_gate():
    a = ea.audit({"parent_training": [{"ipa": "a z a"}, {"text": "aza"}], "acquisition_kept": [{"ipa": "a s a"}]}, ["zˤ"])
    assert any("without a phone field" in r for r in holdouts.exposure_reasons(a, ["zˤ"]))


def test_the_donor_corpus_is_read_as_the_trainer_keeps_it():
    rows = [{"ipa": "a zˤ a"}, {"ipa": "a zˤː a"}, {"ipa": "a z a", "ipa_g2p": "a zˤ a"}, {"ipa": "a s a"}]
    keep, dropped = ea.kept_rows(rows, ["zˤ"])
    assert dropped == 2 and len(keep) == 2                              # the geminate goes with its singleton, as in the trainer
    a = ea.audit({"parent_training": [{"ipa": "a z a"}], "acquisition_kept": keep}, ["zˤ"])
    assert a["corpora"]["acquisition_kept"]["hits"]["zˤ"] == 1          # what remains: the segment in ANOTHER phone field of a kept row
    assert holdouts.exposure_reasons(a, ["zˤ"])
    clean = ea.audit({"parent_training": [{"ipa": "a z a"}], "acquisition_kept": ea.kept_rows(rows[:2] + rows[3:], ["zˤ"])[0]}, ["zˤ"])
    assert holdouts.exposure_reasons(clean, ["zˤ"]) == []
    assert any("not audited" in r for r in holdouts.exposure_reasons({**clean, "not_audited": ["acquisition_kept"]}, ["zˤ"]))


def test_an_unrelated_capital_does_not_double_the_count():
    r = one([{"ipa": "A zˤ a"}])
    assert r["hits"]["zˤ"] == 1 and r["hits_by_kind"] == {"zˤ": 1}
    r = one([{"ipa": "zˤ Zˤ"}])
    assert r["hits"]["zˤ"] == 2 and r["hits_by_kind"] == {"zˤ": 1, "zˤ (upper case)": 1}


def test_a_decomposed_orthographic_letter_is_one_equivalent_and_no_corpus_is_not_complete():
    import unicodedata
    r = one([{"ipa": "a z a", "text": "zaza"}], orth={"zˤ": unicodedata.normalize("NFD", "ẓ")})
    assert r["hits"]["zˤ"] == 0                                         # the bare z of the decomposed letter is not an equivalent
    assert ea.audit({}, ["zˤ"])["complete"] is False


def test_pharyngealisation_spellings_are_byte_identical_after_generalisation():
    # the regression oracle: canonical ˤ keeps MARKS + sequence, nothing added by the general path
    assert ea.spellings("zˤ") == {
        "zˁ": "zˤ spelled with reversed glottal stop modifier",
        "zˠ": "zˤ spelled with velarised",
        "z̴": "zˤ spelled with tilde overlay",
        "ẓ": "zˤ spelled with dot below",
        "z̙": "zˤ spelled with retracted tongue root",
        "zʕ": "zˤ spelled as the sequence zʕ",
    }
    assert ea.spellings("sˤ")["sʕ"] == "sˤ spelled as the sequence sʕ"


def test_velarised_spelling_from_the_v2_equivalence_class_counts_as_exposure():
    # v2: ˠ (spacing) and U+0334 (combining) are both "velarized" -- t + U+0334 exposes tˠ
    sp = ea.spellings("tˠ")
    assert list(sp) == ["t\u0334"]
    assert "velarized" in sp["t\u0334"]
    r = one([{"ipa": "a t\u0334 a"}], segs=("tˠ",))
    assert r["hits"]["tˠ"] == 1 and r["rows_with_a_hit"] == 1
    # and the other direction: the class is symmetric
    assert list(ea.spellings("t\u0334")) == ["tˠ"]


def test_other_v2_equivalence_classes_and_the_documented_empty_case():
    # syllabic: U+0329 ~ U+030D in COMBINING
    assert list(ea.spellings("a\u0329")) == ["a\u030d"]
    # breathy: ʱ ~ U+0324
    assert list(ea.spellings("bʱ")) == ["b\u0324"]
    # devoiced: U+0325 ~ U+030A
    assert list(ea.spellings("z\u0325")) == ["z\u030a"]
    # modifiers with a single glyph in v2 declare no equivalent: {} (documented limitation)
    assert ea.spellings("tʰ") == {}          # aspirated: spacing only
    assert ea.spellings("a\u0303") == {}     # nasalized: combining only (prefix ᵑ excluded: position differs)
    assert ea.spellings("z") == {}           # unmarked segment: its own key only


def test_cli_refuses_repeated_or_malformed_corpora_and_an_unknown_kept_name(tmp_path):
    m = tmp_path / "m.jsonl"; m.write_text('{"ipa": "a"}\n', encoding="utf-8")
    assert ea.main(["zˤ", str(tmp_path / "o1.json"), f"a={m}", f"a={m}"]) == 2
    assert ea.main(["zˤ", str(tmp_path / "o2.json"), "--kept", "b", f"a={m}"]) == 2
    assert ea.main(["zˤ", str(tmp_path / "o3.json"), str(m)]) == 2
    assert ea.main(["zˤ", str(tmp_path / "o4.json"), "--kept", "a", f"a={m}"]) == 0


def test_the_gate_wants_a_second_version_record_and_the_cli_fails_on_unsearchable_rows(tmp_path):
    old = {"corpora": {"parent_training": {"rows": 5, "hits": {"zˤ": 0}}, "acquisition_kept": {"rows": 5, "rows_without_phone_field": 0, "hits": {"zˤ": 0}}}}
    assert any("second-version" in r for r in holdouts.exposure_reasons(old, ["zˤ"]))
    m = tmp_path / "m.jsonl"; m.write_text('{"text": "aza"}\n', encoding="utf-8")
    assert ea.main(["zˤ", str(tmp_path / "o.json"), f"a={m}"]) == 4
    ok = tmp_path / "k.jsonl"; ok.write_text('{"ipa": "a z a"}\n', encoding="utf-8")
    assert ea.main(["zˤ", str(tmp_path / "o2.json"), "--not-audited", "base model", f"a={ok}"]) == 0      # declared, reported, not a tool failure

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

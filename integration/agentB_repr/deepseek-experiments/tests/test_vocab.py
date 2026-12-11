"""Vocabulary contract: native-row reuse, no silent OOV, stable digest."""
import json

import pytest

from upb_lab.vocab import SegmentVocabulary, audit_vocabulary, build_vocabulary


def test_native_rows_are_reused_and_marks_are_native(sample_tokenizer):
    vocab = build_vocabulary(["ˈperːo aˈra"], "seg_seq", sample_tokenizer, base_size=40)
    # the word marker, the stress mark and the length mark are pretrained rows
    assert vocab.specs["▁"].native
    assert vocab.specs["ˈ"].native
    assert vocab.specs["ː"].native
    assert vocab.rows["p"] == sample_tokenizer.token_to_id("p")


def test_relative_order_is_at_most_one_invented_row_per_new_base(sample_tokenizer):
    vocab = build_vocabulary(["ˈperːo t͡ʃa"], "seg_seq", sample_tokenizer, base_size=40)
    invented = vocab.invented()
    # `t͡ʃ` is native in this fake tokenizer; nothing else should be invented
    assert [spec.key for spec in invented] == []


def test_bundled_scheme_invents_a_row_for_the_bundle(sample_tokenizer):
    vocab = build_vocabulary(["mʲa"], "seg_comp", sample_tokenizer, base_size=40)
    keys = list(vocab.rows)
    assert "mʲ" in keys
    spec = vocab.specs["mʲ"]
    assert not spec.native
    assert spec.init_sources, "an invented row must record the pretrained rows it came from"
    assert spec.init_mode in ("mean", "exact", "fallback")


def test_oov_raises_instead_of_mapping_silently(sample_tokenizer):
    vocab = build_vocabulary(["a"], "seg_seq", sample_tokenizer, base_size=40)
    with pytest.raises(KeyError):
        vocab.ids("b")


def test_ids_are_unique_and_avoid_pad_and_fill(sample_tokenizer):
    vocab = build_vocabulary(["ˈperːo t͡ʃa ˈma ma"], "seg_comp", sample_tokenizer, base_size=40)
    ids = list(vocab.rows.values())
    assert len(ids) == len(set(ids))
    assert vocab.pad_id == 40
    assert all(i != vocab.pad_id for i in ids)
    assert all(i < vocab.n_rows - 1 for i in ids), "symbols must not use the masked-fill row"


def test_serialization_round_trip_and_digest(tmp_path, sample_tokenizer):
    vocab = build_vocabulary(["ˈperːo", "t͡ʃa"], "seg_comp", sample_tokenizer, base_size=40)
    path = tmp_path / "contract.json"
    digest = vocab.save(path)
    loaded = SegmentVocabulary.load(path)
    assert loaded.rows == vocab.rows
    assert loaded.digest() == digest
    # an edited contract must be rejected, not silently accepted
    payload = json.loads(path.read_text())
    payload["rows"]["a"] = payload["rows"]["a"] + 100
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        SegmentVocabulary.load(path)


def test_audit_reports_oov_and_lengths(sample_tokenizer):
    vocab = build_vocabulary(["ˈperːo"], "seg_seq", sample_tokenizer, base_size=40)
    report = audit_vocabulary(vocab, ["ˈperːo", "b"])
    assert report["oov_rate"] > 0
    assert "b" in report["missing_symbols"]
    assert report["word_markers"] == 2


def test_invented_share_is_reported(sample_tokenizer):
    vocab = build_vocabulary(["mʲa"], "seg_comp", sample_tokenizer, base_size=40)
    share = vocab.native_share()
    assert share["symbols"] >= 3
    assert 0.0 <= share["native_share"] <= 1.0
    assert share["invented"] >= 1

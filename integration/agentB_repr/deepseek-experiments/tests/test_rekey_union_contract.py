"""Regression: every B1 condition must draw its ids from the contract the table was expanded for.

Failure reproduced on the real tokenizer (DoReCo eng+bej, C06 / DS1R2): the seg_seq contract had
0 invented rows (table = 4008 rows) while the separately built seg_comp contract had 17, so the
seg_comp condition sent ids 4007 (the masked-fill row) and 4009..4023 (out of range) to the table.
"""
import importlib.util
import random
import sys
from pathlib import Path

import pytest
import torch

from fake_model import FakeTrainable

from upb_lab.model import assert_token_ids, expand_embedding
from upb_lab.sequences import SequenceConfig, sequence_ids
from upb_lab.vocab import build_vocabulary

ROOT = Path(__file__).resolve().parents[1]
TEXTS = ["mʲa pʰa", "ˈperːo", "aˈra bʲa", "tʰa dʲa"]  # bundles with no native row; parts are native


def _rekey():
    spec = importlib.util.spec_from_file_location("rekey_gap", ROOT / "pkgB_rekey" / "rekey_gap.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["rekey_gap"] = module
    spec.loader.exec_module(module)
    return module


def _configs():
    return {name: SequenceConfig(scheme=scheme, control=control) for name, scheme, control in (
        ("seg_seq", "seg_seq", "none"), ("seg_comp", "seg_comp", "none"),
        ("seg_base", "seg_base", "none"), ("scramble", "seg_seq", "scramble"))}


def test_fixture_has_the_failing_shape(sample_tokenizer):
    """The fixture must have the property the CPU preflight fixture lacked (it had 0 invented rows)."""
    seq = build_vocabulary(TEXTS, "seg_seq", sample_tokenizer, 40)
    comp = build_vocabulary(TEXTS, "seg_comp", sample_tokenizer, 40)
    assert len(comp.invented()) > len(seq.invented()) + 1
    assert max(comp.rows.values()) >= max(seq.n_rows, 42) - 1  # the old code path indexes past the table


def test_every_condition_fits_the_expanded_table(sample_tokenizer):
    rekey = _rekey()
    configs = _configs()
    vocab, schemes, _ = rekey.rekey_contract(TEXTS, configs, sample_tokenizer, 40)
    model = FakeTrainable(n_rows=41)
    table, groups = expand_embedding(model, vocab)
    assert set(schemes) == {"seg_seq", "seg_comp", "seg_base"}
    for name, config in configs.items():
        ids = [sequence_ids(text, config, vocab, sample_tokenizer, random.Random(0)) for text in TEXTS]
        report = assert_token_ids(model.flow_lm, ids, where=name)
        assert report["max_id"] < groups["fill_row"]
        out = table(torch.tensor([i for seq in ids for i in seq]))  # the lookup itself
        assert torch.isfinite(out).all()
    # a bundled symbol reads its own row, initialised from its pretrained pieces, not the fill row
    row = vocab.rows["mʲ"]
    assert row != groups["fill_row"] and table.weight[row].abs().sum() > 0


def test_guard_rejects_foreign_and_fill_ids(sample_tokenizer):
    seq = build_vocabulary(TEXTS, "seg_seq", sample_tokenizer, 40)
    comp = build_vocabulary(TEXTS, "seg_comp", sample_tokenizer, 40)
    model = FakeTrainable(n_rows=41)
    _, groups = expand_embedding(model, seq)
    foreign = [comp.ids(text) for text in TEXTS]
    with pytest.raises(IndexError):
        assert_token_ids(model.flow_lm, foreign, where="foreign contract")
    with pytest.raises(IndexError):
        assert_token_ids(model.flow_lm, [[groups["fill_row"]]], where="fill row")
    assert_token_ids(model.flow_lm, [seq.ids(text) for text in TEXTS], where="own contract")

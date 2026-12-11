"""Arm sequences and, above all, the length-matched structural control."""
import random

from upb_lab.ipa import WORD_START
from upb_lab.sequences import SequenceConfig, scramble, sequence_ids, teacher_ids


def _vocab(sample_tokenizer, texts=("ˈperːo aˈra", "t͡ʃa ˈma")):
    from upb_lab.vocab import build_vocabulary
    return build_vocabulary(list(texts), "seg_seq", sample_tokenizer, base_size=40)


def test_pieces_arm_matches_the_tokenizer(sample_tokenizer):
    ids = sequence_ids("ˈperːo", SequenceConfig(scheme="pieces"), None, sample_tokenizer,
                       random.Random(0))
    assert ids == teacher_ids("ˈperːo", sample_tokenizer)


def test_student_arm_uses_the_contract(sample_tokenizer):
    vocab = _vocab(sample_tokenizer)
    ids = sequence_ids("ˈperːo", SequenceConfig(scheme="seg_seq"), vocab, sample_tokenizer,
                       random.Random(0))
    assert ids == [vocab.rows[k] for k in vocab.keys("ˈperːo")]


def test_scramble_preserves_length_markers_and_marginal(sample_tokenizer):
    vocab = _vocab(sample_tokenizer)
    ids = sequence_ids("ˈperːo aˈra", SequenceConfig(scheme="seg_seq"), vocab, sample_tokenizer,
                       random.Random(0))
    marker = vocab.rows[WORD_START]
    mixed = scramble(ids, marker, random.Random(1))
    assert len(mixed) == len(ids)
    assert sorted(mixed) == sorted(ids), "the control keeps the exact symbol multiset"
    assert [i for i, v in enumerate(mixed) if v == marker] == \
           [i for i, v in enumerate(ids) if v == marker]
    assert mixed != ids, "the control must actually permute"


def test_scramble_control_is_reproducible(sample_tokenizer):
    vocab = _vocab(sample_tokenizer)
    cfg = SequenceConfig(scheme="seg_seq", control="scramble")
    a = sequence_ids("ˈperːo", cfg, vocab, sample_tokenizer, random.Random(3))
    b = sequence_ids("ˈperːo", cfg, vocab, sample_tokenizer, random.Random(3))
    assert a == b


def test_seg_base_arm_drops_marks_on_purpose(sample_tokenizer):
    from upb_lab import ipa
    comp = ipa.symbols("ˈperːo", "seg_comp")
    base = ipa.symbols("ˈperːo", "seg_base")
    assert len(base) <= len(comp)
    assert "ː" not in base and "rː" not in base
    assert set(base) != set(comp), "the base arm must lose the length mark entirely"
    from upb_lab.features import features_of_key
    assert features_of_key("r")["long"] == 0.0


def test_mixed_arm_is_per_word(sample_tokenizer):
    vocab = _vocab(sample_tokenizer)
    cfg = SequenceConfig(scheme="mixed", mixed_probability=0.5, compact_scheme="seg_seq")
    seq = sequence_ids("ˈperːo aˈra t͡ʃa", cfg, vocab, sample_tokenizer, random.Random(0))
    pieces_only = teacher_ids("ˈperːo aˈra t͡ʃa", sample_tokenizer)
    assert seq != pieces_only


def test_unknown_scheme_raises(sample_tokenizer):
    try:
        sequence_ids("a", SequenceConfig(scheme="nope"), _vocab(sample_tokenizer), sample_tokenizer,
                     random.Random(0))
    except ValueError:
        return
    raise AssertionError("unknown scheme must raise")

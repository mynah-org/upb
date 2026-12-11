"""Text -> id sequences for every interface arm, including the controls.

The trainer, the evaluator and the audits all call :func:`sequence_ids`; there
is exactly one implementation of "what ids does the student see".

Arms
----
``pieces``      the pretrained SentencePiece tokenization (teacher / baseline)
``seg_seq``     word marker + stress + base + one symbol per modifier
``seg_comp``    word marker + stress + bundled segment (canonical compact)
``seg_base``    word marker + stress + base only -- modifiers dropped on purpose
``mixed``       per word, ``p`` of keeping the compact scheme and 1-p the pieces
``scramble``    the ``seg_seq``/``seg_comp`` ids with the non-marker symbols
                permuted: same length, same symbol marginal, word markers in
                place, *order destroyed*.  This is the length-matched structural
                control the earlier campaign never ran.
``teacher_pieces_at_len``  the pretrained pieces plus ``k`` filler tokens, used
                only by the rekey audit to separate prefix length from content.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .ipa import WORD_START, normalize_ipa, symbols
from .vocab import SegmentVocabulary

STUDENT_SCHEMES = ("seg_seq", "seg_comp", "seg_base")


@dataclass(frozen=True)
class SequenceConfig:
    scheme: str = "seg_seq"  # seg_seq | seg_comp | seg_base | pieces | mixed
    mixed_probability: float = 0.0  # per word, only for scheme == "mixed"
    compact_scheme: str = "seg_seq"  # the compact alternative inside mixed
    control: str = "none"  # none | scramble | identity

    def describe(self) -> dict:
        return {"scheme": self.scheme, "mixed_probability": self.mixed_probability,
                "compact_scheme": self.compact_scheme, "control": self.control}


def _encode(text: str, tokenizer) -> list[int]:
    """Ids from a pocket_tts tokenizer wrapper or a raw ``tokenizers.Tokenizer``."""
    encoded = tokenizer.encode(normalize_ipa(text))
    ids = getattr(encoded, "ids", encoded)
    return [int(i) for i in ids]


def teacher_ids(text: str, tokenizer) -> list[int]:
    return _encode(text, tokenizer)


def _words(text: str) -> list[str]:
    return normalize_ipa(text).split()


def scramble(ids: list[int], marker_id: int, rng: random.Random) -> list[int]:
    """Permute the non-marker ids of one sequence (in place on a copy).

    Word markers stay where they are, so word count, sequence length and the
    symbol marginal are preserved exactly while order is destroyed.
    """
    out = list(ids)
    slots = [i for i, value in enumerate(out) if value != marker_id]
    values = [out[i] for i in slots]
    rng.shuffle(values)
    for i, value in zip(slots, values, strict=True):
        out[i] = value
    return out


def sequence_ids(text: str, config: SequenceConfig, vocab: SegmentVocabulary | None,
                 tokenizer, rng: random.Random) -> list[int]:
    """The id sequence this arm reads for ``text``."""
    if config.scheme == "pieces":
        return teacher_ids(text, tokenizer)
    if vocab is None:
        raise ValueError(f"scheme {config.scheme!r} needs a vocabulary contract")
    if config.scheme == "mixed":
        ids: list[int] = []
        for word in _words(text):
            if rng.random() < config.mixed_probability:
                ids.extend(vocab.ids(word) if config.compact_scheme == vocab.scheme
                           else _relabel(word, config.compact_scheme, vocab, tokenizer))
            else:
                ids.extend(teacher_ids(word, tokenizer))
    elif config.scheme in STUDENT_SCHEMES:
        ids = _relabel(text, config.scheme, vocab, tokenizer)
    else:
        raise ValueError(f"unknown scheme {config.scheme!r}")
    if config.control == "scramble":
        marker_id = vocab.rows.get(WORD_START)
        if marker_id is None:
            raise ValueError("scramble control needs the word-start marker in the vocabulary")
        ids = scramble(ids, marker_id, rng)
    elif config.control not in ("none", "identity"):
        raise ValueError(f"unknown control {config.control!r}")
    return ids


def _relabel(text: str, scheme: str, vocab: SegmentVocabulary, tokenizer) -> list[int]:
    """Ids under ``scheme``; symbols missing from the contract raise.

    ``scheme`` may differ from ``vocab.scheme`` only if every symbol it needs is
    already in the contract (used by the mixed arm, whose vocabulary is the
    union of both schemes).
    """
    if scheme == vocab.scheme:
        return vocab.ids(text)
    out = []
    for key in symbols(text, scheme):
        if key not in vocab.rows:
            raise KeyError(f"symbol {key!r} ({scheme}) is not in the {vocab.scheme} contract")
        out.append(vocab.rows[key])
    return out


def words_with_ids(text: str, config: SequenceConfig, vocab: SegmentVocabulary,
                   tokenizer, rng: random.Random) -> list[tuple[str, list[int], bool]]:
    """Per-word ids and whether that word was relabelled (for the mixed-arm audit)."""
    out = []
    for word in _words(text):
        if config.scheme == "mixed" and rng.random() >= config.mixed_probability:
            out.append((word, teacher_ids(word, tokenizer), False))
        else:
            out.append((word, _relabel(word, config.compact_scheme if config.scheme == "mixed"
                                       else config.scheme, vocab, tokenizer), True))
    return out


def marker_positions(ids: list[int], vocab: SegmentVocabulary) -> list[int]:
    marker_id = vocab.rows.get(WORD_START)
    if marker_id is None:
        return []
    return [i for i, value in enumerate(ids) if value == marker_id]

"""Canonical mixed-segmentation interface shared by training and evaluation."""
from __future__ import annotations

import random
from dataclasses import dataclass

from phonetic_interface import canonical_segments, normalize_ipa


@dataclass
class MixedVocabulary:
    """Serialized mapping from symbolic segment pieces to embedding rows."""

    symbols: dict[str, int]
    native: dict[str, bool]
    base_size: int


def _backend(tokenizer):
    return tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer


def _native_id(tokenizer, symbol: str) -> int | None:
    value = _backend(tokenizer).token_to_id(symbol)
    return None if value is None else int(value)


def _words(text: str) -> list[str]:
    return [word for word in normalize_ipa(text).split() if word]


def _symbols_for_word(word: str) -> list[str]:
    segments = canonical_segments(word)
    return [("▁" if i == 0 else "") + segment for i, segment in enumerate(segments)]


def build_vocabulary(texts: list[str], tokenizer, base_size: int) -> MixedVocabulary:
    symbols: dict[str, int] = {}
    native: dict[str, bool] = {}
    next_id = base_size
    for text in texts:
        for word in _words(text):
            for symbol in _symbols_for_word(word):
                if symbol in symbols:
                    continue
                existing = _native_id(tokenizer, symbol)
                if existing is not None and existing < base_size:
                    symbols[symbol] = existing; native[symbol] = True
                else:
                    symbols[symbol] = next_id; native[symbol] = False; next_id += 1
    return MixedVocabulary(symbols=symbols, native=native, base_size=base_size)


def unigram_ids(text: str, tokenizer) -> list[int]:
    return [int(x) for x in _backend(tokenizer).encode(normalize_ipa(text)).ids]


def mixed_ids(text: str, tokenizer, vocabulary: MixedVocabulary, rng: random.Random,
              compact_probability: float = 0.5) -> tuple[list[int], list[str], int]:
    """Use compact segments per word when all rows are available; otherwise Unigram.

    Encoding each word (rather than each isolated segment) preserves the
    SentencePiece word-start marker. A compact word is rejected atomically if
    one of its segment rows is missing, so no hidden OOV/zero-row supervision
    enters the student sequence.
    """
    ids: list[int] = []
    pieces: list[str] = []
    compact_words = 0
    for word in _words(text):
        symbols = _symbols_for_word(word)
        use_compact = rng.random() < compact_probability and all(s in vocabulary.symbols for s in symbols)
        if use_compact:
            ids.extend(vocabulary.symbols[s] for s in symbols); pieces.extend(symbols); compact_words += 1
        else:
            word_ids = unigram_ids(word, tokenizer)
            ids.extend(word_ids); pieces.extend(_backend(tokenizer).encode(word).tokens)
    return ids, pieces, compact_words

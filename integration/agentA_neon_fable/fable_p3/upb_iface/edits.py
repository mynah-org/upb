"""Segment-level counterfactual edits of an IPA string. Pure Python."""
from __future__ import annotations

from .ipa import SegmentationConfig, phone_string, segment_text


def rejoin(words: list[list[str]]) -> str:
    return " ".join("".join(w) for w in words)


def canonical(text: str, cfg: SegmentationConfig) -> str:
    """The string every variant is derived from, so that 'true' and 'edited' differ only by the edit."""
    return rejoin(segment_text(text, cfg))


def occurrences(text: str, cfg: SegmentationConfig, segment: str) -> list[tuple[int, int]]:
    return [(wi, si) for wi, word in enumerate(segment_text(text, cfg)) for si, s in enumerate(word) if s == segment]


def substitute(text: str, cfg: SegmentationConfig, pos: tuple[int, int], new: str) -> str:
    words = [list(w) for w in segment_text(text, cfg)]
    wi, si = pos
    words[wi][si] = new
    return rejoin(words)


def position_fraction(text: str, cfg: SegmentationConfig, pos: tuple[int, int]) -> float:
    """Where the segment sits in the flat segment sequence, in [0, 1]."""
    words = segment_text(text, cfg)
    before = sum(len(w) for w in words[: pos[0]]) + pos[1]
    total = sum(len(w) for w in words)
    return (before + 0.5) / total


def phone_index(text: str, cfg: SegmentationConfig, pos: tuple[int, int]) -> int | None:
    """Index of the segment's first base phone in ``phone_string(canonical(text))`` (None if it has none)."""
    words = segment_text(text, cfg)
    prefix = rejoin(words[: pos[0]] + [words[pos[0]][: pos[1]]])
    if not phone_string(words[pos[0]][pos[1]], keep_length=False):
        return None
    return len(phone_string(prefix))


def base_phone(segment: str) -> str | None:
    p = phone_string(segment, keep_length=False)
    return p[0] if p else None

"""IPA normalization and segmentation into phonetic symbols.

Independent design for the UPB interface migration.  One implementation is
shared by training, evaluation and every audit; nothing else in this package
re-tokenizes IPA text.

Design decisions (each one is measured by an experiment, not assumed):

* A *segment* is a base phone possibly followed by simultaneous diacritics and
  stress.  Tie bars join the base chain (``t͡ʃ``) because an affricate is one
  segment, not two.
* *Sequential* marks (stress ``ˈˌ``, length ``ːˑ``, tone letters) are separate
  symbols: they are ordered with respect to the segment, and the pretrained
  tokenizer already has native standalone rows for most of them.
* *Simultaneous* marks (``ʰ ʷ ʲ ˠ ˤ ˁ ˞`` and combining marks) are attached to
  the segment.  Two schemes exist for them:
    - ``seg_comp``: attach them to the base key, i.e. one symbol per segment
      (the canonical UPB "compact" scheme);
    - ``seg_seq``: emit them as their own symbols, i.e. one symbol per IPA
      letter (this module's primary scheme).
  Which one keeps more of the pretrained reader is an empirical question
  (pkgB_rekey measures it).
* Word boundaries are a *marker symbol* (``▁``, U+2581), not a phone, and only
  occur at the start of a word.  The pretrained tokenizer does exactly this,
  so no fused ``▁X`` row has to be invented for a segment.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- character classes

WORD_START = "\u2581"  # ▁, the SentencePiece word-start marker

TIE = "\u0361\u035c"  # ͡ ͜
STRESS = "\u02c8\u02cc"  # ˈ ˌ
LENGTH = "\u02d0\u02d1"  # ː ˑ
TONE = "\u02e5\u02e6\u02e7\u02e8\u02e9"  # ˥ ˦ ˧ ˨ ˩
# spacing modifier letters (unicodedata.combining == 0, but they modify the base)
SPACING_MODIFIER = "\u02b0\u02b1\u02b7\u02b2\u02e0\u02e4\u02c1\u02de\u02c0"  # ʰ ʱ ʷ ʲ ˠ ˤ ˁ ˞ ˀ
# IPA letters that must not be folded into ASCII
G_IPA = "\u0261"  # ɡ

_ASCII_FOLD = {"g": G_IPA}


def is_modifier(ch: str) -> bool:
    """A character that modifies the preceding base instead of starting a segment."""
    return unicodedata.combining(ch) != 0 or ch in SPACING_MODIFIER


def is_attachable(ch: str) -> bool:
    """Modifiers plus the sequential marks that belong to the preceding segment.

    Length and tone are *sequential* phonologically, but they still belong to
    the segment they are written on, so they are recorded in ``modifiers`` and
    emitted as separate symbols by ``seg_seq`` (and folded by ``seg_comp``).
    """
    return is_modifier(ch) or ch in LENGTH or ch in TONE


def normalize_ipa(text: str) -> str:
    """NFC, ASCII ``g`` -> IPA ``ɡ``, single spaces, no leading/trailing space.

    The replacement is lossless for IPA: ASCII ``g`` is not an IPA phone
    (the IPA letter is U+0261), and the pretrained tokenizer only has a native
    row for U+0261.
    """
    out = unicodedata.normalize("NFC", text)
    for src, dst in _ASCII_FOLD.items():
        out = out.replace(src, dst)
    return " ".join(out.split())


# --------------------------------------------------------------------------- segment model


@dataclass(frozen=True)
class Segment:
    """One phonetic segment as it occurs in a word."""

    base: str  # base phone, tie-bar chains joined ("t͡ʃ"), no diacritics
    modifiers: tuple[str, ...]  # simultaneous modifiers, in source order
    stress: str  # "" | "ˈ" | "ˌ" | "ˈˌ" (rare)
    word_initial: bool
    index: int  # segment index inside the word

    @property
    def bundled(self) -> str:
        """The segment as one key: base + modifiers (the compact scheme)."""
        return self.base + "".join(self.modifiers)

    @property
    def raw(self) -> str:
        return self.stress + self.bundled

    def label(self) -> str:
        return f"{self.raw}@{'W' if self.word_initial else 'I'}{self.index}"


@dataclass
class Word:
    text: str
    segments: list[Segment] = field(default_factory=list)


def parse_word(word: str) -> list[Segment]:
    """Split one word (no whitespace) into segments."""
    segs: list[Segment] = []
    pending_stress = ""
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if ch in STRESS:
            pending_stress += ch
            i += 1
            continue
        if ch in TIE:
            raise ValueError(f"tie bar without a base in {word!r} at {i}")
        if ch in LENGTH or ch in TONE:
            # a length/tone mark without a preceding base: keep it as its own
            # pseudo-segment so nothing is silently dropped (audits count these)
            segs.append(Segment(base=ch, modifiers=(), stress=pending_stress,
                                word_initial=not segs, index=len(segs)))
            pending_stress = ""
            i += 1
            continue
        # base, possibly a tie-bar chain
        base = ch
        i += 1
        while i + 1 < n and word[i] in TIE:
            base += word[i] + word[i + 1]
            i += 2
        mods: list[str] = []
        while i < n and is_attachable(word[i]):
            mods.append(word[i])
            i += 1
        segs.append(
            Segment(
                base=base,
                modifiers=tuple(mods),
                stress=pending_stress,
                word_initial=not segs,
                index=len(segs),
            )
        )
        pending_stress = ""
    if pending_stress:
        # trailing stress: emit as its own segment rather than dropping it
        segs.append(Segment(base=pending_stress, modifiers=(), stress="",
                            word_initial=not segs, index=len(segs)))
    return segs


def parse_words(text: str) -> list[list[Segment]]:
    return [parse_word(w) for w in normalize_ipa(text).split()]


def segments(text: str) -> list[Segment]:
    return [s for w in parse_words(text) for s in w]


# --------------------------------------------------------------------------- symbol schemes

SCHEMES = ("seg_seq", "seg_comp", "seg_base", "seg_seq_fused", "seg_comp_fused")


def base_scheme(scheme: str) -> str:
    """Strip the ``_fused`` word-initial style."""
    return scheme[: -len("_fused")] if scheme.endswith("_fused") else scheme


def is_fused(scheme: str) -> bool:
    """``fused``: the word marker is glued to the word's first symbol (``▁p``).

    That is the style the canonical UPB compact scheme used.  It needs one
    pretrained row per word-initial symbol, and most of those rows do not exist
    in the IPA tokenizer -- which is why this package's default is to emit the
    marker as its own symbol.
    """
    return scheme.endswith("_fused")


def _word_symbols(word: list[Segment], style: str) -> list[str]:
    out: list[str] = []
    for seg in word:
        if seg.stress:
            out.append(seg.stress)
        out.append(seg.base)
        if style == "seg_seq":
            out.extend(seg.modifiers)
        elif style == "seg_comp" and seg.modifiers:
            out[-1] = out[-1] + "".join(seg.modifiers)
    return out


def symbols(text: str, scheme: str = "seg_seq") -> list[str]:
    """The symbol sequence for ``text`` under ``scheme``.

    ``seg_seq``   word marker, then per segment: stress, base, one symbol per
                  modifier (the default: every symbol is an IPA unit)
    ``seg_comp``  word marker, then per segment: stress + bundled segment
                  (the canonical UPB "compact" scheme)
    ``seg_base``  modifiers dropped on purpose (the information-losing control)
    ``*_fused``   the word marker is glued to the word's first symbol instead of
                  being its own symbol (the canonical word-initial style; needs
                  a pretrained row per word-initial symbol)
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    style, fused = base_scheme(scheme), is_fused(scheme)
    out: list[str] = []
    for word in parse_words(text):
        if not word:
            continue
        keys = _word_symbols(word, style)
        if fused:
            keys[0] = WORD_START + keys[0]
        else:
            keys.insert(0, WORD_START)
        out.extend(keys)
    return out


def symbol_roles(text: str, scheme: str = "seg_seq") -> list[str]:
    """Role of every symbol in ``symbols(text, scheme)``: marker/stress/base/modifier."""
    if scheme not in SCHEMES:
        raise ValueError(scheme)
    style, fused = base_scheme(scheme), is_fused(scheme)
    roles: list[str] = []
    for word in parse_words(text):
        if not word:
            continue
        keys: list[str] = []
        for seg in word:
            if seg.stress:
                keys.append("stress")
            keys.append("base")
            if style == "seg_seq":
                keys.extend("modifier" for _ in seg.modifiers)
        if fused:
            keys[0] = "marker+first"
        else:
            keys.insert(0, "marker")
        roles.extend(keys)
    return roles


def word_initial_positions(text: str, scheme: str = "seg_seq") -> list[int]:
    """Indices of the marker symbols (which are the only word-initial symbols)."""
    return [i for i, r in enumerate(symbol_roles(text, scheme)) if r == "marker"]


# --------------------------------------------------------------------------- corpus audit


def inventory(texts: list[str]) -> dict:
    """Count bases, modifiers and segments.  Deterministic, used by the audits."""
    bases: dict[str, int] = {}
    bundles: dict[str, int] = {}
    mods: dict[str, int] = {}
    n_words = n_segments = 0
    for text in texts:
        for word in parse_words(text):
            n_words += 1
            for seg in word:
                n_segments += 1
                bases[seg.base] = bases.get(seg.base, 0) + 1
                bundles[seg.bundled] = bundles.get(seg.bundled, 0) + 1
                for m in seg.modifiers:
                    mods[m] = mods.get(m, 0) + 1
    return {
        "words": n_words,
        "segments": n_segments,
        "bases": dict(sorted(bases.items(), key=lambda kv: (-kv[1], kv[0]))),
        "bundles": dict(sorted(bundles.items(), key=lambda kv: (-kv[1], kv[0]))),
        "modifiers": dict(sorted(mods.items(), key=lambda kv: (-kv[1], kv[0]))),
    }

"""Anchored-span alignment for insertion-type minimal pairs (Track C v2).

Pure token-list logic, no torch/numpy. Implements the Neon #18
Stage-1 protocol geometry (reviews/20261220_trackc/):

- classify_pair(host, mod): common prefix/suffix structure.
  INSERTION_2TOK pairs (host + 2 tokens inserted at a unique point)
  form PRIMARY_PURE_INS2; COMPLEX_DIFF pairs are excluded from the
  primary stratum (reported, never silently aligned).
- a1_span / a2_span: suffix-anchored (A1) and segment-final (A2)
  position mappings between host and mod coordinates.
- splice_wrong_modifier(host, lo, wrong_tokens): build the
  same-host synthetic wrong-modifier donor token sequence.

All refusals are explicit (AnchoredSpanError); nothing falls back
to a guessed alignment. Polarity (inserted tokens follow the base
segment token) is structural here: the insertion point lo is by
construction the first differing index, so host[lo-1] is the base
segment's last token. Callers assert phonetic polarity per pair.
"""
from __future__ import annotations

from dataclasses import dataclass


class AnchoredSpanError(ValueError):
    pass


@dataclass(frozen=True)
class PairAlignment:
    verdict: str          # IDENTICAL | INSERTION_2TOK | COMPLEX_DIFF | SUBSTITUTION_SPAN
    common_prefix: int    # first differing index lo
    common_suffix: int
    mid_host: tuple       # host tokens between prefix and suffix
    mid_mod: tuple        # mod tokens between prefix and suffix
    len_host: int
    len_mod: int


def classify_pair(host_tokens, mod_tokens) -> PairAlignment:
    a, b = list(host_tokens), list(mod_tokens)
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a) - p, len(b) - p) and a[len(a) - 1 - s] == b[len(b) - 1 - s]:
        s += 1
    mid_a = tuple(a[p: len(a) - s if s else len(a)])
    mid_b = tuple(b[p: len(b) - s if s else len(b)])
    if not mid_a and not mid_b:
        verdict = "IDENTICAL"
    elif not mid_a and len(mid_b) == 2:
        verdict = "INSERTION_2TOK"
    elif len(a) == len(b):
        verdict = "SUBSTITUTION_SPAN"
    else:
        verdict = "COMPLEX_DIFF"
    return PairAlignment(verdict, p, s, mid_a, mid_b, len(a), len(b))


def _require_insertion(al: PairAlignment) -> int:
    if al.verdict != "INSERTION_2TOK":
        raise AnchoredSpanError(
            f"anchored spans require INSERTION_2TOK, got {al.verdict}")
    lo = al.common_prefix
    if lo < 1:
        raise AnchoredSpanError("insertion at position 0: no base segment token before it")
    if al.common_suffix < 1:
        raise AnchoredSpanError("no common suffix token after insertion (A1/A2 undefined)")
    return lo


def a1_span(al: PairAlignment, k: int = 1):
    """Suffix-anchored mapping: (host_positions, mod_positions).

    Host positions lo..lo+k-1 (first suffix tokens) <- mod positions
    lo+2..lo+1+k. k must be >= 1 and within the common suffix.
    """
    lo = _require_insertion(al)
    if k < 1:
        raise AnchoredSpanError("k must be >= 1")
    if k > al.common_suffix:
        raise AnchoredSpanError(
            f"k={k} exceeds common suffix length {al.common_suffix}")
    host_pos = tuple(range(lo, lo + k))
    mod_pos = tuple(range(lo + 2, lo + 2 + k))
    return host_pos, mod_pos


def a2_span(al: PairAlignment):
    """Segment-final mapping: ((host_lo_minus_1,), (mod_lo_plus_1,)).

    Host base segment-final token <- donor segment-final inserted
    token. Mid/late layers only (enforced by caller gates).
    """
    lo = _require_insertion(al)
    return (lo - 1,), (lo + 1,)


def substitution_span(al: PairAlignment):
    """Single-segment substitution (CPE segment path): the one differing index.

    UPB-native evaluator prefills CPE segment embeddings segmented per
    symbol by the encoder segmenter, so minimal pairs are equal-length
    with one differing SEGMENT (measured 35/35 pairs). Returns
    (diff_index,). Refuses width != 1 / non-contiguous.
    """
    if al.verdict != "SUBSTITUTION_SPAN":
        raise AnchoredSpanError(
            f"substitution span requires SUBSTITUTION_SPAN, got {al.verdict}")
    width = al.len_host - al.common_prefix - al.common_suffix
    if width != 1:
        raise AnchoredSpanError(f"diff width {width} != 1 (not a primary substitution pair)")
    return (al.common_prefix,)


def segment_suffix_span(al: PairAlignment, k: int = 1):
    """Suffix-anchored positions for equal-length substitution pairs:
    first k segment positions after the diff (identical indices both sides)."""
    (d,) = substitution_span(al)
    if k < 1:
        raise AnchoredSpanError("k must be >= 1")
    if d + k >= al.len_host:
        raise AnchoredSpanError(f"k={k} reaches past last segment (diff at {d}, len {al.len_host})")
    return tuple(range(d + 1, d + 1 + k)), tuple(range(d + 1, d + 1 + k))


def segment_distant_span(al: PairAlignment, k: int = 1, min_gap: int = 4):
    """Off-target control for equal-length substitution pairs (Track C v2
    falsifier): positions >= min_gap segments downstream of the diff,
    identical indices both sides. Refuses (missing-sample stratum) when
    the suffix is too short -- never silently falls back to a nearer span."""
    (d,) = substitution_span(al)
    if k < 1:
        raise AnchoredSpanError("k must be >= 1")
    if min_gap < 1:
        raise AnchoredSpanError("min_gap must be >= 1")
    start = d + min_gap
    if start + k > al.len_host:
        raise AnchoredSpanError(
            f"distant span [{start}:{start + k}] past last segment "
            f"(diff at {d}, len {al.len_host}); suffix too short")
    return tuple(range(start, start + k)), tuple(range(start, start + k))


def splice_wrong_modifier(host_tokens, lo: int, wrong_tokens):
    """Insert wrong_tokens (exactly 2) at lo in the host sequence.
    Builds the same-host mod_wrong token sequence for falsifier 3."""
    a = list(host_tokens)
    w = list(wrong_tokens)
    if len(w) != 2:
        raise AnchoredSpanError(f"wrong modifier must be exactly 2 tokens, got {len(w)}")
    if not (1 <= lo <= len(a)):
        raise AnchoredSpanError(f"insertion index {lo} out of range for len {len(a)}")
    return a[:lo] + w + a[lo:]


def distant_suffix_span(al: PairAlignment, k: int = 1, min_gap: int = 4):
    """Off-target control span: suffix positions >= min_gap tokens
    downstream of the insertion, same +2 shift. Prefix positions are
    never valid controls (bit-identical under causal masking).
    Returns None when the suffix is too short (missing-sample stratum).
    """
    lo = _require_insertion(al)
    start = lo + min_gap
    if start + k > lo + al.common_suffix:
        return None
    host_pos = tuple(range(start, start + k))
    mod_pos = tuple(range(start + 2, start + 2 + k))
    return host_pos, mod_pos

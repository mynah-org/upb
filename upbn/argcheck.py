"""Pure checks of the acquisition trainer's arguments (no torch): finite numbers, exact segment exclusion, and the
manifest record a resume must match. Trainer revision 7 (independent adversarial review of 2026-12-13: U-08, U-18,
U-20, N-5). Kept apart from the trainer so that they are tested on any machine."""
from __future__ import annotations

import math

import unicodedata

from upbn import phonetics_v2 as v2          # pure Python (no torch): the trainer's own segmenter and segment parser

LENGTH_MARKS = "ːˑ\u0306"          # long, half-long, extra-short: a segment's quantity
_QUANTITY_FLAGS = {"long", "half_long", "extra_short"}
_STRESS_FLAGS = set(v2.STRESS.values())
MANIFEST_ROLES = ("donor_manifest", "donor_dev_manifest", "replay_manifest", "replay_dev_manifest")


def canonical(segment: str, version: int = 1) -> tuple:
    """(core, quantity) of ONE segment as the segmenter emits it. `quantity` = its length marks, sorted, read after
    Unicode DEcomposition (a precomposed short vowel, 'ă', hides its breve in composed form); `core` = what is left,
    as the encoder's own parser reads it — base symbols in order, the SET of modifiers, tones — so that a length
    mark before or after a tie bar or a secondary articulation ('tː͡s' / 't͡sː', 'zːˤ' / 'zˤː'), the order of two
    modifiers, and the two spellings of one modifier are the same segment. Stress is not part of a segment."""
    q = tuple(sorted(ch for ch in unicodedata.normalize("NFD", segment) if ch in LENGTH_MARKS))
    p = v2._parse_segment(segment, version)
    core = (tuple(p.bases), tuple(sorted(p.flags - _QUANTITY_FLAGS - _STRESS_FLAGS)), tuple(p.tones), tuple(p.unknown))
    return core, q


def _item_problem(body: str, tokens: list, version: int):
    """Why `body` is not exactly one real segment, or None."""
    if len(tokens) != 1:
        return f"the segmenter reads {len(tokens)} segments {[t for t in tokens]}"
    p = v2._parse_segment(tokens[0], version)
    if any(ch in v2.STRESS for ch in unicodedata.normalize("NFD", body)):
        return "a stress mark is not part of a segment"
    if not p.bases:
        return "it has no base symbol the encoder knows (a lone mark, a modifier, punctuation or an unknown symbol)"
    if "_punct" in p.flags:
        return "it holds punctuation"
    if "_tied" in p.flags and len(p.bases) < 2:
        return "a tie bar joins nothing"
    if any(unicodedata.combining(ch) == 0 for ch in p.unknown):
        return f"unknown symbol {[ch for ch in p.unknown if unicodedata.combining(ch) == 0]}"
    return None


def non_finite(namespace) -> list:
    """Names of float arguments that are NaN or infinite. `x < 0` and `x > 0` are both false for NaN, so a NaN
    weight passed every range check and silently switched its term off."""
    return sorted(k for k, v in vars(namespace).items() if isinstance(v, float) and not math.isfinite(v))


def exclusion_sets(spec: str, seg_cfg) -> dict:
    """--exclude-donor-segments, parsed with the trainer's own segmenter (`seg_cfg`: its SegmenterConfig). Every item
    says WHICH quantities it excludes — nothing is implied:
      X*    the segment X at every length (X, Xː, Xˑ, X̆, a doubled XX): what a holdout of a segment together with
            its geminates needs, and what every holdout before revision 7 did with a bare X;
      Xː    exactly the long segment (likewise Xˑ, X̆): the others stay — a quantity holdout. A LONG item also
            excludes the segment written DOUBLED (two adjacent short X, inside a word or across a word boundary):
            gemination is written both ways in corpora, and leaving the doubled form in would leak the holdout;
      X!    exactly the short segment: Xː stays (a doubled XX is two short tokens and goes too).
    A BARE item (X) is refused: up to revision 6 it meant "every length", and reading it as "exactly X" now would
    silently let the geminates of an old holdout back into the training rows. An item must be exactly one real
    segment: "tt" (two segments), "a:" (an ASCII colon is not a length mark), a stress mark, a lone mark or
    modifier, a dangling tie, punctuation and unknown symbols are refused.
    -> {"any": {core}, "exact": {(core, quantity)}, "as_written": [items, normalised]}."""
    version = getattr(seg_cfg, "feature_version", 1)
    any_length, exact, written = set(), set(), []
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        mode, body = ("any", item[:-1]) if item.endswith("*") else ("short", item[:-1]) if item.endswith("!") else ("as_written", item)
        tokens = [t.text for t in v2.segment_utterance(body, seg_cfg)] if body else []
        problem = _item_problem(body, tokens, version) if body else "it is empty"
        if problem:
            raise ValueError(f"--exclude-donor-segments: {item!r} is not exactly one segment: {problem}")
        core, q = canonical(tokens[0], version)
        if mode == "any":
            if q:
                raise ValueError(f"--exclude-donor-segments: {item!r}: every length of a segment is written without a length mark (X*)")
            any_length.add(core)
        elif mode == "short":
            if q:
                raise ValueError(f"--exclude-donor-segments: {item!r}: the short segment is written without a length mark (X!)")
            exact.add((core, ()))
        elif q:
            exact.add((core, q))
        else:
            raise ValueError(f"--exclude-donor-segments: {item!r} does not say which lengths it excludes: write {item}* (every length, "
                             f"as a bare item meant up to revision 6) or {item}! (the short segment only)")
        written.append(unicodedata.normalize("NFC", v2.normalize_ipa(item, seg_cfg)))
    return {"any": any_length, "exact": exact, "as_written": sorted(set(written))}


def token_excluded(segment: str, sets: dict, version: int = 1) -> bool:
    """Is this ONE segment excluded by itself (used for vocabulary rows; a doubled form needs its neighbour)?"""
    core, q = canonical(segment, version)
    return core in sets["any"] or (core, q) in sets["exact"]


def row_exclusion(segments, sets: dict, version: int = 1):
    """Why a row with these segments, in order, is excluded: "segment" (an excluded segment occurs), "doubled" (two
    adjacent short tokens of a segment whose LONG form is excluded), or None. `segments`: the texts the segmenter
    emitted for the row (stress may be attached: it is ignored)."""
    if not sets["any"] and not sets["exact"]:
        return None
    prev = None
    for seg in segments:
        core, q = canonical(seg, version)
        if core in sets["any"] or (core, q) in sets["exact"]:
            return "segment"
        if prev is not None and prev == (core, ()) and q == () and (core, ("ː",)) in sets["exact"]:
            return "doubled"
        prev = (core, q)
    return None


def is_excluded(segments, sets: dict, version: int = 1) -> bool:
    return row_exclusion(segments, sets, version) is not None


def manifest_problem(stored, current: dict) -> str | None:
    """Why a resume must be refused, or None. `current` = {role: (path, sha256)} of the four manifests given now;
    `stored` = what the run being continued recorded: {"by_role": {role: sha256}} since revision 7, or the record of
    revision 6 and before, {path: sha256} written in the order of MANIFEST_ROLES (JSON keeps it) — its roles are read
    from that order. An old record with fewer than four paths (two roles shared one file) names no roles: refused."""
    if not isinstance(stored, dict) or not stored:
        return "--resume: the run being continued recorded no manifest hashes; it cannot be shown to use the same data"
    if "by_role" in stored:
        if not isinstance(stored["by_role"], dict):
            return "--resume: the manifest record of the run being continued is damaged (by_role is not a mapping)"
        by_role = stored["by_role"]
    else:
        old = [(k, v) for k, v in stored.items() if k != "by_role"]
        if len(old) != len(MANIFEST_ROLES) or not all(isinstance(v, str) for _, v in old):
            return ("--resume: the run being continued recorded its manifests without their roles and two of them shared a "
                    "path: the same data in the same roles cannot be shown")
        by_role = {r: v for r, (_, v) in zip(MANIFEST_ROLES, old)}
    diff = [r for r in MANIFEST_ROLES if by_role.get(r) != current[r][1]]
    return f"--resume: manifests differ from the run being continued: {diff}" if diff else None

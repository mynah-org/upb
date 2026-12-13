"""Pure checks of the acquisition trainer's arguments (no torch): finite numbers, exact segment exclusion, and the
manifest record a resume must match. Trainer revision 7 (independent adversarial review of 2026-12-13: U-08, U-18,
U-20, N-5). Kept apart from the trainer so that they are tested on any machine."""
from __future__ import annotations

import math

import unicodedata

from upbn import phonetics_v2 as v2          # pure Python (no torch): the trainer's own segmenter and segment parser
from upbn.schema_v3 import TONE_MARKS         # pure Python: how the structured encoder reads combining tone marks

LENGTH_MARKS = "ːˑ\u0306"          # long, half-long, extra-short: a segment's quantity
_QUANTITY_FLAGS = {"long", "half_long", "extra_short"}
_STRESS_FLAGS = set(v2.STRESS.values())
MANIFEST_ROLES = ("donor_manifest", "donor_dev_manifest", "replay_manifest", "replay_dev_manifest")
VERSION = 2                         # the feature version of every UPB encoder's segmenter (upbn/encoder.py: `segmenter`)


def _tone_levels(segment: str):
    """Tone levels of a segment as the structured encoder reads them — tone letters, else the combining tone marks
    mapped to levels in the order they are written — with consecutive repeats collapsed (the encoders read start,
    middle and end). -> (levels, ambiguous): ambiguous = letters AND marks on one segment, or more than one
    combining tone mark (their order after Unicode decomposition is not the writer's)."""
    letters, marks = [], []
    for ch in unicodedata.normalize("NFD", segment):
        if ch in v2.TONE_LEVEL:
            letters.append(v2.TONE_LEVEL[ch])
        elif v2.COMBINING.get(ch) in TONE_MARKS:
            marks.append(v2.COMBINING[ch])
    levels = letters or [lvl for m in marks for lvl in TONE_MARKS[m]]
    out = []
    for x in levels:
        if not out or out[-1] != x:
            out.append(x)
    return tuple(out), bool((letters and marks) or len(marks) > 1)


def canonical(segment: str) -> tuple:
    """(core, quantity) of ONE well-formed segment as the segmenter emits it. `quantity` = its length marks, sorted,
    read after Unicode DEcomposition (a precomposed short vowel, 'ă', hides its breve in composed form); `core` =
    what is left, as the encoders' own parser reads it — base symbols in order (ASCII g as ɡ, also inside a
    precomposed letter), the SET of modifiers, tone levels — so that a length mark before or after a tie bar or a
    secondary articulation ('tː͡s' / 't͡sː', 'zːˤ' / 'zˤː'), the order or repetition of modifiers, the two
    spellings of one modifier and the two notations of a tone are the same segment. Stress is not part of a
    segment. This is the identity the featural encoders see; two spellings that share it are one segment here by
    intent (an atomic vocabulary may hold them as two rows: both are then excluded)."""
    q = tuple(sorted(ch for ch in unicodedata.normalize("NFD", segment) if ch in LENGTH_MARKS))
    p = v2._parse_segment(segment, VERSION)
    bases = tuple("ɡ" if b == "g" else b for b in p.bases)
    flags = p.flags - _QUANTITY_FLAGS - _STRESS_FLAGS - set(TONE_MARKS)
    return (bases, tuple(sorted(flags)), _tone_levels(segment)[0]), q


def _is_filler(segment: str) -> bool:
    """A token that is no segment: a stress mark standing alone (stress='separate') or punctuation, with nothing else."""
    p = v2._parse_segment(segment, VERSION)
    return (not p.bases and not p.unknown and not p.tones and (bool(p.flags & _STRESS_FLAGS) or "_punct" in p.flags)
            and not (p.flags - _STRESS_FLAGS - {"_punct"}))


def unreadable(segment: str):
    """Why a token cannot be read as one well-formed segment, or None. Such a token cannot be shown NOT to be an
    excluded segment (a tie bar the segmenter cut — 't͡ː' + 's' for 't͡ːs' —, an unknown symbol on a base, two
    tone notations at once): with an exclusion active its row is removed, never repaired by guessing."""
    p = v2._parse_segment(segment, VERSION)
    nfd = unicodedata.normalize("NFD", segment)
    if not p.bases:
        return "no base symbol"
    if p.unknown:
        return f"unknown symbol {sorted(set(p.unknown))}"
    if "_punct" in p.flags:
        return "punctuation inside a segment"
    ties = sum(ch in v2.TIES for ch in nfd)
    if ties and ties != len(p.bases) - 1:
        return "a tie bar that joins nothing"
    if _tone_levels(segment)[1]:
        return "two tone notations on one segment"
    return None


def _item_problem(body: str, tokens: list):
    """Why `body` is not exactly one real segment, or None."""
    if any(ch.isspace() for ch in body):
        return "it holds white space"
    nfd = unicodedata.normalize("NFD", body)
    if any(ch in v2.STRESS for ch in nfd):
        return "a stress mark is not part of a segment"
    if any(ch in v2.PUNCTUATION for ch in nfd):
        return "it holds punctuation"
    if len(tokens) != 1:
        return f"the segmenter reads {len(tokens)} segments {[t for t in tokens]}"
    return unreadable(tokens[0])


def non_finite(namespace) -> list:
    """Names of float arguments that are NaN or infinite. `x < 0` and `x > 0` are both false for NaN, so a NaN
    weight passed every range check and silently switched its term off."""
    return sorted(k for k, v in vars(namespace).items() if isinstance(v, float) and not math.isfinite(v))


def exclusion_sets(spec: str, seg_cfg) -> dict:
    """--exclude-donor-segments, parsed with the trainer's own segmenter (`seg_cfg`: its SegmenterConfig). Every item
    says WHICH quantities it excludes — nothing is implied:
      X*    the segment X at every length (X, Xː, Xˑ, X̆, a doubled XX): what a holdout of a segment together with
            its geminates needs. For well-formed rows it removes every row a bare X removed up to revision 6 AND
            the rows that revision let through: the half-long and extra-short forms, the second spelling of a
            modifier, another order of the modifiers (revision 6 compared strings and stripped only the long mark);
      Xː    exactly the long segment (likewise Xˑ, X̆): the others stay — a quantity holdout. A LONG item also
            excludes the segment written DOUBLED (two adjacent short X; a stress mark or ANY punctuation between
            them, a sentence end included, does not separate them: the over-removal is deliberate, a geminate
            must not leak);
      X!    exactly the short segment: Xː stays (a doubled XX is two short tokens and goes too).
    A BARE item (X) is refused: up to revision 6 it meant "every length", and reading it as "exactly X" now would
    silently let the geminates of an old holdout back into the training rows. An item must be exactly one real
    segment: "tt" (two segments), "a:" (an ASCII colon is not a length mark), white space, a stress mark, a lone
    mark or modifier, a dangling tie, punctuation, unknown symbols and two tone notations at once are refused.
    With an exclusion active, a row holding a token that cannot be read as one well-formed segment is REMOVED too
    (`unreadable`): it cannot be shown not to hold an excluded segment.
    The exclusion is defined for the segmenter as every UPB encoder configures it (feature version 2, modifiers
    attached to their base, punctuation kept, ASCII g canonical): another configuration is refused, not guessed.
    -> {"any": {core}, "exact": {(core, quantity)}, "as_written": [items, normalised]}."""
    if not spec.strip():
        return {"any": set(), "exact": set(), "as_written": []}
    if getattr(seg_cfg, "feature_version", 1) != VERSION or seg_cfg.sequential_modifiers or not seg_cfg.keep_punctuation or not seg_cfg.canonicalize_ascii_g:
        raise ValueError("--exclude-donor-segments: the exclusion is defined for the encoders' segmenter (feature version 2, attached modifiers, "
                         "punctuation kept, canonical g); this segmenter configuration is not supported")
    any_length, exact, written = set(), set(), []
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        mode, body = ("any", item[:-1]) if item.endswith("*") else ("short", item[:-1]) if item.endswith("!") else ("as_written", item)
        tokens = [t.text for t in v2.segment_utterance(body, seg_cfg)] if body.strip() else []
        problem = _item_problem(body, tokens) if body else "it is empty"
        if problem:
            raise ValueError(f"--exclude-donor-segments: {item!r} is not exactly one segment: {problem}")
        core, q = canonical(tokens[0])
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
        written.append(unicodedata.normalize("NFC", unicodedata.normalize("NFD", item).replace("g", "ɡ")))      # g also out of a precomposed letter
    if not written:
        raise ValueError(f"--exclude-donor-segments: {spec!r} names no segment")
    return {"any": any_length, "exact": exact, "as_written": sorted(set(written))}


def same_exclusion(a: dict, b: dict) -> bool:
    """Do two parsed exclusions remove the same segments (whatever their spelling)?"""
    return a["any"] == b["any"] and a["exact"] == b["exact"]


def token_excluded(segment: str, sets: dict) -> bool:
    """Is this ONE segment excluded by itself (used for vocabulary rows; a doubled form needs its neighbour)? A token
    that cannot be read as a well-formed segment counts as excluded when an exclusion is active."""
    if not sets["any"] and not sets["exact"]:
        return False
    if _is_filler(segment):
        return False
    if unreadable(segment):
        return True
    core, q = canonical(segment)
    return core in sets["any"] or (core, q) in sets["exact"]


def row_exclusion(segments, sets: dict):
    """Why a row with these segments, in order, is excluded: "segment" (an excluded segment occurs), "doubled" (two
    adjacent short tokens of a segment whose LONG form is excluded), "unreadable" (a token that is not one
    well-formed segment: the row cannot be shown clean), or None. `segments`: the texts the segmenter emitted for
    the row. Stress (attached or as its own token) and punctuation tokens are skipped."""
    if not sets["any"] and not sets["exact"]:
        return None
    us, bad = [], False
    for seg in segments:
        if _is_filler(seg):
            continue
        if unreadable(seg):
            bad = True
            continue
        us.append(canonical(seg))
    if any(core in sets["any"] or (core, q) in sets["exact"] for core, q in us):
        return "segment"
    for (c1, q1), (c2, q2) in zip(us, us[1:]):
        if c1 == c2 and q1 == () and q2 == () and (c1, ("ː",)) in sets["exact"]:
            return "doubled"
    return "unreadable" if bad else None


def is_excluded(segments, sets: dict) -> bool:
    return row_exclusion(segments, sets) is not None


def parse_pairs(spec: str, what: str) -> dict:
    """FROM:TO pairs of one option (--twin-pairs, --retain-pairs); malformed, repeated or self-mapping entries are
    refused (ValueError)."""
    out: dict = {}
    for x in (y.strip() for y in spec.split(",")):
        if not x:
            continue
        parts = [q.strip() for q in x.split(":")]              # " : " is not a pair
        if len(parts) != 2 or not parts[0] or not parts[1] or parts[0] == parts[1] or parts[0] in out:
            raise ValueError(f"{what}: malformed, repeated or self-mapping pair {x!r}")
        out[parts[0]] = parts[1]
    if not out:
        raise ValueError(f"{what}: no pair given")
    return out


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

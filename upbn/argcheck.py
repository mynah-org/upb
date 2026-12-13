"""Pure checks of the acquisition trainer's arguments (no torch): finite numbers, exact segment exclusion, and the
manifest record a resume must match. Trainer revision 7 (independent adversarial review of 2026-12-13: U-08, U-18,
U-20, N-5). Kept apart from the trainer so that they are tested on any machine."""
from __future__ import annotations

import math

import unicodedata

from upbn import phonetics_v2 as v2          # pure Python (no torch): the trainer's own segmenter and the flat featuriser
from upbn import schema_v3 as v3              # pure Python: the structured (hybrid) featuriser
from upbn.schema_v3 import TONE_MARKS

LENGTH_MARKS = "ːˑ\u0306"          # long, half-long, extra-short: a segment's quantity
MANIFEST_ROLES = ("donor_manifest", "donor_dev_manifest", "replay_manifest", "replay_dev_manifest")
VERSION = 2                         # the feature version of every UPB encoder's segmenter (upbn/encoder.py: `segmenter`)

# What is NOT part of a segment's identity, per featuriser: where it stands in the word, its stress, and (structured
# featuriser) the annotation-state bits; its QUANTITY is kept apart (an item says which quantities it excludes).
_Q2 = [v2.FEATURE_INDEX[n] for n in ("extra_short", "half_long", "long")]
_DROP2 = {v2.FEATURE_INDEX[n] for n in ("is_stress", "word_initial", "word_final", "stress_primary", "stress_secondary")} | set(_Q2)
_Q3 = [v3.FEATURE_INDEX[n] for n in ("mod_extra_short", "mod_half_long", "mod_long")]
_DROP3 = ({v3.FEATURE_INDEX[n] for n in ("is_stress_only", "word_initial", "word_final", "mod_stress_primary", "mod_stress_secondary")}
          | set(range(*v3.LANES["state"])) | set(_Q3))


def identity(segment: str) -> tuple:
    """((flat core, flat quantity), (structured core, structured quantity)) of ONE segment: its feature vector under
    each of the two featural encoders' featurisers, without position, stress and annotation-state bits, the
    quantity bits apart. Two spellings are THE SAME SEGMENT for the exclusion when either featuriser gives them the
    same core: the identity is the encoders' own, not a list of spellings kept by hand (an earlier canonical form
    of this module missed a repeated base inside a tied segment, the pre-composed velarised l, a repeated length
    mark, the two prenasalisation notations: whatever the featurisers merge is merged here by construction, and
    using both makes the match a superset — only over-removal is possible)."""
    f2 = v2.segment_feature_vector(segment, False, False, version=VERSION)
    f3 = v3.segment_feature_vector(segment, False, False)
    return ((tuple(x for i, x in enumerate(f2) if i not in _DROP2), tuple(f2[i] for i in _Q2)),
            (tuple(x for i, x in enumerate(f3) if i not in _DROP3), tuple(f3[i] for i in _Q3)))


def same_segment(a: str, b: str, quantity: bool = False) -> bool:
    """Do two segment texts denote the same segment for the exclusion (with `quantity`: at the same quantity)?"""
    ia, ib = identity(a), identity(b)
    return any(x[0] == y[0] and (not quantity or x[1] == y[1]) for x, y in zip(ia, ib))


def _tone_ambiguous(segment: str) -> bool:
    """Tone letters AND combining tone marks on one segment, or more than one combining tone mark (their order after
    Unicode decomposition is not the writer's): which tone is meant cannot be decided."""
    nfd = unicodedata.normalize("NFD", segment)
    letters = sum(ch in v2.TONE_LEVEL for ch in nfd)
    marks = sum(v2.COMBINING.get(ch) in TONE_MARKS for ch in nfd)
    return bool((letters and marks) or marks > 1)


def _is_filler(segment: str) -> bool:
    """A token that is no segment: a stress mark standing alone (stress='separate') or punctuation, with nothing else."""
    p = v2._parse_segment(segment, VERSION)
    stress = set(v2.STRESS.values())
    return (not p.bases and not p.unknown and not p.tones and (bool(p.flags & stress) or "_punct" in p.flags)
            and not (p.flags - stress - {"_punct"}))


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
    if _tone_ambiguous(segment):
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


_NO_QUANTITY = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def _has_quantity(ident) -> bool:
    return any(any(q) for _, q in ident)


def exclusion_sets(spec: str, seg_cfg) -> dict:
    """--exclude-donor-segments, parsed with the trainer's own segmenter (`seg_cfg`: its SegmenterConfig). Every item
    says WHICH quantities it excludes — nothing is implied:
      X*    the segment X at every length (X, Xː, Xˑ, X̆, a doubled XX): what a holdout of a segment together with
            its geminates needs. For well-formed rows it removes every row a bare X removed up to revision 6 AND
            the rows that revision let through: the half-long and extra-short forms and every other spelling the
            encoders read as X (revision 6 compared strings and stripped only the long mark);
      Xː    exactly the long segment (likewise Xˑ, X̆): the others stay — a quantity holdout. A LONG item also
            excludes the segment written DOUBLED: two adjacent short X (a stress mark or ANY punctuation between
            them, a sentence end included, does not separate them: the over-removal is deliberate, a geminate
            must not leak), or one token of two X joined by a tie;
      X!    exactly the short segment: Xː stays (a doubled XX is two short tokens and goes too).
    A BARE item (X) is refused: up to revision 6 it meant "every length", and reading it as "exactly X" now would
    silently let the geminates of an old holdout back into the training rows. An item must be exactly one real
    segment: "tt" (two segments), "a:" (an ASCII colon is not a length mark), white space, a stress mark, a lone
    mark or modifier, a dangling tie, punctuation, unknown symbols and two tone notations at once are refused.
    WHICH tokens are "the segment X" is decided by the encoders' featurisers (`identity`), not by spelling. With an
    exclusion active, a row holding a token that cannot be read as one well-formed segment is REMOVED too
    (`unreadable`): it cannot be shown not to hold an excluded segment.
    The exclusion is defined for the segmenter as every UPB encoder configures it (feature version 2, modifiers
    attached to their base, punctuation kept, ASCII g canonical): another configuration is refused, not guessed.
    -> {"any": [core per featuriser], "exact": [(core, quantity) per featuriser], "long": [...], "as_written": [...]}."""
    empty = {"any": (set(), set()), "exact": (set(), set()), "long": (set(), set()), "as_written": []}
    if not spec.strip():
        return empty
    if getattr(seg_cfg, "feature_version", 1) != VERSION or seg_cfg.sequential_modifiers or not seg_cfg.keep_punctuation or not seg_cfg.canonicalize_ascii_g:
        raise ValueError("--exclude-donor-segments: the exclusion is defined for the encoders' segmenter (feature version 2, attached modifiers, "
                         "punctuation kept, canonical g); this segmenter configuration is not supported")
    out, written = empty, []
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        mode, body = ("any", item[:-1]) if item.endswith("*") else ("short", item[:-1]) if item.endswith("!") else ("as_written", item)
        tokens = [t.text for t in v2.segment_utterance(body, seg_cfg)] if body.strip() else []
        problem = _item_problem(body, tokens) if body else "it is empty"
        if problem:
            raise ValueError(f"--exclude-donor-segments: {item!r} is not exactly one segment: {problem}")
        ident = identity(tokens[0])
        has_q = _has_quantity(ident)
        if mode == "any" and has_q:
            raise ValueError(f"--exclude-donor-segments: {item!r}: every length of a segment is written without a length mark (X*)")
        if mode == "short" and has_q:
            raise ValueError(f"--exclude-donor-segments: {item!r}: the short segment is written without a length mark (X!)")
        if mode == "as_written" and not has_q:
            raise ValueError(f"--exclude-donor-segments: {item!r} does not say which lengths it excludes: write {item}* (every length, "
                             f"as a bare item meant up to revision 6) or {item}! (the short segment only)")
        long_item = mode == "as_written" and _only_long(tokens[0])
        for k in (0, 1):                                       # 0 = flat featuriser, 1 = structured
            if mode == "any":
                out["any"][k].add(ident[k][0])
            else:
                out["exact"][k].add(ident[k])
            if long_item:
                out["long"][k].add(ident[k][0])
        written.append(unicodedata.normalize("NFC", unicodedata.normalize("NFD", item).replace("g", "ɡ")))      # g also out of a precomposed letter
    if not written:
        raise ValueError(f"--exclude-donor-segments: {spec!r} names no segment")
    out["as_written"] = sorted(set(written))
    return out


def _only_long(segment: str) -> bool:
    """Is the segment's quantity exactly "long" (one or more long marks, no half-long, no extra-short)?"""
    nfd = unicodedata.normalize("NFD", segment)
    return "ː" in nfd and "ˑ" not in nfd and "\u0306" not in nfd


def active(sets: dict) -> bool:
    return any(sets[k][i] for k in ("any", "exact") for i in (0, 1))


def same_exclusion(a: dict, b: dict) -> bool:
    """Do two parsed exclusions remove the same segments (whatever their spelling)?"""
    return all(a[k] == b[k] for k in ("any", "exact", "long"))


def _matches(ident, sets: dict) -> bool:
    return any(ident[k][0] in sets["any"][k] or ident[k] in sets["exact"][k] for k in (0, 1))


def _tied_double_of_long(segment: str, sets: dict) -> bool:
    """One token of two equal short segments joined by a tie ('t͡t'), for a segment whose LONG form is excluded."""
    nfd = unicodedata.normalize("NFD", segment)
    parts = [x for x in "".join(" " if ch in v2.TIES else ch for ch in nfd).split(" ") if x]
    if len(parts) != 2 or any(unreadable(x) for x in parts):
        return False
    a, b = identity(parts[0]), identity(parts[1])
    return any(a[k] == b[k] and a[k][1] == _NO_QUANTITY[k] and a[k][0] in sets["long"][k] for k in (0, 1))


def token_excluded(segment: str, sets: dict) -> bool:
    """Is this ONE segment excluded by itself (used for vocabulary rows; a doubled form needs its neighbour)? A token
    that cannot be read as a well-formed segment counts as excluded when an exclusion is active."""
    if not active(sets) or _is_filler(segment):
        return False
    if unreadable(segment):
        return True
    return _matches(identity(segment), sets) or _tied_double_of_long(segment, sets)


def row_exclusion(segments, sets: dict):
    """Why a row with these segments, in order, is excluded: "segment" (an excluded segment occurs), "doubled" (two
    adjacent short tokens of a segment whose LONG form is excluded — adjacent across stress and punctuation, never
    across an unreadable token — or one tied token of the two), "unreadable" (a token that is not one well-formed
    segment: the row cannot be shown clean), or None. The first of these that holds is returned: the counts made
    from it are a priority partition, a row is counted once."""
    if not active(sets):
        return None
    us, bad = [], False
    for seg in segments:
        if _is_filler(seg):
            continue
        if unreadable(seg):
            bad = True
            us.append(None)                                    # breaks adjacency: nothing is doubled across it
            continue
        us.append((identity(seg), seg))
    if any(u is not None and _matches(u[0], sets) for u in us):
        return "segment"
    for u in us:
        if u is not None and _tied_double_of_long(u[1], sets):
            return "doubled"
    for u1, u2 in zip(us, us[1:]):
        if u1 is None or u2 is None:
            continue
        a, b = u1[0], u2[0]
        if any(a[k] == b[k] and a[k][1] == _NO_QUANTITY[k] and a[k][0] in sets["long"][k] for k in (0, 1)):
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

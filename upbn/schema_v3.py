"""UPB feature schema v3 (experimental, backward compatible with v2 segmentation).

Pure Python. Segmentation is unchanged (`phonetics_v2.segment_utterance`, feature_version 2), so sequence
lengths, word boundaries and atomic vocabularies are identical between v2 and v3 arms; only the per-segment
description changes. Schema v2 stays available as the baseline.

What v3 adds, each traceable to a verified v2 defect:

* two ordered articulatory events per segment (closure / onset, release / offset). A simple segment repeats
  one event; a tied stop + fricative keeps the closure place AND the release place (v2 dropped the closure:
  p͡f == t͡f); a tied vowel pair keeps both qualities (v2 kept the first: a͡ɪ == a);
* simultaneous double articulation is a flag with both places in both events. k͡p and p͡k stay equal on
  purpose: they are one doubly articulated stop, written in two orders;
* voicing diacritics no longer overwrite the base voicing (v2: b̥ == p̥); they stay modifiers;
* click accompaniment: ᵑ before a click is `click_nasal`, no longer `nasalized` (v2: ᵑǀ == ǀ̃); before any
  other segment it is `prenasalized`;
* a three-point tone contour (start, mid, end), so a˥˧˩ != a˥˩; combining tone marks map onto the same lane;
* four states per suprasegmental group instead of a bare 0: present / absent (known, applicable),
  unknown (not annotated by the label source) and inapplicable. The state comes from a per-language
  annotation profile stored with the encoder, never from the audio;
* separate lanes (core events, modifiers + stress, tone, state) so an encoder can treat modifiers explicitly.

v3 refines v2: two segments with equal v3 vectors have equal v2 vectors (tested on inventories), up to the
documented exceptions in `V2_ONLY_DISTINCTIONS`.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

from . import phonetics_v2 as v2

SCHEMA_VERSION = 3

PLACES, MANNERS, HEIGHTS, BACKNESS = v2.PLACES, v2.MANNERS, v2.HEIGHTS, v2.BACKNESS
EVENT_NAMES = ([f"place_{p}" for p in PLACES] + [f"manner_{m}" for m in MANNERS if m != "affricate"]
               + ["voiced", "sibilant"]
               + [f"height_ge_{h}" for h in HEIGHTS[1:]] + [f"back_{b}" for b in BACKNESS] + ["round", "rhotic_vowel"])
SEGMENT_NAMES = ["is_consonant", "is_vowel", "is_stress_only", "is_punctuation", "word_initial", "word_final",
                 "two_phase", "double_articulation"]
TONE_MARKS = {"tone_high": [5], "tone_low": [1], "tone_mid": [3], "tone_falling": [5, 1], "tone_rising": [1, 5]}
MODIFIER_NAMES = sorted(({*v2.SPACING_MODIFIERS.values(), *v2.COMBINING.values()} - set(TONE_MARKS))
                        | {"click_nasal"}) + ["stress_primary", "stress_secondary"]
TONE_NAMES = [f"tone_{pos}_{i}" for pos in ("start", "mid", "end") for i in range(1, 6)]
GROUPS = ["stress", "tone", "quantity"]
STATE_NAMES = [f"{g}_{bit}" for g in GROUPS for bit in ("known", "applicable")]

FEATURE_NAMES = (SEGMENT_NAMES + [f"e1_{n}" for n in EVENT_NAMES] + [f"e2_{n}" for n in EVENT_NAMES]
                 + [f"mod_{n}" for n in MODIFIER_NAMES] + TONE_NAMES + [f"state_{n}" for n in STATE_NAMES]
                 + ["unknown_symbol"])
FEATURE_INDEX = {n: i for i, n in enumerate(FEATURE_NAMES)}
FEATURE_DIM = len(FEATURE_NAMES)
assert len(FEATURE_INDEX) == FEATURE_DIM

_n_core = len(SEGMENT_NAMES) + 2 * len(EVENT_NAMES)
LANES = {
    "core": (0, _n_core),
    "modifier": (_n_core, _n_core + len(MODIFIER_NAMES)),
    "tone": (_n_core + len(MODIFIER_NAMES), _n_core + len(MODIFIER_NAMES) + len(TONE_NAMES)),
    "state": (_n_core + len(MODIFIER_NAMES) + len(TONE_NAMES), FEATURE_DIM - 1),
    "unknown": (FEATURE_DIM - 1, FEATURE_DIM),
}
QUANTITY_MODIFIERS = ("long", "half_long", "extra_short")

# States of a suprasegmental group for one language's label source.
KNOWN, UNKNOWN, INAPPLICABLE = "known", "unknown", "inapplicable"
NULL_PROFILE = {g: UNKNOWN for g in GROUPS}

# Typological declarations used only to tell "not annotated" from "does not exist" when a group never
# appears in a language's labels. Deliberately small; a language not listed gets UNKNOWN, never a false absent.
LEXICAL_TONE = {"yo", "ha", "xh", "zu", "sn", "lg", "rw", "ig", "tw", "ee", "vi", "zh", "th", "ln"}
NO_LEXICAL_TONE = {"en", "it", "cs", "hi", "sw", "de", "es", "fr", "nl", "pl", "pt", "ru", "tr", "et", "ko",
                   "am", "ta", "kab", "ar"}
CONTRASTIVE_QUANTITY = {"it", "cs", "hi", "ha", "am", "lg", "et", "ta", "kab", "ar", "fi", "hu", "ja", "yo", "rw",
                        "sn", "xh", "zu", "ko"}

# v2 distinctions v3 gives up on purpose (none at present; kept as the explicit place to record one).
V2_ONLY_DISTINCTIONS: tuple[str, ...] = ()

# Prosody boundary metadata is deliberately a separate, append-only lane.  The
# base v3 schema remains byte-compatible for boundary_mode="none"; a typed arm
# opts into these one-hot features through EncoderConfig.
BOUNDARY_TYPES = ("minor", "major", "question", "exclamation")
BOUNDARY_NAMES = tuple(f"boundary_{x}" for x in BOUNDARY_TYPES) + ("boundary_known",)
BOUNDARY_INDEX = {n: i for i, n in enumerate(BOUNDARY_NAMES)}
BOUNDARY_DIM = len(BOUNDARY_NAMES)


def feature_dim(boundary_mode: str = "none") -> int:
    if boundary_mode not in ("none", "typed"):
        raise ValueError(f"unknown boundary mode {boundary_mode!r}")
    return FEATURE_DIM if boundary_mode == "none" else FEATURE_DIM + BOUNDARY_DIM


@dataclass
class Parsed:
    bases: list[str] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)
    tones: list[int] = field(default_factory=list)
    tone_marks: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    tied: bool = False
    punct: bool = False
    velar_nasal_prefix: bool = False


def parse(segment: str) -> Parsed:
    p = Parsed()
    chars = unicodedata.normalize("NFD", segment).replace("ç", "ç")
    for ch in chars:
        if ch == "ᵑ":
            p.velar_nasal_prefix = True
        elif ch == "ᶢ":
            p.flags.add("voiced_diacritic")
        elif ch in ("ç", "ᵻ"):
            p.bases.append(ch)
        elif ch in v2.STRESS:
            p.flags.add(v2.STRESS[ch])
        elif ch in v2.TIES:
            p.tied = True
        elif ch in v2.TONE_LEVEL:
            p.tones.append(v2.TONE_LEVEL[ch])
        elif ch in v2.SPACING_MODIFIERS:
            p.flags.add(v2.SPACING_MODIFIERS[ch])
        elif ch in v2.COMBINING:
            name = v2.COMBINING[ch]
            if name in TONE_MARKS:
                p.tone_marks.append(name)
            else:
                p.flags.add(name)
        elif ch in v2.BASES_V2:
            p.bases.append(ch)
        elif ch in v2.PUNCTUATION:
            p.punct = True
        else:
            p.unknown.append(ch)
    return p


def _event(spec: dict, voiced: int | None = None) -> set[str]:
    on: set[str] = set()
    if spec["kind"] == "consonant":
        on.update(f"place_{pl}" for pl in spec["place"])
        on.update(f"manner_{m}" for m in spec["manner"])
        if (spec["voice"] if voiced is None else voiced):
            on.add("voiced")
        if spec.get("sibilant"):
            on.add("sibilant")
    else:
        h = HEIGHTS.index(spec["height"])
        on.update(f"height_ge_{x}" for x in HEIGHTS[1:h + 1])
        on.add(f"back_{spec['backness']}")
        if spec["round"]:
            on.add("round")
        if spec.get("rhotic"):
            on.add("rhotic_vowel")
        if voiced is None or voiced:
            on.add("voiced")
    return on


def language_profile(language: str | None, *, has_stress: bool, has_tone: bool, has_quantity: bool) -> dict:
    """Annotation profile of one language's label source, from what its labels contain plus the declarations."""
    if language is None:
        return dict(NULL_PROFILE)
    tone = KNOWN if has_tone else (INAPPLICABLE if language in NO_LEXICAL_TONE else UNKNOWN)
    quantity = KNOWN if has_quantity else (UNKNOWN if language in CONTRASTIVE_QUANTITY or language not in NO_LEXICAL_TONE | LEXICAL_TONE else KNOWN)
    return {"stress": KNOWN if has_stress else UNKNOWN, "tone": tone, "quantity": quantity}


def profile_from_rows(language: str, ipa_texts: list[str], min_share: float = 0.2) -> dict:
    """Profile inferred from a language's training labels: a group is annotated when at least `min_share`
    of the utterances carry one of its marks."""
    n = max(len(ipa_texts), 1)
    tone_chars = set(v2.TONE_LEVEL) | {c for c, name in v2.COMBINING.items() if name in TONE_MARKS}
    quantity_chars = {c for c, name in v2.SPACING_MODIFIERS.items() if name in QUANTITY_MODIFIERS} | {"̆"}

    def share(chars: set[str]) -> float:
        return sum(any(c in chars for c in unicodedata.normalize("NFD", t)) for t in ipa_texts) / n

    return language_profile(language, has_stress=share(set(v2.STRESS)) >= min_share,
                            has_tone=share(tone_chars) >= min_share, has_quantity=share(quantity_chars) >= min_share)


def segment_feature_vector(segment: str, word_initial: bool = False, word_final: bool = False,
                           profile: dict | None = None, boundary_type: str | None = None,
                           boundary_mode: str = "none", boundary_known: bool = False) -> list[float]:
    """The v3 vector of one segment.

    ``typed`` always appends the fixed-width boundary lane, including all-zero
    rows.  This is important: a batch tensor cannot mix base-width and typed
    vectors, and an absent boundary must remain distinguishable from a missing
    feature contract.  ``none`` is the historical byte-compatible schema.
    """
    if boundary_mode not in ("none", "typed"):
        raise ValueError(f"unknown boundary mode {boundary_mode!r}")
    if not isinstance(boundary_known, bool):
        raise ValueError("boundary_known must be boolean")
    if boundary_mode == "none" and boundary_type is not None:
        raise ValueError("boundary_type requires boundary_mode='typed'")
    if boundary_type is not None and boundary_type not in BOUNDARY_TYPES:
        raise ValueError(f"unknown typed boundary {boundary_type!r}")
    if boundary_type is not None and not boundary_known:
        raise ValueError("typed boundary event requires boundary_known=True")
    if boundary_mode == "none" and boundary_known:
        raise ValueError("boundary_known requires boundary_mode='typed'")
    profile = NULL_PROFILE if profile is None else profile
    p = parse(segment)
    vec = [0.0] * FEATURE_DIM

    def on(name: str) -> None:
        vec[FEATURE_INDEX[name]] = 1.0

    if p.unknown:
        on("unknown_symbol")
    if word_initial:
        on("word_initial")
    if word_final:
        on("word_final")
    if p.punct:
        on("is_punctuation")
    specs = [v2.BASES_V2[b] for b in p.bases]
    cons = [s for s in specs if s["kind"] == "consonant"]
    vows = [s for s in specs if s["kind"] == "vowel"]
    stress = [s for s in ("stress_primary", "stress_secondary") if s in p.flags]
    if stress and not specs:
        on("is_stress_only")

    flags = set(p.flags)
    # Events keep the base voicing; devoicing / voicing diacritics stay in the modifier lane, so b̥ != p̥.
    voiced_override = None
    is_click = any("click" in s["manner"] for s in cons)
    if p.velar_nasal_prefix:
        flags.add("click_nasal" if is_click else "prenasalized")
    for s in cons:
        if s.get("velarized"):
            flags.add("velarized")

    e1: set[str] = set()
    e2: set[str] = set()
    if cons:
        on("is_consonant")
        first, last = cons[0], cons[-1]
        both_stops = len(cons) == 2 and all("stop" in s["manner"] for s in cons)
        if p.tied and both_stops:
            on("double_articulation")
            e1 = _event(first, voiced_override) | {f"place_{pl}" for pl in last["place"]}
            e2 = set(e1)
        elif len(cons) >= 2:
            e1, e2 = _event(first), _event(last)
        else:
            e1 = _event(first, voiced_override)
            e2 = set(e1)
    if vows:
        on("is_vowel")
        v1, v_last = _event(vows[0], 1), _event(vows[-1], 1)
        e1, e2 = (e1 | v1, e2 | v_last) if cons else (v1, v_last)
    if e1 != e2:
        on("two_phase")
    for name in e1:
        on(f"e1_{name}")
    for name in e2:
        on(f"e2_{name}")

    bearer = bool(vows) or "syllabic" in flags
    states = {
        "stress": INAPPLICABLE if (p.punct and not specs) else profile.get("stress", UNKNOWN),
        "tone": profile.get("tone", UNKNOWN) if bearer else INAPPLICABLE,
        "quantity": INAPPLICABLE if not specs else profile.get("quantity", UNKNOWN),
    }
    # an explicit mark is evidence that the group is annotated for this segment, whatever the profile says
    tones = list(p.tones) or [lvl for m in p.tone_marks for lvl in TONE_MARKS[m]]
    if tones:
        states["tone"] = KNOWN
    if stress:
        states["stress"] = KNOWN
    if any(q in flags for q in QUANTITY_MODIFIERS):
        states["quantity"] = KNOWN
    for g in GROUPS:
        if states[g] != UNKNOWN:
            on(f"state_{g}_known")
        if states[g] != INAPPLICABLE:
            on(f"state_{g}_applicable")

    for fl in flags:
        if fl in ("stress_primary", "stress_secondary"):
            if states["stress"] == KNOWN:
                on(f"mod_{fl}")
        elif fl in QUANTITY_MODIFIERS:
            on(f"mod_{fl}")
        elif f"mod_{fl}" in FEATURE_INDEX:
            on(f"mod_{fl}")
    if tones:
        on(f"tone_start_{tones[0]}")
        on(f"tone_end_{tones[-1]}")
        if len(tones) >= 3:
            on(f"tone_mid_{tones[len(tones) // 2]}")
    if boundary_mode == "typed":
        vec.extend(0.0 for _ in BOUNDARY_NAMES)
        if boundary_type is not None:
            vec[FEATURE_DIM + BOUNDARY_INDEX[f"boundary_{boundary_type}"]] = 1.0
        vec[FEATURE_DIM + BOUNDARY_INDEX["boundary_known"]] = float(boundary_known)
    return vec


def lane(vec: list[float], name: str) -> list[float]:
    a, b = LANES[name]
    return vec[a:b]


def collisions(segments: list[str], featurize) -> list[tuple[str, ...]]:
    """Groups of distinct segments (stress stripped) that receive the same vector."""
    groups: dict[tuple, set[str]] = {}
    for s in segments:
        key = v2.base_segment_key(s)
        groups.setdefault(tuple(featurize(key)), set()).add(key)
    return sorted(tuple(sorted(g)) for g in groups.values() if len(g) > 1)

"""Factorized phonological features for the UPB interface.

Two independent representations are built from the same symbol list:

* ``atomic``      -- one trainable row per symbol (the segment vocabulary).
* ``factorized``  -- ``row[symbol] + P @ features(symbol)``, so an unseen symbol
  still receives a defensible vector.  Whether that actually generalizes is
  measured (held-out symbol/feature combinations), never assumed.

The feature table is deliberately *categorical* and *explicitly unknown-able*:
an unlisted symbol gets ``place=manner=unknown`` instead of a made-up binary
pattern.  ``collision_report`` then states exactly which distinct symbols this
representation cannot tell apart -- the failure mode that made PanPhon useless
for Spanish ``r`` vs ``ɾ`` in the earlier campaign.

Feature blocks are also the intervention space of ``pkgB_features``: a
counterfactual direction is a difference between the vectors of two symbols
that differ in exactly one declared feature.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

from .ipa import Segment, is_modifier

# --------------------------------------------------------------------------- taxonomy

PLACES = (
    "bilabial", "labiodental", "dental", "alveolar", "postalveolar", "retroflex",
    "palatal", "velar", "uvular", "pharyngeal", "glottal", "unknown",
)
MANNERS = (
    "stop", "nasal", "fricative", "affricate", "approximant", "tap", "trill",
    "lateral_fricative", "lateral_approximant", "vowel", "unknown",
)
HEIGHTS = ("close", "near_close", "close_mid", "mid", "open_mid", "near_open", "open", "unknown")
BACKNESS = ("front", "central", "back", "unknown")
VOICING = ("voiceless", "voiced", "unknown")

FLAGS = (
    "long", "stressed", "aspirated", "labialized", "palatalized", "velarized",
    "pharyngealized", "rhoticized", "nasalized", "syllabic", "unreleased",
    "tone_1", "tone_2", "tone_3", "tone_4", "tone_5", "marker",
)

CONSONANTS: dict[str, tuple[str, str, str]] = {
    # base: (place, manner, voicing)
    "p": ("bilabial", "stop", "voiceless"), "b": ("bilabial", "stop", "voiced"),
    "t": ("alveolar", "stop", "voiceless"), "d": ("alveolar", "stop", "voiced"),
    "ʈ": ("retroflex", "stop", "voiceless"), "ɖ": ("retroflex", "stop", "voiced"),
    "c": ("palatal", "stop", "voiceless"), "ɟ": ("palatal", "stop", "voiced"),
    "k": ("velar", "stop", "voiceless"), "ɡ": ("velar", "stop", "voiced"),
    "q": ("uvular", "stop", "voiceless"), "ɢ": ("uvular", "stop", "voiced"),
    "ʔ": ("glottal", "stop", "voiceless"),
    "m": ("bilabial", "nasal", "voiced"), "ɱ": ("labiodental", "nasal", "voiced"),
    "n": ("alveolar", "nasal", "voiced"), "ɳ": ("retroflex", "nasal", "voiced"),
    "ɲ": ("palatal", "nasal", "voiced"), "ŋ": ("velar", "nasal", "voiced"),
    "ɴ": ("uvular", "nasal", "voiced"),
    "ɸ": ("bilabial", "fricative", "voiceless"), "β": ("bilabial", "fricative", "voiced"),
    "f": ("labiodental", "fricative", "voiceless"), "v": ("labiodental", "fricative", "voiced"),
    "θ": ("dental", "fricative", "voiceless"), "ð": ("dental", "fricative", "voiced"),
    "s": ("alveolar", "fricative", "voiceless"), "z": ("alveolar", "fricative", "voiced"),
    "ʃ": ("postalveolar", "fricative", "voiceless"), "ʒ": ("postalveolar", "fricative", "voiced"),
    "ʂ": ("retroflex", "fricative", "voiceless"), "ʐ": ("retroflex", "fricative", "voiced"),
    "ɕ": ("palatal", "fricative", "voiceless"), "ʑ": ("palatal", "fricative", "voiced"),
    "ç": ("palatal", "fricative", "voiceless"), "ʝ": ("palatal", "fricative", "voiced"),
    "x": ("velar", "fricative", "voiceless"), "ɣ": ("velar", "fricative", "voiced"),
    "χ": ("uvular", "fricative", "voiceless"), "ʁ": ("uvular", "fricative", "voiced"),
    "ħ": ("pharyngeal", "fricative", "voiceless"), "ʕ": ("pharyngeal", "fricative", "voiced"),
    "h": ("glottal", "fricative", "voiceless"), "ɦ": ("glottal", "fricative", "voiced"),
    "ɬ": ("alveolar", "lateral_fricative", "voiceless"), "ɮ": ("alveolar", "lateral_fricative", "voiced"),
    "ʋ": ("labiodental", "approximant", "voiced"), "ɹ": ("alveolar", "approximant", "voiced"),
    "ɻ": ("retroflex", "approximant", "voiced"), "j": ("palatal", "approximant", "voiced"),
    "ɰ": ("velar", "approximant", "voiced"), "w": ("velar", "approximant", "voiced"),
    "ɥ": ("palatal", "approximant", "voiced"),
    "l": ("alveolar", "lateral_approximant", "voiced"),
    "ɭ": ("retroflex", "lateral_approximant", "voiced"),
    "ʎ": ("palatal", "lateral_approximant", "voiced"),
    "ɾ": ("alveolar", "tap", "voiced"), "ɽ": ("retroflex", "tap", "voiced"),
    "r": ("alveolar", "trill", "voiced"), "ʀ": ("uvular", "trill", "voiced"),
    "t͡s": ("alveolar", "affricate", "voiceless"), "d͡z": ("alveolar", "affricate", "voiced"),
    "t͡ʃ": ("postalveolar", "affricate", "voiceless"), "d͡ʒ": ("postalveolar", "affricate", "voiced"),
    "t͡ɕ": ("palatal", "affricate", "voiceless"), "d͡ʑ": ("palatal", "affricate", "voiced"),
    "k͡x": ("velar", "affricate", "voiceless"),
}

VOWELS: dict[str, tuple[str, str, str]] = {
    # base: (height, backness, rounding)
    "i": ("close", "front", "unrounded"), "y": ("close", "front", "rounded"),
    "ɨ": ("close", "central", "unrounded"), "ʉ": ("close", "central", "rounded"),
    "ɯ": ("close", "back", "unrounded"), "u": ("close", "back", "rounded"),
    "ɪ": ("near_close", "front", "unrounded"), "ʏ": ("near_close", "front", "rounded"),
    "ʊ": ("near_close", "back", "rounded"),
    "e": ("close_mid", "front", "unrounded"), "ø": ("close_mid", "front", "rounded"),
    "ɘ": ("close_mid", "central", "unrounded"), "ɵ": ("close_mid", "central", "rounded"),
    "ɤ": ("close_mid", "back", "unrounded"), "o": ("close_mid", "back", "rounded"),
    "ə": ("mid", "central", "unrounded"),
    "ɛ": ("open_mid", "front", "unrounded"), "œ": ("open_mid", "front", "rounded"),
    "ɜ": ("open_mid", "central", "unrounded"), "ɞ": ("open_mid", "central", "rounded"),
    "ʌ": ("open_mid", "back", "unrounded"), "ɔ": ("open_mid", "back", "rounded"),
    "æ": ("near_open", "front", "unrounded"), "ɐ": ("near_open", "central", "unrounded"),
    "a": ("open", "front", "unrounded"), "ɶ": ("open", "front", "rounded"),
    "ɑ": ("open", "back", "unrounded"), "ɒ": ("open", "back", "rounded"),
}

VOWEL_BASES = frozenset(VOWELS)
TONE_CHARS = "˥˦˧˨˩"
#: tone identity, from IPA tone letters or combining accent marks.
#: The correspondence between a combining accent and a register tone is
#: orthography-specific; only the *identity* is used here (it is what keeps two
#: distinct symbols from collapsing and what a counterfactual direction needs).
TONE_BY_CHAR = {
    "˥": "tone_1", "˦": "tone_2", "˧": "tone_3", "˨": "tone_4", "˩": "tone_5",
    "\u0301": "tone_1",  # combining acute
    "\u030b": "tone_1",
    "\u0304": "tone_3",  # combining macron
    "\u0302": "tone_4",  # combining circumflex
    "\u030c": "tone_4",  # combining caron
    "\u0300": "tone_5",  # combining grave
    "\u030f": "tone_5",
}
LENGTH_CHARS = "ːˑ"
STRESS_CHARS = "ˈˌ"

# modifier character -> flag it sets on the segment
MODIFIER_FLAGS = {
    "ʰ": "aspirated", "ʱ": "aspirated",
    "ʷ": "labialized", "ʲ": "palatalized", "ˠ": "velarized",
    "ˤ": "pharyngealized", "ˁ": "pharyngealized", "˞": "rhoticized",
    "\u0303": "nasalized",  # combining tilde
    "\u0329": "syllabic", "\u032f": "syllabic",  # combining vertical line below / inverted breve below
    "\u031a": "unreleased",  # combining left angle above
    "\u02d0": "long", "\u02d1": "long",
}

UNKNOWN = ("unknown", "unknown", "unknown")


def _base_kind(base: str) -> str:
    if base in CONSONANTS:
        return "consonant"
    if base in VOWELS:
        return "vowel"
    if base in TONE_CHARS:
        return "tone"
    if base in LENGTH_CHARS:
        return "length"
    if base in STRESS_CHARS:
        return "stress"
    if base == "\u2581":
        return "marker"
    return "unknown"


def features_of_key(key: str) -> dict[str, str | float]:
    """Feature dict for a *symbol key* (base, a modifier, a marker, or a bundle)."""
    out: dict[str, str | float] = {flag: 0.0 for flag in FLAGS}
    out["place"] = out["manner"] = out["voicing"] = "unknown"
    out["height"] = out["backness"] = out["rounding"] = "unknown"
    if key == "\u2581":
        out["marker"] = 1.0
        return out
    if key in TONE_BY_CHAR:
        out[TONE_BY_CHAR[key]] = 1.0
        return out
    if key in STRESS_CHARS:
        out["stressed"] = 1.0
        return out
    if key in LENGTH_CHARS:
        out["long"] = 1.0
        return out
    if key in CONSONANTS:
        out["place"], out["manner"], out["voicing"] = CONSONANTS[key]
        if key in ("w", "ɥ"):
            # labial-velar / labial-palatal approximants: without the labial
            # flag they collide with ɰ / j in the feature space
            out["labialized"] = 1.0
        return out
    if key in VOWELS:
        out["manner"] = "vowel"
        out["voicing"] = "voiced"
        out["height"], out["backness"], out["rounding"] = VOWELS[key]
        return out
    if len(key) == 1:
        # a precomposed character the tables do not list (e.g. "á"): decompose it
        # so it inherits the base vowel and the tone identity of its marks
        import unicodedata

        parts = unicodedata.normalize("NFD", key)
        if len(parts) > 1 and _base_kind(parts[0]) != "unknown":
            merged = features_of_key(parts[0])
            for ch in parts[1:]:
                flag = MODIFIER_FLAGS.get(ch) or TONE_BY_CHAR.get(ch)
                if flag:
                    merged[flag] = 1.0
            return merged
    if len(key) > 1:
        # bundled key (seg_comp) or a tie-bar chain
        base = _longest_known_base(key)
        if base is not None:
            merged = features_of_key(base)
            for ch in key[len(base):]:
                flag = MODIFIER_FLAGS.get(ch) or TONE_BY_CHAR.get(ch)
                if flag:
                    merged[flag] = 1.0
            return merged
    out["place"] = out["manner"] = out["voicing"] = "unknown"
    return out


def _longest_known_base(key: str) -> str | None:
    for size in range(min(3, len(key)), 0, -1):
        cand = key[:size]
        if cand in CONSONANTS or cand in VOWELS or cand in TONE_CHARS or cand in LENGTH_CHARS:
            return cand
    return None


def segment_features(seg: Segment) -> dict[str, str | float]:
    """Features of a *segment* (base + its simultaneous modifiers + stress flag)."""
    feats = features_of_key(seg.bundled) if seg.modifiers else features_of_key(seg.base)
    if seg.stress:
        feats["stressed"] = 1.0
    return feats


# --------------------------------------------------------------------------- vectorizer


@dataclass(frozen=True)
class FeatureSpace:
    """A fixed-order categorical encoding; ``dim`` is its width."""

    blocks: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("place", PLACES),
        ("manner", MANNERS),
        ("voicing", VOICING),
        ("height", HEIGHTS),
        ("backness", BACKNESS),
        ("rounding", ("unrounded", "rounded", "unknown")),
    )
    flags: tuple[str, ...] = FLAGS

    @property
    def dim(self) -> int:
        return sum(len(levels) for _, levels in self.blocks) + len(self.flags)

    def vectorize(self, feats: dict[str, str | float]) -> list[float]:
        out: list[float] = []
        for name, levels in self.blocks:
            value = feats.get(name, "unknown")
            if value not in levels:
                raise ValueError(f"feature {name}={value!r} is not in {levels}")
            out.extend(1.0 if value == level else 0.0 for level in levels)
        out.extend(float(feats.get(flag, 0.0)) for flag in self.flags)
        return out

    def names(self) -> list[str]:
        out: list[str] = []
        for name, levels in self.blocks:
            out.extend(f"{name}={level}" for level in levels)
        out.extend(self.flags)
        return out


DEFAULT_SPACE = FeatureSpace()


def vectors_for_keys(keys: list[str], space: FeatureSpace = DEFAULT_SPACE) -> dict[str, list[float]]:
    return {key: space.vectorize(features_of_key(key)) for key in keys}


# --------------------------------------------------------------------------- collision audit


def collision_report(keys: list[str], space: FeatureSpace = DEFAULT_SPACE) -> dict:
    """Which distinct symbols does this feature representation conflate?

    A collision means the factorized representation has *no information* to
    distinguish the two keys, so any conclusion about them must come from the
    atomic row.  Reported, never silently ignored.
    """
    vecs = vectors_for_keys(keys, space=space)
    groups: dict[tuple[float, ...], list[str]] = {}
    for key, vec in vecs.items():
        groups.setdefault(tuple(vec), []).append(key)
    collisions = [sorted(v) for v in groups.values() if len(v) > 1]
    unresolved = sorted(k for k in keys if features_of_key(k)["manner"] == "unknown"
                        and features_of_key(k)["place"] == "unknown"
                        and not any(features_of_key(k)[flag] for flag in FLAGS))
    return {
        "feature_dim": space.dim,
        "n_keys": len(keys),
        "n_distinct_vectors": len(groups),
        "collisions": sorted(collisions),
        "n_collisions": len(collisions),
        "colliding_keys": sorted({k for group in collisions for k in group}),
        "unresolved_keys": unresolved,
        "coverage": 1.0 - len(unresolved) / max(1, len(keys)),
    }


def differing_features(a: str, b: str, space: FeatureSpace = DEFAULT_SPACE) -> list[str]:
    """Human-readable list of the declared features on which two keys differ."""
    fa, fb = features_of_key(a), features_of_key(b)
    out = []
    for name, _ in space.blocks:
        if fa.get(name) != fb.get(name):
            out.append(f"{name}:{fa.get(name)}->{fb.get(name)}")
    for flag in space.flags:
        if float(fa.get(flag, 0.0)) != float(fb.get(flag, 0.0)):
            out.append(flag)
    return out


def single_feature_pairs(keys: list[str], space: FeatureSpace = DEFAULT_SPACE) -> dict[str, list[tuple[str, str]]]:
    """Symbol pairs that differ in exactly one declared feature.

    These are the only pairs usable for a *counterfactual feature direction*:
    their embedding difference is attributable to one feature.
    """
    out: dict[str, list[tuple[str, str]]] = {}
    for a, b in itertools.combinations(sorted(keys), 2):
        diff = differing_features(a, b, space=space)
        if len(diff) != 1:
            continue
        out.setdefault(diff[0], []).append((a, b))
    return dict(sorted(out.items(), key=lambda kv: (-len(kv[1]), kv[0])))


def modifier_roles_present(segments: list[Segment]) -> set[str]:
    return {m for seg in segments for m in seg.modifiers if is_modifier(m)}

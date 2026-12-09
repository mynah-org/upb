"""[g2p_microtrain copy: UP2 fix, FEATURE_DIM is 87 at runtime] Canonical IPA segmentation, 69-D (historical text; 87-D at runtime) articulatory+manner+suprasegmental features, and holdout utilities.

Pure Python (no torch/tokenizer dependency). Shared identically by training, distillation,
free-running serving, and evaluation to guarantee zero train/inference preprocessing drift.

Key properties:
  - Always normalizes to NFC; explicitly canonicalizes ASCII `g` (U+0067) -> IPA `ɡ` (U+0261).
  - Bundles simultaneous diacritics/ties into one compact segment (keeping prefix lengths
    safely within Pocket's ~50-token comfort zone), with optional sequential modifier ablation.
  - Explicitly distinguishes alveolar trill `r` vs tap `ɾ`, clicks, implosives, ejectives,
    affricates, quantity (`long`, `half_long`), stress, Chao 1-5 tone contours, and both
    `word_initial` and `word_final` boundary flags.
  - Supports open-vocabulary zero-shot unseen `(base x modifier)` segments on the fly!
"""
from __future__ import annotations

import random
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field

STRESS = {"ˈ": "stress_primary", "ˌ": "stress_secondary"}
TIES = {"͡", "͜", "\u200d"}  # tie above, tie below, ZWJ
TONE_LEVEL = {"˥": 5, "˦": 4, "˧": 3, "˨": 2, "˩": 1}
PUNCTUATION = set(".,;:!?…-—–\"'()[]¿¡«»")

SPACING_MODIFIERS = {
    "ː": "long",
    "ˑ": "half_long",
    "ʰ": "aspirated",
    "ʱ": "breathy",
    "ʷ": "labialized",
    "ʲ": "palatalized",
    "ˠ": "velarized",
    "ˤ": "pharyngealized",
    "ˁ": "pharyngealized",
    "˞": "rhotic",
    "ⁿ": "prenasalized",
    "ʼ": "ejective",
    "ˡ": "lateral_release",
}

COMBINING = {
    "\u0303": "nasalized",
    "\u0329": "syllabic",
    "\u030d": "syllabic",
    "\u032f": "nonsyllabic",
    "\u031a": "unreleased",
    "\u032a": "dental_diacritic",
    "\u031d": "raised",
    "\u031e": "lowered",
    "\u031f": "advanced",
    "\u0320": "retracted",
    "\u0324": "breathy",
    "\u0330": "creaky",
    "\u0334": "velarized",
    "\u0325": "devoiced",
    "\u030a": "devoiced",
    "\u032c": "voiced_diacritic",
    "\u0339": "more_rounded",
    "\u031c": "less_rounded",
    "\u033b": "laminal",
    "\u033a": "apical",
    "\u0308": "centralized",
    "\u033d": "centralized",
    "\u0306": "extra_short",
    "\u0301": "tone_high",
    "\u0300": "tone_low",
    "\u0304": "tone_mid",
    "\u0302": "tone_falling",
    "\u030c": "tone_rising",
}

PLACES = [
    "bilabial", "labiodental", "dental", "alveolar", "postalveolar",
    "retroflex", "palatal", "velar", "uvular", "pharyngeal", "glottal",
]
MANNERS = [
    "stop", "fricative", "affricate", "nasal", "trill", "tap",
    "approximant", "lateral", "click", "implosive",
]
HEIGHTS = ["open", "near_open", "open_mid", "mid", "close_mid", "near_close", "close"]
BACKNESS = ["front", "central", "back"]


def _c(place: str, manner: str, voice: int, **extra) -> dict:
    return {"kind": "consonant", "place": place.split("+"), "manner": manner.split("+"), "voice": voice, **extra}


def _v(height: str, back: str, rnd: int, **extra) -> dict:
    return {"kind": "vowel", "height": height, "backness": back, "round": rnd, **extra}


BASES: dict[str, dict] = {
    # stops
    "p": _c("bilabial", "stop", 0), "b": _c("bilabial", "stop", 1),
    "t": _c("alveolar", "stop", 0), "d": _c("alveolar", "stop", 1),
    "ʈ": _c("retroflex", "stop", 0), "ɖ": _c("retroflex", "stop", 1),
    "c": _c("palatal", "stop", 0), "ɟ": _c("palatal", "stop", 1),
    "k": _c("velar", "stop", 0), "ɡ": _c("velar", "stop", 1), "g": _c("velar", "stop", 1),
    "q": _c("uvular", "stop", 0), "ɢ": _c("uvular", "stop", 1),
    "ʔ": _c("glottal", "stop", 0),
    # nasals
    "m": _c("bilabial", "nasal", 1), "ɱ": _c("labiodental", "nasal", 1),
    "n": _c("alveolar", "nasal", 1), "ɳ": _c("retroflex", "nasal", 1),
    "ɲ": _c("palatal", "nasal", 1), "ŋ": _c("velar", "nasal", 1), "ɴ": _c("uvular", "nasal", 1),
    # trills & taps (explicitly distinct manners!)
    "ʙ": _c("bilabial", "trill", 1), "r": _c("alveolar", "trill", 1), "ʀ": _c("uvular", "trill", 1),
    "ɾ": _c("alveolar", "tap", 1), "ɽ": _c("retroflex", "tap", 1), "ⱱ": _c("labiodental", "tap", 1),
    # fricatives
    "ɸ": _c("bilabial", "fricative", 0), "β": _c("bilabial", "fricative", 1),
    "f": _c("labiodental", "fricative", 0), "v": _c("labiodental", "fricative", 1),
    "θ": _c("dental", "fricative", 0), "ð": _c("dental", "fricative", 1),
    "s": _c("alveolar", "fricative", 0, sibilant=1), "z": _c("alveolar", "fricative", 1, sibilant=1),
    "ʃ": _c("postalveolar", "fricative", 0, sibilant=1), "ʒ": _c("postalveolar", "fricative", 1, sibilant=1),
    "ʂ": _c("retroflex", "fricative", 0, sibilant=1), "ʐ": _c("retroflex", "fricative", 1, sibilant=1),
    "ɕ": _c("postalveolar+palatal", "fricative", 0, sibilant=1),
    "ʑ": _c("postalveolar+palatal", "fricative", 1, sibilant=1),
    "ç": _c("palatal", "fricative", 0), "ʝ": _c("palatal", "fricative", 1),
    "x": _c("velar", "fricative", 0), "ɣ": _c("velar", "fricative", 1),
    "χ": _c("uvular", "fricative", 0), "ʁ": _c("uvular", "fricative", 1),
    "ħ": _c("pharyngeal", "fricative", 0), "ʕ": _c("pharyngeal", "fricative", 1),
    "h": _c("glottal", "fricative", 0), "ɦ": _c("glottal", "fricative", 1),
    "ɬ": _c("alveolar", "fricative+lateral", 0), "ɮ": _c("alveolar", "fricative+lateral", 1),
    # approximants & laterals
    "ʋ": _c("labiodental", "approximant", 1), "ɹ": _c("alveolar", "approximant", 1),
    "ɻ": _c("retroflex", "approximant", 1), "j": _c("palatal", "approximant", 1),
    "ɰ": _c("velar", "approximant", 1), "w": _c("bilabial+velar", "approximant", 1),
    "ɥ": _c("bilabial+palatal", "approximant", 1), "l": _c("alveolar", "approximant+lateral", 1),
    "ɭ": _c("retroflex", "approximant+lateral", 1), "ʎ": _c("palatal", "approximant+lateral", 1),
    "ʟ": _c("velar", "approximant+lateral", 1), "ɫ": _c("alveolar", "approximant+lateral", 1, velarized=1),
    # clicks & implosives
    "ʘ": _c("bilabial", "click", 0), "ǀ": _c("dental", "click", 0), "ǃ": _c("postalveolar", "click", 0),
    "ǂ": _c("palatal", "click", 0), "ǁ": _c("alveolar", "click+lateral", 0),
    "ɓ": _c("bilabial", "implosive", 1), "ɗ": _c("alveolar", "implosive", 1),
    "ʄ": _c("palatal", "implosive", 1), "ɠ": _c("velar", "implosive", 1), "ʛ": _c("uvular", "implosive", 1),
    # vowels
    "i": _v("close", "front", 0), "y": _v("close", "front", 1),
    "ɨ": _v("close", "central", 0), "ʉ": _v("close", "central", 1),
    "ɯ": _v("close", "back", 0), "u": _v("close", "back", 1),
    "ɪ": _v("near_close", "front", 0), "ʏ": _v("near_close", "front", 1), "ʊ": _v("near_close", "back", 1),
    "e": _v("close_mid", "front", 0), "ø": _v("close_mid", "front", 1),
    "ɘ": _v("close_mid", "central", 0), "ɵ": _v("close_mid", "central", 1),
    "ɤ": _v("close_mid", "back", 0), "o": _v("close_mid", "back", 1),
    "ə": _v("mid", "central", 0), "ɚ": _v("mid", "central", 0, rhotic=1),
    "ɛ": _v("open_mid", "front", 0), "œ": _v("open_mid", "front", 1),
    "ɜ": _v("open_mid", "central", 0), "ɝ": _v("open_mid", "central", 0, rhotic=1),
    "ɞ": _v("open_mid", "central", 1), "ʌ": _v("open_mid", "back", 0), "ɔ": _v("open_mid", "back", 1),
    "æ": _v("near_open", "front", 0), "ɐ": _v("near_open", "central", 0),
    "a": _v("open", "front", 0), "ɶ": _v("open", "front", 1),
    "ɑ": _v("open", "back", 0), "ɒ": _v("open", "back", 1),
}

_MOD_FLAGS = sorted({*SPACING_MODIFIERS.values(), *COMBINING.values(), "sibilant"})
FEATURE_NAMES: list[str] = (
    ["is_consonant", "is_vowel", "is_stress", "is_punctuation", "word_initial", "word_final"]
    + [f"place_{p}" for p in PLACES]
    + [f"manner_{m}" for m in MANNERS]
    + ["voiced"]
    + [f"height_ge_{h}" for h in HEIGHTS[1:]]
    + [f"back_{b}" for b in BACKNESS]
    + ["round"]
    + _MOD_FLAGS
    + ["stress_primary", "stress_secondary"]
    + [f"tone_start_{i}" for i in range(1, 6)]
    + [f"tone_end_{i}" for i in range(1, 6)]
    + ["unknown_symbol"]
)
FEATURE_INDEX = {n: i for i, n in enumerate(FEATURE_NAMES)}
FEATURE_DIM = len(FEATURE_NAMES)
assert len(FEATURE_INDEX) == FEATURE_DIM


@dataclass(frozen=True)
class SegmenterConfig:
    stress: str = "attach"  # attach keeps prefix shorter (~1.2-1.4x Unigram); separate is ablatable
    sequential_modifiers: tuple[str, ...] = ()
    canonicalize_ascii_g: bool = True
    keep_punctuation: bool = True
    feature_version: int = 1  # 2: ç parsed as one base, ᵻ a vowel, ᵑ / ᶢ prefix modifiers (opt-in; version 1 unchanged)

    def __post_init__(self):
        if self.stress not in ("attach", "separate"):
            raise ValueError(f"stress must be 'attach' or 'separate', got {self.stress!r}")
        bad = [m for m in self.sequential_modifiers if m not in SPACING_MODIFIERS]
        if bad:
            raise ValueError(f"invalid sequential_modifiers: {bad}")

    def to_json(self) -> dict:
        d = asdict(self)
        d["sequential_modifiers"] = list(self.sequential_modifiers)
        if d.get("feature_version", 1) == 1:
            d.pop("feature_version", None)  # version-1 configurations keep their original serialisation
        return d

    @classmethod
    def from_json(cls, d: dict) -> "SegmenterConfig":
        return cls(
            stress=d["stress"],
            sequential_modifiers=tuple(d["sequential_modifiers"]),
            canonicalize_ascii_g=bool(d["canonicalize_ascii_g"]),
            keep_punctuation=bool(d["keep_punctuation"]),
            feature_version=int(d.get("feature_version", 1)),
        )


@dataclass(frozen=True)
class SegmentToken:
    text: str
    word_initial: bool
    word_final: bool


def normalize_ipa(text: str, cfg: SegmenterConfig) -> str:
    s = unicodedata.normalize("NFC", text)
    if cfg.canonicalize_ascii_g:
        s = s.replace("g", "ɡ")
    return s


def _is_combining(ch: str) -> bool:
    return unicodedata.combining(ch) != 0 and ch not in TIES


def segment_word(word: str, cfg: SegmenterConfig) -> list[str]:
    out: list[str] = []
    joining = False
    pending = ""
    for ch in unicodedata.normalize("NFD", word):
        if ch.isspace():
            raise ValueError("segment_word received whitespace")
        if ch in STRESS:
            if cfg.stress == "separate":
                out.append(ch)
            else:
                pending += ch
            joining = False
            continue
        if cfg.feature_version >= 2 and ch in PREFIX_MODIFIERS_V2:
            pending += ch
            joining = False
            continue
        attaches = (
            _is_combining(ch)
            or ch in TIES
            or ch in TONE_LEVEL
            or (ch in SPACING_MODIFIERS and ch not in cfg.sequential_modifiers)
        )
        can_attach = bool(out) and out[-1] not in STRESS and not pending
        if attaches and can_attach:
            out[-1] += ch
            joining = ch in TIES
            continue
        if joining and can_attach:
            out[-1] += ch
            joining = False
            continue
        if ch in PUNCTUATION and not cfg.keep_punctuation:
            continue
        out.append(pending + ch)
        pending = ""
        joining = False
    if pending:
        out.append(pending)
    return [unicodedata.normalize("NFC", s) for s in out]


def segment_utterance(text: str, cfg: SegmenterConfig) -> list[SegmentToken]:
    """Convert IPA text into a flat list of `SegmentToken`s with word-initial/final flags."""
    norm = normalize_ipa(text, cfg)
    tokens: list[SegmentToken] = []
    for raw_word in norm.split():
        segs = segment_word(raw_word, cfg)
        n = len(segs)
        for i, seg in enumerate(segs):
            tokens.append(SegmentToken(text=seg, word_initial=(i == 0), word_final=(i == n - 1)))
    return tokens


@dataclass
class _Parsed:
    bases: list[str] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)
    tones: list[int] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


PREFIX_MODIFIERS_V2 = {"ᵑ": "nasalized", "ᶢ": "voiced_diacritic"}  # click accompaniments written before the click
BASES_V2 = {**BASES, "ᵻ": _v("near_close", "central", 0)}


def _parse_segment(seg: str, version: int = 1) -> _Parsed:
    p = _Parsed()
    chars = unicodedata.normalize("NFD", seg)
    if version >= 2:
        chars = chars.replace("c\u0327", "ç")  # NFD splits ç into c + cedilla; keep it as the palatal fricative
    for ch in chars:
        if version >= 2 and ch in PREFIX_MODIFIERS_V2:
            p.flags.add(PREFIX_MODIFIERS_V2[ch])
        elif version >= 2 and ch in ("ç", "ᵻ"):
            p.bases.append(ch)
        elif ch in STRESS:
            p.flags.add(STRESS[ch])
        elif ch in TIES:
            p.flags.add("_tied")
        elif ch in TONE_LEVEL:
            p.tones.append(TONE_LEVEL[ch])
        elif ch in SPACING_MODIFIERS:
            p.flags.add(SPACING_MODIFIERS[ch])
        elif ch in COMBINING:
            p.flags.add(COMBINING[ch])
        elif ch in BASES:
            p.bases.append(ch)
        elif ch in PUNCTUATION:
            p.flags.add("_punct")
        else:
            p.unknown.append(ch)
    return p


def segment_feature_vector(
    segment: str,
    word_initial: bool = False,
    word_final: bool = False,
    allow_unknown: bool = True,
    version: int = 1,
) -> list[float]:
    """Compute the FEATURE_DIM-D (87 at runtime) articulatory + manner+ + suprasegmental vector for ANY IPA segment."""
    p = _parse_segment(segment, version)
    if p.unknown and not allow_unknown:
        raise ValueError(f"unknown IPA characters in {segment!r}: {[f'U+{ord(c):04X}' for c in p.unknown]}")

    vec = [0.0] * FEATURE_DIM

    def on(name: str) -> None:
        vec[FEATURE_INDEX[name]] = 1.0

    if p.unknown:
        on("unknown_symbol")
    if word_initial:
        on("word_initial")
    if word_final:
        on("word_final")
    if "_punct" in p.flags:
        on("is_punctuation")
    for sname in ("stress_primary", "stress_secondary"):
        if sname in p.flags:
            on(sname)
            if not p.bases:
                on("is_stress")

    specs = [(BASES_V2 if version >= 2 else BASES)[b] for b in p.bases]
    cons = [s for s in specs if s["kind"] == "consonant"]
    vows = [s for s in specs if s["kind"] == "vowel"]
    if cons:
        on("is_consonant")
        manners = [m for s in cons for m in s["manner"]]
        if "_tied" in p.flags and len(cons) == 2 and "stop" in cons[0]["manner"] and "fricative" in cons[1]["manner"]:
            manners = ["affricate"] + [m for m in cons[1]["manner"] if m != "fricative"]
            places = cons[1]["place"]
        else:
            places = [pl for s in cons for pl in s["place"]]
        for pl in places:
            on(f"place_{pl}")
        for m in manners:
            on(f"manner_{m}")
        voiced = cons[0]["voice"]
        if "devoiced" in p.flags:
            voiced = 0
        if "voiced_diacritic" in p.flags:
            voiced = 1
        if voiced:
            on("voiced")
        for s in cons:
            for extra in ("sibilant", "velarized"):
                if s.get(extra):
                    on(extra)
    if vows:
        on("is_vowel")
        v = vows[0]
        h_idx = HEIGHTS.index(v["height"])
        for h in HEIGHTS[1 : h_idx + 1]:
            on(f"height_ge_{h}")
        on(f"back_{v['backness']}")
        if v["round"]:
            on("round")
        if v.get("rhotic"):
            on("rhotic")
        if "devoiced" not in p.flags:
            on("voiced")

    for fl in p.flags:
        if fl in FEATURE_INDEX and not fl.startswith("stress_"):
            on(fl)
    if p.tones:
        on(f"tone_start_{p.tones[0]}")
        on(f"tone_end_{p.tones[-1]}")
    return vec


def build_feature_derangement(segments: list[str], seed: int) -> dict[str, str]:
    """Deterministic derangement mapping each segment -> a DIFFERENT segment's phonetic vector.

    Used by `contextual_shuffled_features` negative control: preserves exact feature
    density, sharing topology, and model capacity while breaking true phonetic mapping.
    """
    uniq = sorted(set(segments))
    if len(uniq) < 2:
        return {s: s for s in uniq}
    rng = random.Random(seed)
    order = list(range(len(uniq)))
    for _ in range(1000):
        rng.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            return {uniq[i]: uniq[order[i]] for i in range(len(uniq))}
    # Fallback cyclic shift (guaranteed derangement for len >= 2)
    return {uniq[i]: uniq[(i + 1) % len(uniq)] for i in range(len(uniq))}


def base_segment_key(segment: str) -> str:
    """Strip stress marks so holdout matching catches both stressed ˈɡ and unstressed ɡ."""
    return "".join(ch for ch in unicodedata.normalize("NFC", segment) if ch not in STRESS)


def find_compositional_holdout_candidates(
    rows: list[dict],
    cfg: SegmenterConfig,
    min_count: int = 10,
    min_feature_support: int = 2,
) -> list[dict]:
    """Identify valid compositional holdout targets where every active feature is supported elsewhere."""
    counts: Counter = Counter()
    for r in rows:
        for tok in segment_utterance(r["ipa"], cfg):
            counts[base_segment_key(tok.text)] += 1

    feat_sets: dict[str, frozenset[str]] = {}
    for seg in counts:
        vec = segment_feature_vector(seg, word_initial=False, word_final=False, allow_unknown=True,
                                     version=cfg.feature_version)  # UP2: the configured version, not v1
        active = frozenset(FEATURE_NAMES[i] for i, v in enumerate(vec) if v > 0.5)
        if active and "is_punctuation" not in active and "is_stress" not in active and "unknown_symbol" not in active:
            feat_sets[seg] = active

    out = []
    for seg, fs in feat_sets.items():
        if counts[seg] < min_count:
            continue
        others = {s: f for s, f in feat_sets.items() if s != seg}
        support = {f: sum(1 for o in others.values() if f in o) for f in fs}
        if min(support.values()) >= min_feature_support and all(o != fs for o in others.values()):
            n_rows = sum(1 for r in rows if any(base_segment_key(t.text) == seg for t in segment_utterance(r["ipa"], cfg)))
            out.append({
                "segment": seg,
                "tokens": counts[seg],
                "rows": n_rows,
                "row_share": n_rows / max(len(rows), 1),
                "min_feature_support": min(support.values()),
                "features": sorted(fs),
            })
    return sorted(out, key=lambda d: (d["row_share"], -d["tokens"]))


def apply_compositional_holdout(
    train_rows: list[dict],
    eval_rows: list[dict],
    holdout_segments: set[str],
    cfg: SegmenterConfig,
) -> dict:
    """Remove all training rows containing any held-out segment (ignoring stress prefix)."""
    targets = {base_segment_key(normalize_ipa(s, cfg)) for s in holdout_segments}

    def has_target(row: dict) -> bool:
        return any(base_segment_key(t.text) in targets for t in segment_utterance(row["ipa"], cfg))

    tr_keep = [r for r in train_rows if not has_target(r)]
    ev_held = [r for r in eval_rows if has_target(r)]
    ev_seen = [r for r in eval_rows if not has_target(r)]
    if not tr_keep:
        raise RuntimeError(f"holdout {sorted(targets)} removed every training row")
    if not ev_held:
        raise RuntimeError(f"no eval rows contain holdout segments {sorted(targets)}")
    return {
        "train": tr_keep,
        "eval_seen": ev_seen,
        "eval_heldout": ev_held,
        "removed_train_rows": len(train_rows) - len(tr_keep),
        "holdout_targets": sorted(targets),
    }

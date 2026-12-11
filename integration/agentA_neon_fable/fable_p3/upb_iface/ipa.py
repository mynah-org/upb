"""IPA normalisation, compact segmentation and phonetic features.

Pure Python (no torch, no tokenizer). This is the single source of truth used by
the trainer, the free-running generator, the scorer and the planning tools.

Segment model
-------------
A *segment* is one base symbol plus everything that is articulated with it:
combining diacritics, spacing modifiers, tone letters, and a second base joined
by a tie bar or zero-width joiner (affricates, double articulations).
Stress marks and (optionally) length/aspiration are *sequential* symbols and
become their own segments when the configuration says so.

Segmentation is performed on the NFD form and every segment is returned in NFC,
so the result does not depend on whether the input was composed.
"""
from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass, field

STRESS = {"ˈ": "stress_primary", "ˌ": "stress_secondary"}
TIES = {"͡", "͜", "‍"}  # tie above, tie below, zero-width joiner
TONE_LEVEL = {"˥": 5, "˦": 4, "˧": 3, "˨": 2, "˩": 1}
PUNCTUATION = set(".,;:!?…-—–\"'()[]¿¡«»")

# spacing modifier -> feature
SPACING_MODIFIERS = {
    "ː": "long", "ˑ": "half_long", "ʰ": "aspirated", "ʱ": "breathy", "ʷ": "labialized",
    "ʲ": "palatalized", "ˠ": "velarized", "ˤ": "pharyngealized", "ˁ": "pharyngealized",
    "˞": "rhotic", "ⁿ": "prenasalized", "ʼ": "ejective", "ˡ": "lateral_release",
}
# combining mark -> feature (None = handled specially)
COMBINING = {
    "̃": "nasalized", "̩": "syllabic", "̍": "syllabic", "̯": "nonsyllabic",
    "̚": "unreleased", "̪": "dental_diacritic", "̝": "raised", "̞": "lowered",
    "̟": "advanced", "̠": "retracted", "̤": "breathy", "̰": "creaky",
    "̴": "velarized", "̥": "devoiced", "̊": "devoiced", "̬": "voiced_diacritic",
    "̹": "more_rounded", "̜": "less_rounded", "̻": "laminal", "̺": "apical",
    "̈": "centralized", "̽": "centralized", "̆": "extra_short",
    # tone diacritics on vowels
    "́": "tone_high", "̀": "tone_low", "̄": "tone_mid", "̂": "tone_falling",
    "̌": "tone_rising",
}

PLACES = ["bilabial", "labiodental", "dental", "alveolar", "postalveolar", "retroflex", "palatal",
          "velar", "uvular", "pharyngeal", "glottal"]
MANNERS = ["stop", "fricative", "affricate", "nasal", "trill", "tap", "approximant", "lateral",
           "click", "implosive"]
HEIGHTS = ["open", "near_open", "open_mid", "mid", "close_mid", "near_close", "close"]  # ordinal
BACKNESS = ["front", "central", "back"]


def _c(place: str, manner: str, voice: int, **extra) -> dict:
    return {"kind": "consonant", "place": place.split("+"), "manner": manner.split("+"), "voice": voice, **extra}


def _v(height: str, back: str, rnd: int, **extra) -> dict:
    return {"kind": "vowel", "height": height, "backness": back, "round": rnd, **extra}


BASES: dict[str, dict] = {
    # stops
    "p": _c("bilabial", "stop", 0), "b": _c("bilabial", "stop", 1), "t": _c("alveolar", "stop", 0),
    "d": _c("alveolar", "stop", 1), "ʈ": _c("retroflex", "stop", 0), "ɖ": _c("retroflex", "stop", 1),
    "c": _c("palatal", "stop", 0), "ɟ": _c("palatal", "stop", 1), "k": _c("velar", "stop", 0),
    "ɡ": _c("velar", "stop", 1), "g": _c("velar", "stop", 1), "q": _c("uvular", "stop", 0),
    "ɢ": _c("uvular", "stop", 1), "ʔ": _c("glottal", "stop", 0),
    # nasals
    "m": _c("bilabial", "nasal", 1), "ɱ": _c("labiodental", "nasal", 1), "n": _c("alveolar", "nasal", 1),
    "ɳ": _c("retroflex", "nasal", 1), "ɲ": _c("palatal", "nasal", 1), "ŋ": _c("velar", "nasal", 1),
    "ɴ": _c("uvular", "nasal", 1),
    # trills and taps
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
    # approximants and laterals
    "ʋ": _c("labiodental", "approximant", 1), "ɹ": _c("alveolar", "approximant", 1),
    "ɻ": _c("retroflex", "approximant", 1), "j": _c("palatal", "approximant", 1),
    "ɰ": _c("velar", "approximant", 1), "w": _c("bilabial+velar", "approximant", 1),
    "ɥ": _c("bilabial+palatal", "approximant", 1), "l": _c("alveolar", "approximant+lateral", 1),
    "ɭ": _c("retroflex", "approximant+lateral", 1), "ʎ": _c("palatal", "approximant+lateral", 1),
    "ʟ": _c("velar", "approximant+lateral", 1), "ɫ": _c("alveolar", "approximant+lateral", 1, velarized=1),
    # clicks and implosives
    "ʘ": _c("bilabial", "click", 0), "ǀ": _c("dental", "click", 0), "ǃ": _c("postalveolar", "click", 0),
    "ǂ": _c("palatal", "click", 0), "ǁ": _c("alveolar", "click+lateral", 0),
    "ɓ": _c("bilabial", "implosive", 1), "ɗ": _c("alveolar", "implosive", 1),
    "ʄ": _c("palatal", "implosive", 1), "ɠ": _c("velar", "implosive", 1), "ʛ": _c("uvular", "implosive", 1),
    # vowels
    "i": _v("close", "front", 0), "y": _v("close", "front", 1), "ɨ": _v("close", "central", 0),
    "ʉ": _v("close", "central", 1), "ɯ": _v("close", "back", 0), "u": _v("close", "back", 1),
    "ɪ": _v("near_close", "front", 0), "ʏ": _v("near_close", "front", 1), "ʊ": _v("near_close", "back", 1),
    "e": _v("close_mid", "front", 0), "ø": _v("close_mid", "front", 1), "ɘ": _v("close_mid", "central", 0),
    "ɵ": _v("close_mid", "central", 1), "ɤ": _v("close_mid", "back", 0), "o": _v("close_mid", "back", 1),
    "ə": _v("mid", "central", 0), "ɚ": _v("mid", "central", 0, rhotic=1),
    "ɛ": _v("open_mid", "front", 0), "œ": _v("open_mid", "front", 1), "ɜ": _v("open_mid", "central", 0),
    "ɝ": _v("open_mid", "central", 0, rhotic=1), "ɞ": _v("open_mid", "central", 1),
    "ʌ": _v("open_mid", "back", 0), "ɔ": _v("open_mid", "back", 1),
    "æ": _v("near_open", "front", 0), "ɐ": _v("near_open", "central", 0),
    "a": _v("open", "front", 0), "ɶ": _v("open", "front", 1), "ɑ": _v("open", "back", 0),
    "ɒ": _v("open", "back", 1),
}

_BINARY = sorted({*SPACING_MODIFIERS.values(), *(v for v in COMBINING.values()), "sibilant"})
FEATURE_NAMES: list[str] = (
    ["is_consonant", "is_vowel", "is_stress", "is_punctuation", "word_initial"]
    + [f"place_{p}" for p in PLACES]
    + [f"manner_{m}" for m in MANNERS]
    + ["voiced"]
    + [f"height_ge_{h}" for h in HEIGHTS[1:]]  # thermometer: neighbouring heights share bits
    + [f"back_{b}" for b in BACKNESS]
    + ["round"]
    + _BINARY
    + ["stress_primary", "stress_secondary"]
    + [f"tone_start_{i}" for i in range(1, 6)]
    + [f"tone_end_{i}" for i in range(1, 6)]
    + ["unknown_symbol"]
)
_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
assert len(_INDEX) == len(FEATURE_NAMES), "duplicate feature name"


class UnknownSymbol(ValueError):
    """A character that the feature inventory does not describe."""


@dataclass(frozen=True)
class SegmentationConfig:
    """Everything that changes the segment sequence. Serialised into the interface contract."""

    stress: str = "separate"  # "separate": own segment before its syllable | "attach": prefix of next base
    sequential_modifiers: tuple[str, ...] = ()  # spacing modifiers emitted as their own segment, e.g. ("ː", "ʰ")
    char_map: tuple[tuple[str, str], ...] = ()  # explicit, recorded rewrites, e.g. (("g", "ɡ"),)
    keep_punctuation: bool = True

    def __post_init__(self):
        if self.stress not in ("separate", "attach"):
            raise ValueError(f"unsupported stress mode {self.stress!r}")
        bad = [m for m in self.sequential_modifiers if m not in SPACING_MODIFIERS]
        if bad:
            raise ValueError(f"sequential_modifiers must be spacing modifiers, got {bad}")

    def to_json(self) -> dict:
        d = asdict(self)
        d["sequential_modifiers"] = list(self.sequential_modifiers)
        d["char_map"] = [list(x) for x in self.char_map]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "SegmentationConfig":
        return cls(stress=d["stress"], sequential_modifiers=tuple(d["sequential_modifiers"]),
                   char_map=tuple((a, b) for a, b in d["char_map"]), keep_punctuation=d["keep_punctuation"])


def normalize_text(text: str, cfg: SegmentationConfig) -> str:
    """NFC plus the explicit character map. Nothing is rewritten implicitly."""
    text = unicodedata.normalize("NFC", text)
    for src, dst in cfg.char_map:
        text = text.replace(src, dst)
    return text


def _is_combining(ch: str) -> bool:
    return unicodedata.combining(ch) != 0 and ch not in TIES


def segment_word(word: str, cfg: SegmentationConfig) -> list[str]:
    """Split one whitespace-free word into compact segments (NFC strings)."""
    out: list[str] = []
    joining = False  # the previous character was a tie: the next base joins the current segment
    pending = ""  # stress waiting for its base in "attach" mode
    for ch in unicodedata.normalize("NFD", word):
        if ch.isspace():
            raise ValueError("segment_word expects a single word")
        if ch in STRESS:
            if cfg.stress == "separate":
                out.append(ch)
            else:
                pending += ch
            joining = False
            continue
        attaches = (_is_combining(ch) or ch in TIES or ch in TONE_LEVEL
                    or (ch in SPACING_MODIFIERS and ch not in cfg.sequential_modifiers))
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


def segment_text(text: str, cfg: SegmentationConfig) -> list[list[str]]:
    """Words (whitespace-delimited) of compact segments."""
    return [segment_word(w, cfg) for w in normalize_text(text, cfg).split()]


def flat_segments(text: str, cfg: SegmentationConfig) -> list[str]:
    return [s for word in segment_text(text, cfg) for s in word]


@dataclass
class Analysis:
    bases: list[str] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)
    tones: list[int] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


def analyse(segment: str) -> Analysis:
    a = Analysis()
    for ch in unicodedata.normalize("NFD", segment):
        if ch in STRESS:
            a.flags.add(STRESS[ch])
        elif ch in TIES:
            a.flags.add("_tied")
        elif ch in TONE_LEVEL:
            a.tones.append(TONE_LEVEL[ch])
        elif ch in SPACING_MODIFIERS:
            a.flags.add(SPACING_MODIFIERS[ch])
        elif ch in COMBINING:
            a.flags.add(COMBINING[ch])
        elif ch in BASES:
            a.bases.append(ch)
        elif ch in PUNCTUATION:
            a.flags.add("_punct")
        else:
            a.unknown.append(ch)
    return a


def segment_features(segment: str, word_initial: bool = False, allow_unknown: bool = False) -> list[float]:
    """Multi-hot feature vector of one segment, ordered as FEATURE_NAMES."""
    a = analyse(segment)
    if a.unknown and not allow_unknown:
        raise UnknownSymbol(f"segment {segment!r} contains undescribed characters "
                            f"{[f'U+{ord(c):04X}' for c in a.unknown]}")
    f = [0.0] * len(FEATURE_NAMES)

    def on(name: str) -> None:
        f[_INDEX[name]] = 1.0

    if a.unknown:
        on("unknown_symbol")
    if word_initial:
        on("word_initial")
    if "_punct" in a.flags:
        on("is_punctuation")
    for name in ("stress_primary", "stress_secondary"):
        if name in a.flags:
            on(name)
            if not a.bases:
                on("is_stress")
    specs = [BASES[b] for b in a.bases]
    consonants = [s for s in specs if s["kind"] == "consonant"]
    vowels = [s for s in specs if s["kind"] == "vowel"]
    if consonants:
        on("is_consonant")
        manners = [m for s in consonants for m in s["manner"]]
        # a tied stop + fricative is an affricate; its place is that of the release
        if "_tied" in a.flags and len(consonants) == 2 and "stop" in consonants[0]["manner"] \
                and "fricative" in consonants[1]["manner"]:
            manners = ["affricate"] + [m for m in consonants[1]["manner"] if m != "fricative"]
            places = consonants[1]["place"]
        else:
            places = [p for s in consonants for p in s["place"]]
        for p in places:
            on(f"place_{p}")
        for m in manners:
            on(f"manner_{m}")
        voiced = consonants[0]["voice"]
        if "devoiced" in a.flags:
            voiced = 0
        if "voiced_diacritic" in a.flags:
            voiced = 1
        if voiced:
            on("voiced")
        for s in consonants:
            for extra in ("sibilant", "velarized"):
                if s.get(extra):
                    on(extra)
    if vowels:
        on("is_vowel")
        v = vowels[0]  # a tied second vowel (diphthong written with a tie) keeps the nucleus features
        level = HEIGHTS.index(v["height"])
        for h in HEIGHTS[1:level + 1]:
            on(f"height_ge_{h}")
        on(f"back_{v['backness']}")
        if v["round"]:
            on("round")
        if v.get("rhotic"):
            on("rhotic")
        if "devoiced" not in a.flags:
            on("voiced")
    for flag in a.flags:
        if flag in _INDEX and not flag.startswith("stress_"):
            on(flag)
    if a.tones:
        on(f"tone_start_{a.tones[0]}")
        on(f"tone_end_{a.tones[-1]}")
    return f


def feature_dict(segment: str, word_initial: bool = False) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, segment_features(segment, word_initial)))


def active_features(segment: str) -> frozenset[str]:
    return frozenset(n for n, v in feature_dict(segment).items() if v)


def phone_string(text: str, cfg: SegmentationConfig | None = None, keep_length: bool = True) -> list[str]:
    """Base-character sequence used for recognition scoring: no stress, ties, tones, punctuation
    or diacritics; ASCII g and IPA ɡ are the same phone. Length marks are kept on request."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFD", text):
        if ch == "g":
            ch = "ɡ"
        if ch in BASES:
            out.append(ch)
        elif keep_length and ch == "ː" and out:
            out.append("ː")
    return out

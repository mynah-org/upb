"""Shared canonical segment and feature encoder for the actual UPB interface."""
from __future__ import annotations

import unicodedata


FEATURES = [
    "place_labial", "place_coronal", "place_dorsal", "place_pharyngeal",
    "manner_stop", "manner_fricative", "manner_nasal", "manner_liquid",
    "manner_tap", "manner_trill", "voice", "aspiration", "nasalization",
    "labialization", "palatalization", "pharyngealization", "vowel_high",
    "vowel_low", "vowel_back", "vowel_round", "length", "stress_primary",
    "stress_secondary", "tone_1", "tone_2", "tone_3", "tone_4", "tone_5",
    "language_es", "language_it",
]
MODIFIERS = set("ːˑ˞ʰʷʲˠˤ̩̯̃̚͡")
STRESS = {"ˈ", "ˌ"}
TONE = {"˥": "tone_1", "˦": "tone_2", "˧": "tone_3", "˨": "tone_4", "˩": "tone_5"}


def normalize_ipa(text: str) -> str:
    """NFC plus a single canonical IPA g (ASCII g is not a separate phone)."""
    return unicodedata.normalize("NFC", text).replace("g", "ɡ")


def canonical_segments(text: str) -> list[str]:
    """Return simultaneous gesture segments; stress attaches to the next base."""
    text = normalize_ipa(text)
    out: list[str] = []
    pending = ""
    for char in text:
        if char.isspace():
            if out and out[-1] != "<wb>": out.append("<wb>")
            pending = ""
            continue
        if char in STRESS:
            pending += char
            continue
        if unicodedata.combining(char) or char in MODIFIERS or char in TONE:
            candidates = [i for i, value in enumerate(out) if value != "<wb>"]
            if candidates and (char in TONE or out[-1] != "<wb>"):
                out[candidates[-1]] += char
            elif pending: pending += char
            continue
        if pending:
            out.append(pending + char)
            pending = ""
        else:
            out.append(char)
    if pending: out.append(pending)
    return out


def segment_base(segment: str) -> str:
    if segment.startswith("<"):
        return segment
    s = segment
    while s and (s[0] in STRESS or unicodedata.combining(s[0])): s = s[1:]
    return s[:1] or "<unk>"


def segment_features(segment: str, language: str) -> list[float]:
    s = normalize_ipa(segment)
    f = {key: 0.0 for key in FEATURES}
    if s.startswith("<"):
        f["language_es"] = float(language == "es")
        f["language_it"] = float(language == "it")
        return [f[key] for key in FEATURES]
    groups = {
        "place_labial": set("pbmɸβ"), "place_coronal": set("tdsznrlɾɹʃʒ"),
        "place_dorsal": set("kɡŋxɣ"), "place_pharyngeal": set("ʕħʢʜ"),
        "manner_stop": set("pbtdkɡ"), "manner_fricative": set("fvszʃʒxɣhθð"),
        "manner_nasal": set("mnŋɲ"), "manner_liquid": set("lrɹʎjɰ"),
    }
    for key, chars in groups.items():
        if any(c in s for c in chars): f[key] = 1.0
    if "ɾ" in s: f["manner_tap"] = 1.0
    if "r" in s and "ɾ" not in s: f["manner_trill"] = 1.0
    for key, chars in (("voice", set("bdɡvzʒɣ")), ("aspiration", {"ʰ"}), ("nasalization", {"̃"}),
                       ("labialization", {"ʷ"}), ("palatalization", {"ʲ"}),
                       ("pharyngealization", {"ˤ", "ˁ"}), ("vowel_high", set("ieyɪʏ")),
                       ("vowel_low", set("aɑæ")), ("vowel_back", set("uoɯɤ")),
                       ("vowel_round", set("uoyøʊʏ")), ("length", {"ː", "ˑ"}),
                       ("stress_primary", {"ˈ"}), ("stress_secondary", {"ˌ"})):
        if any(c in s for c in chars): f[key] = 1.0
    for tone_char, key in TONE.items():
        if tone_char in s: f[key] = 1.0
    f["language_es"] = float(language == "es")
    f["language_it"] = float(language == "it")
    return [f[key] for key in FEATURES]


def tokenizer_initialization(tokenizer, embedding, segment: str):
    """Initialize a new segment row from existing LUT rows, never silently reset it."""
    ids = list(tokenizer.tokenizer.encode(segment).ids)
    valid = [int(i) for i in ids if 0 <= int(i) < embedding.shape[0]]
    if not valid:
        return embedding[1].detach().clone(), "fallback"
    return embedding[valid].mean(0).detach().clone(), "exact" if len(valid) == 1 else "mean"

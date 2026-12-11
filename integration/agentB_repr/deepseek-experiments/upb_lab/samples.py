"""Illustrative IPA material for CPU preflight only.

These strings are *not* corpus statistics.  They exist so the contract audit can
run on a machine that has no training corpus, and so the shape of a multilingual
inventory is visible in the audit output.  Every scientific number must come from
a manifest of real rows (``--manifest``); the audit prints which source it used.
"""
from __future__ import annotations

ILLUSTRATIVE: dict[str, list[str]] = {
    "es": [
        "ˈpero", "ˈperːo", "ˈkaɾa", "ˈkara", "ɡiˈtarːa", "ˈt͡ʃiko", "aˈɾa", "aˈra",
        "ˈnweβo", "ˈtiempo", "ˈkampo", "ˈsjen̪te",
    ],
    "it": [
        "ˈkaːro", "ˈkarːo", "ˈt͡ʃao", "ˈd͡ʒorno", "ˈfatːo", "ˈfato", "ˈskɔla",
        "ˈbɛːne", "ˈnɔnno", "ˈmɛtːo", "ˈpɛːrd͡ʒe", "ˈvɔʎʎo",
    ],
    "en": [
        "ˈbɪt", "ˈbiːt", "ˈʃɪp", "ˈʃiːp", "ˈθɪŋ", "ˈðɪs", "ˈɹʌn", "ˈwɔːtə",
        "ˈnɑːt", "ˈlɛtə",
    ],
    "de": [
        "ˈʃtaːt", "ˈʃtat", "ˈbyːçɐ", "ˈbʊx", "ˈhʊnt", "ˈʔaxt", "ˈmʏnt͡sə",
    ],
    "fr": [
        "ˈpɔm", "ˈpɔ̃", "ˈbu", "ˈbuʒ", "ˈʁy", "ˈnɥi", "ˈkɛl", "ˈvɛʁ",
    ],
    "cs": ["ˈr̝eka", "ˈt͡ʃɛski", "ˈpr̩st", "ˈkr̩k"],
    "yo": ["ˈba\u0301", "ˈba\u0300", "ˈbā", "ɔ\u0301kɔ\u0300"],
    "zu": ["ˈɲaːla", "ˈǃa", "ˈɮa", "ˈk͡xɔːza"],
}


def all_texts() -> list[str]:
    return [text for language in ILLUSTRATIVE.values() for text in language]


def texts(languages: list[str]) -> list[str]:
    out: list[str] = []
    for language in languages:
        out.extend(ILLUSTRATIVE[language])
    return out


REQUIRED_CONTRASTS = [
    ["r", "ɾ"],      # Spanish trill vs tap (the campaign's falsified PanPhon contrast)
    ["e", "ɛ"],      # Italian/Dutch mid-vowel height
    ["o", "ɔ"],
    ["i", "iː"],     # quantity
    ["t", "d"],      # voicing
    ["s", "z"],
    ["t͡ʃ", "d͡ʒ"],   # affricate voicing
]

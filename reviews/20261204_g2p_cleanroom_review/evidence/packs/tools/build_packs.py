#!/usr/bin/env python3
"""Generate the five clean-room G2P packs (zu yo ha lg rw) as `Orth,Phon` CSV + pre-rule JSON.

Original work, MIT licence. Written independently from public descriptions of each language's standard orthography
and phonology (see packs/<lang>/PROVENANCE.md); no third-party G2P table or IPA label was used.

    python3 packs/tools/build_packs.py          # rewrites packs/<lang>/<lang>.csv and <lang>.pre.json
"""
from __future__ import annotations

import csv
import io
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NFC = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731
HI, MID, LO = "˥", "˧", "˩"
SYL = "̩"      # syllabic
NAS = "̃"      # nasalised
LONG = "ː"
DROP = ",.;:!?/\\()[]{}<>%&*+\"“”„«»–—…"


def write(lang: str, rows: dict, pre: list | None = None) -> None:
    d = ROOT / lang
    d.mkdir(parents=True, exist_ok=True)
    rows = {**{c: "" for c in DROP}, "ç": "s", **rows}    # punctuation inside a token carries no sound
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["Orth", "Phon"])
    for k in sorted(rows, key=lambda k: (-len(k), k)):
        w.writerow([NFC(k), NFC(rows[k])])
    (d / f"{lang}.csv").write_text(buf.getvalue(), encoding="utf-8")
    p = d / f"{lang}.pre.json"
    if pre:
        p.write_text(json.dumps(pre, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    elif p.exists():
        p.unlink()


# --------------------------------------------------------------------------------------------------- Zulu (zu)
def zulu() -> None:
    r = {
        # vowels: five phonemes, mid vowels open-mid by default
        "a": "a", "e": "ɛ", "i": "i", "o": "ɔ", "u": "u",
        # plain voiceless stops/affricate are ejective; aspirated series; implosive b vs slack-voiced bh
        "p": "pʼ", "t": "tʼ", "k": "kʼ", "tsh": "t͡ʃʼ",
        "ph": "pʰ", "th": "tʰ", "kh": "kʰ",
        "b": "ɓ", "bh": "bʱ", "d": "d", "g": "ɡ",
        # prenasalised: aspiration lost, ɓ -> slack-voiced b, velar nasal before velars
        "mb": "mb", "mbh": "mbʱ", "mp": "mp", "mph": "mp", "nt": "nt", "nth": "nt", "nk": "ŋk", "nkh": "ŋk",
        "nd": "nd", "ng": "ŋɡ", "nj": "ɲd͡ʒ", "ntsh": "nt͡ʃʼ", "nhl": "nt͡ɬ", "ndl": "ndɮ",
        # fricatives, laterals, affricates
        "f": "f", "v": "v", "s": "s", "z": "z", "sh": "ʃ", "hl": "ɬ", "dl": "ɮ", "h": "h", "hh": "ɦ",
        "j": "d͡ʒ", "ts": "t͡s",
        # sonorants
        "m": "m", "n": "n", "ny": "ɲ", "l": "l", "r": "r", "w": "w", "y": "j",
        # syllabic m of the um- prefix (pre-rule placeholder)
        "M": "m" + SYL,
    }
    for letter, click in (("c", "ǀ"), ("q", "ǃ"), ("x", "ǁ")):
        r[letter] = click                      # tenuis (ejective-like) click
        r[letter + "h"] = click + "ʰ"          # aspirated
        r["g" + letter] = "ᶢ" + click + "ʱ"    # slack-voiced (depressor) oral
        r["n" + letter] = "ᵑ" + click          # nasal
        r["ng" + letter] = "ᵑ" + click + "ʱ"   # slack-voiced (breathy) nasal
    pre = [["^um(?=[^aeiouwy])", "uM"]]
    write("zu", r, pre)


# --------------------------------------------------------------------------------------------------- Yoruba (yo)
YO_V = {"a": "a", "e": "e", "ẹ": "ɛ", "i": "i", "o": "o", "ọ": "ɔ", "u": "u"}
YO_NASAL = {"a": "ã", "e": "ɛ̃", "ẹ": "ɛ̃", "i": "ĩ", "o": "ɔ̃", "ọ": "ɔ̃", "u": "ũ"}
YO_TONE = {"": "", "=": MID, "́": HI, "̀": LO, "̄": MID, "̂": HI + LO, "̌": LO + HI}
YO_VOWEL_CLASS = "aeiouẹọáàéèíìóòúùâêîôûǎěǐǒǔāēīōū"
YO_MARKS = "̀́̂̌̄"


def yoruba() -> None:
    r = {"b": "b", "d": "d", "f": "f", "g": "ɡ", "gb": "ɡ͡b", "h": "h", "j": "ɟ", "k": "k", "l": "l", "m": "m",
         "n": "n", "N": "n", "p": "k͡p", "r": "ɾ", "s": "s", "ṣ": "ʃ", "t": "t", "w": "w", "y": "j",
         # loan letters (not in the native alphabet)
         "c": "k", "ch": "t͡ʃ", "v": "v", "z": "z", "x": "ks", "q": "k", "ph": "f", "th": "t", "sh": "ʃ",
         # stray marks with no base (typing artefacts) carry nothing
         "´": "", "̀": "", "́": "", "̣": ""}
    for v, ipa in YO_V.items():
        for mark, tone in YO_TONE.items():
            key = NFC(v + mark)
            r[key] = ipa + tone
            r[key + "n"] = YO_NASAL[v] + tone
    # syllabic nasals: placeholder Q (alveolar), P (labial), K (velar) + tone tag H/L/M from the pre-rules
    for ph, ipa in (("Q", "n"), ("P", "m"), ("K", "ŋ")):
        r[ph] = ipa + SYL
        for tag, tone in (("H", HI), ("L", LO), ("M", MID)):
            r[ph + tag] = ipa + SYL + tone
    V = "aeiouẹọáàéèíìóòúùâêîôûǎěǐǒǔāēīōū"
    pre = [
        ["ę", "ẹ"],                                                     # ogonek typed for underdot
        ["^(.*[" + YO_MARKS + "áàéèíìóòúùâêîôûǎěǐǒǔńǹḿ].*)$", "\\1§"],  # word carries tone marks: unmarked = mid
        ["n(?=[" + V + "])", "N"],                                       # onset n before a vowel
        ["ń", "nH"], ["ǹ", "nL"], ["ḿ", "mH"], ["m̀", "mL"], ["ḿ", "mH"], ["n̄", "nM"],
        ["[nm](?=[HLM])", "Q"],                                          # tone-marked nasal: syllabic
        ["(?<![" + V + YO_MARKS + "])n", "Q"],                           # n with no vowel before it: syllabic
        ["Q(?![HLM])(?=.*§)", "QM"],                                     # unmarked syllabic nasal in toned word
        ["Q(?=[HLM]?[bfm])", "P"],                                       # homorganic place: labial
        ["Q(?=[HLM]?[kgp])", "K"],                                       # velar / labial-velar
        ["([aeiouẹọ])(?![" + YO_MARKS + "])(?=.*§)", "\\1="],            # unmarked vowel in toned word: mid
        ["§", ""],
    ]
    write("yo", r, pre)


# --------------------------------------------------------------------------------------------------- Hausa (ha)
def hausa() -> None:
    cons = {"b": "b", "ɓ": "ɓ", "c": "t͡ʃ", "d": "d", "ɗ": "ɗ", "f": "ɸ", "g": "ɡ", "h": "h", "j": "d͡ʒ", "k": "k",
            "ƙ": "kʼ", "l": "l", "m": "m", "n": "n", "r": "ɽ", "s": "s", "sh": "ʃ", "t": "t", "ts": "t͡sʼ",
            "w": "w", "y": "j", "ƴ": "j̰", "z": "z", "'": "ʔ",
            # loan letters
            "p": "p", "v": "v", "x": "ks", "q": "k"}
    r = dict(cons)
    # labialised / palatalised velars (and fy) as unit consonants
    for c in ("k", "g", "ƙ"):
        r[c + "w"] = cons[c] + "ʷ"
        r[c + "y"] = cons[c] + "ʲ"
    r["fy"] = "ɸʲ"
    # written geminates
    for c in ("b", "ɓ", "c", "d", "ɗ", "f", "g", "h", "j", "k", "ƙ", "l", "m", "n", "r", "s", "t", "w", "y", "z"):
        r[c + c] = cons[c] + LONG
    r["shsh"] = "ʃː"; r["tts"] = "t͡sʼː"
    # nasal place assimilation before velars
    r["nk"] = "ŋk"; r["ng"] = "ŋɡ"; r["nƙ"] = "ŋkʼ"; r["nkw"] = "ŋkʷ"; r["ngw"] = "ŋɡʷ"; r["nƙw"] = "ŋkʼʷ"
    # vowels: quality only (length and tone unwritten); length/tone where a text writes them
    for v in "aeiou":
        r[v] = v
        r[v + v] = v + LONG
        r[NFC(v + "̄")] = v + LONG          # macron = long (pedagogical)
        r[NFC(v + "̀")] = v + LO            # grave = low
        r[NFC(v + "̂")] = v + HI + LO       # circumflex = falling
        r[NFC(v + "́")] = v + HI            # acute = high (rare)
    pre = [["[ʼ']y", "ƴ"]]                        # 'y / ’y / ‘y / ʼy = ƴ (norm_word already folds ’ ‘ to ')
    write("ha", r, pre)


# --------------------------------------------------------------------------------------------------- Luganda (lg)
def luganda() -> None:
    cons = {"b": "b", "c": "c", "d": "d", "f": "f", "g": "ɡ", "h": "h", "j": "ɟ", "k": "k", "l": "l", "m": "m",
            "n": "n", "p": "p", "r": "ɾ", "s": "s", "t": "t", "v": "v", "w": "w", "y": "j", "z": "z", "ŋ": "ŋ"}
    r = dict(cons)
    for c in "bcdfgjkmnpstvzŋ":
        r[c + c] = cons[c] + LONG
    r.update({
        "ny": "ɲ", "nny": "ɲː", "ng'": "ŋ", "nng'": "ŋː", "N": "ŋɡ",   # N = elided clitic nga (pre-rule)
        # soft k/g: palatal before i / y
        "ki": "ci", "ky": "c", "kki": "cːi", "kky": "cː", "gi": "ɟi", "gy": "ɟ", "ggi": "ɟːi", "ggy": "ɟː",
        # prenasalised: homorganic nasal
        "mb": "mb", "mp": "mp", "mf": "mf", "mv": "mv", "nd": "nd", "nt": "nt", "ns": "ns", "nz": "nz",
        "nj": "ɲɟ", "nc": "ɲc", "nk": "ŋk", "ng": "ŋɡ", "nki": "ɲci", "nky": "ɲc", "ngi": "ɲɟi", "ngy": "ɲɟ",
        "x": "ks", "q": "k",
    })
    for k in [k for k in r if k.endswith("i")]:   # soft k/g before a long i (written or implicit ii)
        r[k + "i"] = r[k] + LONG
    for v in "aeiou":
        r[v] = v
        r[v + v] = v + LONG
    # implicit vowel length: before a prenasalised consonant, after consonant + glide; never before a geminate,
    # never word-final, never on a vowel already written double. Realised by doubling the vowel in the spelling.
    gem = "(?!(?:bb|cc|dd|ff|gg|jj|kk|mm|nn|pp|ss|tt|vv|zz|ŋŋ))"
    pre = [["^ng'(?=[aeiou])", "N"]]
    for v in "aeiou":
        pre.append([f"(?<!{v}){v}(?!{v})(?=m[bpfv]|n[dtszjck]|ng(?!'))", v + v])
        pre.append([f"(?<=[bcdfgjklmnprstvzŋ]w){v}(?!{v}){gem}(?=.)", v + v])
        pre.append([f"(?<=[bcdfgjklmprstvzŋ]y){v}(?!{v}){gem}(?=.)", v + v])
    write("lg", r, pre)


# --------------------------------------------------------------------------------------------------- Kinyarwanda (rw)
def kinyarwanda() -> None:
    cons = {"b": "β", "c": "t͡ʃ", "cy": "c", "d": "d", "f": "f", "g": "ɡ", "h": "h", "j": "ʒ", "jy": "ɟ", "k": "k",
            "l": "l", "m": "m", "n": "n", "ny": "ɲ", "p": "p", "pf": "p͡f", "r": "ɾ", "s": "s", "sh": "ʃ",
            "shy": "ç", "t": "t", "ts": "t͡s", "v": "v", "z": "z",
            # prenasalised (homorganic nasal; b is a stop after m)
            "mb": "mb", "mp": "mp", "mpf": "mp͡f", "mf": "mf", "mv": "mv", "nd": "nd", "nt": "nt", "nts": "nt͡s",
            "ns": "ns", "nz": "nz", "nk": "ŋk", "ng": "ŋɡ", "nc": "ɲt͡ʃ", "ncy": "ɲc", "nj": "ɲʒ", "njy": "ɲɟ",
            "nsh": "nʃ", "nshy": "nç"}
    r = dict(cons)
    r.update({"w": "w", "y": "j", "x": "ks", "q": "k"})
    # consonant + w: labialised unit; consonant + y: palatalised unit (letters cy jy shy ny are already palatal)
    for c, ipa in cons.items():
        r[c + "w"] = ipa + "ʷ"
        if not (c.endswith("y") or c in ("c", "j", "sh", "n", "nc", "nj", "nsh")):
            r[c + "y"] = ipa + "ʲ"
    for v in "aeiou":
        r[v] = v
        r[v + v] = v + LONG
    write("rw", r)


if __name__ == "__main__":
    zulu(); yoruba(); hausa(); luganda(); kinyarwanda()
    print("packs written to", ROOT)

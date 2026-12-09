#!/usr/bin/env python3
"""Rule-based Kabyle (Taqbaylit) Latin orthography -> IPA, deterministic, no dictionary. Ours. VERSION 2.

v2 (2026-12-04, independent G2P review): (1) the ḍ context flag tests prev in {"n", "l"} (v1 tested string
membership, so a word-initial ḍ, prev == "", was flagged too); (2) an explicit ʷ is kept on its base (qʷ, kʷ, ...)
and that phone is flagged "labialised" (never a target) instead of being deleted; (3) the letter k has its own
flags, "spirant_k_fric" (ç by the default rule) and "spirant_k_stop" (k by a stop context or gemination), so a q|k
control can select the k stops alone; the other spirant letters keep "spirant_rule". ç is read correctly only by
the UPB feature segmenter version 2 (v1 splits it into c + an unknown cedilla): UPB_FEATURE_VERSION = 2 is pinned.
Labels from v1 stay valid for the runs that froze them; v2 labels go to new manifests only.

The letter values follow the published descriptions listed in kab_orthography_rules.json (each rule carries its
citation). The spelling is phonemic for the TARGET sounds (ḥ ɛ ṭ ḍ ṣ ẓ q x ɣ), so those are mapped one letter -> one
phone. What the spelling does NOT write is labelled by the documented default and FLAGGED, so no evaluator ever uses
it as a target token:
  * spirantisation of b d g k t (written the same as the stops; the context lists of the sources are incomplete and
    contradicted by their own examples)                                         -> flag "spirant_rule"
  * tt / zz: affricate [t͡s] / [d͡z] or a plain geminate (same spelling)        -> flag "tt_zz"
  * gemination of w y (realised as stops in descriptions)                        -> flag "geminate_wy"
  * ḍ after n / l and geminate ḍḍ: stop or fricative not stated                  -> flag "emph_d_context"
  * q: the descriptions give q, qʷ and also ɢ for the letter                     -> flag "q_voicing" (kept as target:
    the uvular PLACE is unambiguous, the voicing is not)
  * labialisation (written only "in ambiguous cases"), assimilations across words, vowel colouring next to
    emphatics: not written, not labelled                                         -> (not represented)
Word = a space- or hyphen-separated piece (clitics after '-' are separate words). Rows with a letter outside the
alphabet (o p v é ... : loanwords, foreign names) are rejected by the caller (``KabG2P.word`` returns None).

    kab_g2p.py --selftest
    echo "Ceɣleɣ ass n letniyen." | kab_g2p.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata

# letter variants seen in the Common Voice sentences -> the standard letter (recorded, never silent)
VARIANTS = {"ε": "ɛ", "ԑ": "ɛ", "γ": "ɣ", "ğ": "ǧ", "ţ": "ţ"}
LAB = "ʷ"  # written labialisation: kept on its base, flagged
UPB_FEATURE_VERSION = 2  # ç (spirant k) needs the v2 segmenter
EMPH = {"ṭ": "tˤ", "ṣ": "sˤ", "ẓ": "zˤ", "ḍ": "ðˤ", "ṛ": "rˤ"}
SIMPLE = {"a": "a", "i": "i", "u": "u", "e": "ə", "f": "f", "m": "m", "n": "n", "l": "l", "r": "r", "s": "s",
          "z": "z", "h": "h", "w": "w", "y": "j", "c": "ʃ", "j": "ʒ", "č": "t͡ʃ", "ǧ": "d͡ʒ", "ḥ": "ħ", "ɛ": "ʕ",
          "q": "q", "x": "χ", "ɣ": "ʁ", "ţ": "t͡s", **EMPH}
SPIRANT = {"b": ("b", "β"), "d": ("d", "ð"), "g": ("ɡ", "ʝ"), "k": ("k", "ç"), "t": ("t", "θ")}
# letters after which the plain letter is documented as a STOP (both cited descriptions give the same lists, except
# t after m: listed by one source only -> treated as ambiguous, labelled stop, flagged)
STOP_AFTER = {"b": set("m"), "d": set("ln"), "g": set("bjrzɛ"), "k": set("fbslrnḥcɛ"), "t": set("ln")}
LETTERS = set(SIMPLE) | set(SPIRANT) | {"ţ"}
# phones that are evaluation targets / probe twins when NOT flagged
TARGETS = {"ħ", "ʕ", "tˤ", "ðˤ", "sˤ", "zˤ", "q", "χ"}
CONTROLS = {"ʁ", "rˤ"}  # present in the backbone (ʁ) / not requested (rˤ): counted, not primary targets


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFC", text).lower()
    for a, b in VARIANTS.items():
        t = t.replace(a, b)
    return t


def words_of(text: str) -> list:
    """Spelling words: lowercase, standard letters, split on spaces and hyphens, punctuation removed."""
    t = re.sub(r"[-‑–—_/]", " ", normalise(text))
    t = re.sub(r"[.,;:!?\"“”‘’'«»()…&€‟]", " ", t)
    return t.split()


def word(w: str):
    """One spelling word -> (list of IPA phones, list of flags per phone) or None if a letter is not Kabyle."""
    if not w or w[0] == LAB or any(ch not in LETTERS and ch != LAB for ch in w):
        return None
    runs = []  # (letter, count, labialised)
    for ch in w:
        if ch == LAB:
            if runs[-1][2]:
                return None  # ʷʷ
            runs[-1][2] = True
            continue
        if runs and runs[-1][0] == ch and not runs[-1][2]:
            runs[-1][1] += 1
        else:
            runs.append([ch, 1, False])
    phones, flags = [], []
    for k, (ch, n, lab) in enumerate(runs):
        prev = runs[k - 1][0] if k else ""
        gem = n >= 2
        flag = ""
        if ch in SPIRANT:
            stop, fric = SPIRANT[ch]
            rule_stop, rule_fric = ("spirant_k_stop", "spirant_k_fric") if ch == "k" else ("spirant_rule", "spirant_rule")
            if gem and ch == "t":
                ph, flag = "t͡s", "tt_zz"
                gem = False
            elif gem:
                ph, flag = stop, rule_stop  # gemination -> stop (documented); length kept below
            elif prev in STOP_AFTER[ch]:
                ph, flag = stop, rule_stop
            elif ch == "t" and prev == "m":
                ph, flag = stop, "spirant_rule_disputed"
            else:
                ph, flag = fric, rule_fric
        elif ch == "z" and gem:
            ph, flag, gem = "d͡z", "tt_zz", False
        elif ch == "ɣ" and gem:
            ph, flag = "q", "geminate_gh"  # documented: geminate ɣ is qq; written ɣɣ here
        elif ch in "wy" and gem:
            ph, flag = SIMPLE[ch], "geminate_wy"
        elif ch == "ḍ" and (gem or prev in {"n", "l"}):
            ph, flag = "ðˤ", "emph_d_context"
        elif ch == "q":
            ph, flag = "q", "q_voicing"
        else:
            ph = SIMPLE[ch]
        if lab:
            ph, flag = ph + LAB, "labialised"
        if gem:
            ph += "ː"
        if n > 2:
            flag = flag or "triple_letter"
        phones.append(ph)
        flags.append(flag)
    return phones, flags


def text_ipa(text: str):
    """-> (ipa string, spelling string, flags per word) or None if any word is rejected."""
    ws = words_of(text)
    if not ws:
        return None
    out, fl = [], []
    for w in ws:
        r = word(w)
        if r is None:
            return None
        out.append("".join(r[0]))
        fl.append(r[1])
    return " ".join(out), " ".join(ws), fl


def is_target(phone: str, flag: str) -> bool:
    base = phone.replace("ː", "")
    return base in TARGETS and flag in ("", "q_voicing")


# unit checks: transcriptions printed in the cited descriptions (rule file, "checks")
CHECKS = [
    ("aẓru", "azˤru", "Kabyle language article (vowel section): aẓru = [azˤru] 'stone'"),
    ("axxam", "aχːam", "x = χ (both consonant tables); doubled letter = geminate"),
    ("ṣṣbeḥ", "sˤːβəħ", "ṣ = sˤ, ḥ = ħ, e = ə (fr. consonant table); b -> β by the default spirant rule (flagged)"),
    ("tameṭṭut", "θamətˤːuθ", "ṭ = tˤ (both tables); t -> θ default rule (flagged)"),
    ("ameqqran", "aməqːran", "q = q (both tables); e = ə"),
    ("ngeb", "nʝəβ", "SOURCE CONFLICT: the source prints ngeb as an example of g as a STOP after n, but its own context "
     "list for g (b j r z ɛ) does not contain n; our rule follows the list -> ʝ, flagged spirant_rule"),
    ("taqbaylit", "θaqβajliθ", "y = j, q = q, b -> β, t -> θ (flagged)"),
    ("ɛli", "ʕli", "ɛ = ʕ (both tables)"),
    ("ḥemmleɣ", "ħəmːləʁ", "ḥ = ħ, ɣ = ʁ (fr. table; Berber alphabet table gives ɣ~ʁ)"),
    ("ḍu", "ðˤu", "v2: word-initial ḍ is not in the n / l context (flags checked in FLAG_CHECKS)"),
    ("aqʷel", "aqʷəl", "v2: written ʷ kept on its base, flagged labialised"),
    ("akal", "açal", "v2: spirant k, flag spirant_k_fric"),
    ("tteddu", "t͡sədːu", "tt = t͡s (affricate notation of the 1996 standard, flagged tt_zz); dd = geminate STOP "
     "(both descriptions: gemination turns the fricative into a stop), flagged spirant_rule"),
]


FLAG_CHECKS = [("ḍu", ["", ""]), ("aḍu", ["", "", ""]), ("nḍu", ["", "emph_d_context", ""]),
               ("lḍu", ["", "emph_d_context", ""]), ("aqʷel", ["", "labialised", "", ""]),
               ("akal", ["", "spirant_k_fric", "", ""]), ("akkal", ["", "spirant_k_stop", "", ""]),
               ("lkas", ["", "spirant_k_stop", "", ""]), ("tabburt", ["spirant_rule", "", "spirant_rule", "", "", "spirant_rule"])]


def selftest() -> int:
    bad = 0
    for w, want in FLAG_CHECKS:
        got = word(w)[1]
        ok = got == want
        bad += not ok
        print(("OK  " if ok else "FAIL"), "flags", w, got, "expected", want)
    print("is_target(qʷ):", is_target("qʷ", "labialised"), "| ʷʷ rejected:", word("aqʷʷ") is None)
    for w, want, why in CHECKS:
        got = "".join(word(w)[0])
        ok = got == want
        bad += not ok
        print(("OK  " if ok else "FAIL"), w, got, "expected", want, "|", why)
    for t in ("Ceɣleɣ ass n letniyen.", "Ad tent-id-tafem, naɣ?", "Ԑli yeẓra-t"):
        print(t, "->", text_ipa(t))
    print("rejected (foreign letter):", text_ipa("Paris d tamdint"))
    print("SELFTEST", "PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        raise SystemExit(selftest())
    for line in sys.stdin:
        print(json.dumps(text_ipa(line.strip()), ensure_ascii=False))

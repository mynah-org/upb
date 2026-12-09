#!/usr/bin/env python3
"""Rule-based Arabic script -> IPA for the UPB Arabic donor (MSA reading pronunciation), deterministic. Ours.

Conventions follow the Kabyle donor labels (regression/kab_acq/kab_g2p.py) so the same probes and tokens apply:
  ق q   ح ħ   ع ʕ   ص sˤ   ض dˤ   ط tˤ   ظ ðˤ   خ χ   غ ʁ   ج d͡ʒ   ث θ   ذ ð   ش ʃ   ء/أ/إ/ؤ/ئ ʔ   ي j   و w
  shadda -> ː on the consonant (sˤː), long vowels aː iː uː, short a i u. Pharyngealisation of neighbouring vowels
  is NOT written (as in Kabyle).
Why χ / ʁ for خ / غ: the campaign's Kabyle labels and probes (ħ|χ, ʕ|ʁ) use the uvular symbols; descriptions of
Arabic give velar or uvular realisations depending on speaker and dialect. Recorded as a convention, not a claim.

The SCRIPT writes every target consonant (q ħ ʕ sˤ dˤ tˤ ðˤ) and its plain twin (k h s d t ð) explicitly, so these
labels are orthographically certain for an MSA reading. What it does NOT write is labelled by a default and FLAGGED
(flags are per phone, aligned with stit.ctc_tail.expected_phones of each IPA word, Kabyle ipa_flags format):
  vowel_guess   a short vowel not written (no tashkeel): default "a"            (never a target)
  mater_guess   و / ي read as uː / iː without a damma / kasra before it         (never a target)
  wasl          the article / hamzat-wasl vowel                                  (never a target)
  ta_marbuta    ة read in pause as "a"                                           (never a target)
  jim_dialect   ج: d͡ʒ in MSA reading, ɡ (Egypt), ʒ (Levant, Maghreb), j (some Gulf)  (not a target)
Dialect caveat (NOT handled by the labels, measured by the realisation probes instead): the letter ق is q in MSA
reading but ʔ in urban Egyptian / Levantine speech and ɡ in Gulf, Iraqi, Sudanese and Bedouin speech; ض and ظ
merge as ðˤ in many Gulf / Iraqi / Bedouin varieties; ث ذ ظ become t d dˤ (or s z zˤ) in Egyptian and Levantine.
Case endings and tanween are read in pause (dropped, flag none). Words with Latin letters or digits -> None.

    ar_g2p.py --selftest
    echo "قَالَ الطَّالِبُ" | ar_g2p.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata

CONS = {"ب": "b", "ت": "t", "ث": "θ", "ج": "d͡ʒ", "ح": "ħ", "خ": "χ", "د": "d", "ذ": "ð", "ر": "r", "ز": "z",
        "س": "s", "ش": "ʃ", "ص": "sˤ", "ض": "dˤ", "ط": "tˤ", "ظ": "ðˤ", "ع": "ʕ", "غ": "ʁ", "ف": "f", "ق": "q",
        "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "j", "ء": "ʔ", "أ": "ʔ", "إ": "ʔ",
        "ؤ": "ʔ", "ئ": "ʔ", "پ": "p", "ڤ": "v", "گ": "ɡ", "چ": "t͡ʃ"}
SUN = set("تثدذرزسشصضطظلن")
FATHA, KASRA, DAMMA, SUKUN, SHADDA = "َ", "ِ", "ُ", "ْ", "ّ"
TAN = {"ً": "a", "ٌ": "u", "ٍ": "i"}
SHORT = {FATHA: "a", KASRA: "i", DAMMA: "u"}
DAGGER = "ٰ"
MARKS = set(SHORT) | set(TAN) | {SUKUN, SHADDA, DAGGER, "ٓ", "ٔ", "ٕ"}
FOLD = {"ی": "ي", "ک": "ك", "ٱ": "ا", "ے": "ي"}
DROP = {"ـ", "‎", "‏", "؜", "‌", "‍", "﻿"}
TARGETS = {"q", "ħ", "ʕ", "sˤ", "dˤ", "tˤ", "ðˤ"}
TWINS = {"k", "h", "s", "d", "t", "ð", "χ", "ʁ"}
FLAG_SET = {"vowel_guess", "mater_guess", "wasl", "ta_marbuta", "jim_dialect"}


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", unicodedata.normalize("NFC", text))
    for a, b in FOLD.items():
        t = t.replace(a, b)
    t = "".join(c for c in t if c not in DROP)
    t = t.replace("آ", "آ").replace("أ", "أ").replace("إ", "إ")
    return t


def words_of(text: str):
    """Arabic words (letters + marks); None when the text has Latin letters or digits (row rejected)."""
    t = normalise(text)
    if re.search(r"[A-Za-z0-9٠-٩۰-۹]", t):
        return None
    out = []
    for w in re.split(r"[^ء-يً-ٰٕپڤگچ]+", t):
        if w and any("ء" <= c <= "ي" or c in "پڤگچ" for c in w):
            out.append(w)
    for w in out:  # any other letter (e.g. Persian / Urdu extras) -> reject the row
        for c in w:
            if unicodedata.category(c)[0] == "L" and c not in CONS and c not in "اآىة":
                return None
    return out


def units(w: str):
    """[(letter, set(marks))]; marks preceding any letter are ignored."""
    u = []
    for c in w:
        if c in MARKS:
            if u:
                u[-1][1].add(c)
        else:
            u.append((c, set()))
    return u


def word(w: str):
    """One Arabic word -> (phones, flags, diacritised: bool). Phones are emitted one by one; the caller joins them."""
    u = units(w)
    ph, fl = [], []
    diac = any(m & (set(SHORT) | {SUKUN, SHADDA} | set(TAN)) for _, m in u)

    def emit(p, f=""):
        ph.append(p)
        fl.append(f)

    i = 0
    # proclitics + article: (و|ف|ب|ك|ل)? + ال
    pro = ""
    if len(u) > 3 and u[0][0] in "وفبكل" and u[1][0] == "ا" and u[2][0] == "ل":
        pro = u[0][0]
    if len(u) > 3 and u[0][0] == "ل" and u[1][0] == "ل" and u[2][0] not in "اىة":  # لل = li + al-
        emit("l"); emit("i", "" if KASRA in u[0][1] else "vowel_guess")
        i = 1
        art = True
    else:
        art = False
    if pro:
        emit(CONS[pro])
        v = SHORT.get(next(iter(u[0][1] & set(SHORT)), ""), "")
        emit(v or ("i" if pro in "بل" else "a"), "" if v else "vowel_guess")
        i = 1
    if not art and len(u) - i > 2 and u[i][0] == "ا" and u[i + 1][0] == "ل":
        if not ph:
            emit("a", "wasl")
        i += 1
        art = True
    if art:
        nxt = u[i + 1][0] if i + 1 < len(u) else ""
        if nxt in SUN and nxt != "ل":
            # assimilation: the next consonant is geminated, l is not pronounced
            i += 1
            c, m = u[i]
            m = set(m) | {SHADDA}
            u[i] = (c, m)
        else:
            emit("l")
            i += 1
    n = len(u)
    while i < n:
        c, m = u[i]
        last = i == n - 1
        nxt = u[i + 1][0] if i + 1 < n else ""
        prev_v = ph[-1] if ph and ph[-1] in ("a", "i", "u") else None
        if c == "ا":
            if i == 0:  # bare initial alif: hamza or wasl not written
                emit("ʔ", "vowel_guess")
                v = SHORT.get(next(iter(m & set(SHORT)), ""), "")
                emit(v or "a", "" if v else "vowel_guess")
            elif last and i > 0 and u[i - 1][0] == "و":
                pass  # silent alif after plural waw
            elif m & set(TAN):
                if prev_v is None and ph and ph[-1] not in ("aː", "iː", "uː"):
                    pass  # tanween fath on alif: pausal -> a (short); the seat itself
                if not (ph and ph[-1] == "a"):
                    emit("a")
            elif prev_v == "a":
                ph[-1] = "aː"
            elif prev_v in ("i", "u"):
                emit("aː", "vowel_guess")  # inconsistent marks: keep the long a, flag the vowel
            else:
                emit("aː")
            i += 1
            continue
        if c == "آ":
            emit("ʔ")
            emit("aː")
            i += 1
            continue
        if c == "ى":
            if prev_v == "a":
                ph[-1] = "aː"
            else:
                emit("aː")
            i += 1
            continue
        if c == "ة":
            if not (ph and ph[-1] in ("a", "aː")):
                emit("a", "ta_marbuta")
            i += 1
            continue
        if c in "وي" and not (m & (set(SHORT) | {SHADDA, SUKUN} | set(TAN))) and i > 0 and ph and ph[-1] not in ("aː", "iː", "uː"):
            long_v = "uː" if c == "و" else "iː"
            short = "u" if c == "و" else "i"
            if prev_v == short:
                ph[-1] = long_v
                i += 1
                continue
            if prev_v is None and ph[-1] not in ("a",) and not (nxt == "ا"):
                # previous consonant has no written vowel: read the letter as a long vowel (mater lectionis)
                if not diac or (i > 0 and not u[i - 1][1]):
                    emit(long_v, "mater_guess" if not diac else "")
                    i += 1
                    continue
        if c not in CONS:
            return None
        p = CONS[c]
        if SHADDA in m:
            p += "ː"
        emit(p, "jim_dialect" if c == "ج" else "")
        v = next(iter(m & set(SHORT)), None)
        if v:
            emit(SHORT[v])
        elif m & set(TAN):
            t = next(iter(m & set(TAN)))
            if not last:
                emit(TAN[t])
            # pausal: final tanween dropped
        elif SUKUN in m or last:
            pass
        elif nxt in "اىة" or (c == "ل" and nxt == "ل" and False):
            pass  # the following letter supplies the vowel
        elif nxt in "وي" and not (u[i + 1][1] & (set(SHORT) | {SHADDA, SUKUN})):
            pass  # mater or diphthong decided on the next letter
        elif c in "أإؤئء" and not m:
            emit("i" if c == "إ" else "u" if c == "ؤ" else "a", "vowel_guess")
        else:
            emit("a", "vowel_guess")
        i += 1
    # merge identical adjacent consonants into a geminate (the segmenter would merge them anyway)
    mp, mf = [], []
    for p, f in zip(ph, fl):
        if mp and p == mp[-1] and p not in ("a", "i", "u", "aː", "iː", "uː"):
            mp[-1] = p + "ː"
            continue
        if mp and mp[-1] + "ː" == p:
            mp[-1] = p
            continue
        mp.append(p)
        mf.append(f)
    return mp, mf, diac


def sentence(text: str):
    """-> dict(ipa, phones_per_word, flags_per_word, diacritised_words, words) or None (rejected)."""
    ws = words_of(text)
    if not ws:
        return None
    ipa, flags, dia, spell = [], [], 0, []
    for w in ws:
        r = word(w)
        if r is None:
            return None
        ph, fl, d = r
        if not ph:
            continue
        ipa.append("".join(ph))
        flags.append(fl)
        dia += d
        spell.append(w)
    if not ipa:
        return None
    guessed = sum(f in ("vowel_guess", "mater_guess") for fl in flags for f in fl)
    return {"ipa": " ".join(ipa), "ipa_flags": flags, "words": spell, "n_words": len(ipa), "diacritised_words": dia,
            "vowels": "written" if guessed == 0 else "guessed", "n_vowel_guess": guessed}


SELFTEST = [
    ("قَالَ", "qaːla"), ("الطَّالِبُ", "atˤːaːlibu"), ("حَبِيب", "ħabiːb"), ("عَيْن", "ʕajn"), ("ضَرَبَ", "dˤaraba"),
    ("ظَلَمَ", "ðˤalama"), ("الْقَمَر", "alqamar"), ("مَدْرَسَة", "madrasa"), ("صَبْر", "sˤabr"), ("غَرْب", "ʁarb"),
    ("خُبْز", "χubz"), ("وَالشَّمْس", "waʃːams"), ("كِتَاب", "kitaːb"), ("يَقُولُونَ", "jaquːluːna"),
]


def selftest() -> int:
    bad = 0
    for w, want in SELFTEST:
        ph, fl, _ = word(normalise(w))
        got = "".join(ph)
        ok = got == want
        bad += not ok
        print(("ok  " if ok else "BAD ") + w, got, "" if ok else f"(want {want})", fl)
    # undiacritised: consonants exact, vowels flagged
    for w in ["قال", "الطالب", "يقولون", "مدرسة", "ضرب"]:
        ph, fl, _ = word(normalise(w))
        print("    " + w, "".join(ph), fl)
    print("SELFTEST", "PASS" if bad == 0 else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    for line in sys.stdin:
        print(json.dumps(sentence(line), ensure_ascii=False))

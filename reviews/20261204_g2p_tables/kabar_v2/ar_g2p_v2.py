#!/usr/bin/env python3
"""Rule-based Arabic script -> IPA for the UPB Arabic donor (MSA reading pronunciation), deterministic. Ours. VERSION 2.

v2 (2026-12-04, independent G2P review):
  * ONE reading mode, declared: CONNECTED reading of the sentence with a pause at its end (sentence(..., mode=
    "connected"), the default), or every word in pause (mode="pausal"). Connected: written final short vowels and
    tanween (-un -an -in) are read, ة with a written vowel is t + vowel (construct t kept), the article / hamzat-wasl
    vowel is elided after a previous word. At a pause: final short vowels and tanween are not read, ة = a.
    v1 mixed the two (final vowels read, tanween dropped, wasl vowel always read).
  * The article al- is analysed only when the marks do not contradict it: an alif with kasra / damma, a lam with a
    vowel or shadda, or (in a vocalised word) a sun letter after it without shadda -> not the article (اِلْتَقَى ->
    iltaqaː, v1 atːaqaː). Unvocalised ال is still read as the article (the usual case) but flagged article_guess on
    its vowel and its l (moon letters) and counted in sentence()["article_unresolved"]; the consonant after it keeps
    its own flag (its identity is written; only its length depends on the article reading).
  * A word-initial alif with kasra / damma before a consonant with sukun is hamzat wasl: vowel flagged wasl, no ʔ.
  * Dagger alif (U+0670) = aː (هٰذَا -> haːðaː, الرَّحْمَٰن -> arːaħmaːn); v1 ignored it.
  * Tanween fath written on the consonant before the seat alif is one ending (كِتَابًا -> kitaːban / kitaːba at a
    pause; v1 kitaːbaː).
  * و / ي read as a long vowel after a consonant without a written vowel are flagged mater_guess also in partly
    vocalised words (v1 flagged them only in unvocalised words).
  * The relative pronouns الذي الذين التي (one lam written for al- + l) and a lam carrying shadda after ال are read
    with the geminate lː (allaðiː); the plural ending وا without marks is uː (قالوا -> qaːluː, v1 qaːlw), flagged.
  * A letter outside the supported set anywhere in the text rejects the row (v1 split the word on it first, so شڨ
    became ʃ); reject_reason(text) says why, for the build's accounting.
Labels from v1 stay valid for the runs that froze them; v2 labels go to new manifests only.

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
  article_guess v2: the vowel / l of an ال read as the article without marks     (never a target)
  ta_marbuta    ة read in pause as "a"                                           (never a target)
  jim_dialect   ج: d͡ʒ in MSA reading, ɡ (Egypt), ʒ (Levant, Maghreb), j (some Gulf)  (not a target)
Dialect caveat (NOT handled by the labels, measured by the realisation probes instead): the letter ق is q in MSA
reading but ʔ in urban Egyptian / Levantine speech and ɡ in Gulf, Iraqi, Sudanese and Bedouin speech; ض and ظ
merge as ðˤ in many Gulf / Iraqi / Bedouin varieties; ث ذ ظ become t d dˤ (or s z zˤ) in Egyptian and Levantine.
Case endings and tanween: see the reading mode above (v2). Texts with Latin letters, digits or an unsupported
letter -> None (reject_reason says which).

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
FLAG_SET = {"vowel_guess", "mater_guess", "wasl", "ta_marbuta", "jim_dialect", "article_guess"}
MODES = ("connected", "pausal")


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", unicodedata.normalize("NFC", text))
    for a, b in FOLD.items():
        t = t.replace(a, b)
    t = "".join(c for c in t if c not in DROP)
    t = t.replace("آ", "آ").replace("أ", "أ").replace("إ", "إ")
    return t


def reject_reason(text: str):
    """Why the G2P rejects a text ("latin_or_digit", "unsupported_letter:<c>") or None (pure)."""
    t = normalise(text)
    if re.search(r"[A-Za-z0-9٠-٩۰-۹]", t):
        return "latin_or_digit"
    for c in t:  # checked on the whole text, before any split (v1 split on the letter and kept the rest)
        if unicodedata.category(c)[0] == "L" and c not in CONS and c not in "اآىة":
            return "unsupported_letter:" + c
    return None


def words_of(text: str):
    """Arabic words (letters + marks); None when the text has Latin letters, digits or an unsupported letter."""
    if reject_reason(text):
        return None
    t = normalise(text)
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


def article_reading(u, i: int, diac: bool):
    """Is u[i:] = ا ل + letter the article? -> "no", "marked" (the marks support it) or "unmarked" (read as the
    article by default, flagged) (pure)."""
    if len(u) - i <= 2 or u[i][0] != "ا" or u[i + 1][0] != "ل":
        return "no"
    am, lm, (nc, nm) = u[i][1], u[i + 1][1], u[i + 2]
    if am & {KASRA, DAMMA} or (lm & (set(SHORT) | set(TAN)) and SHADDA not in lm):
        return "no"
    if SHADDA in lm:  # الَّذِي: the article's l is itself the geminate (assimilated to the next l)
        return "marked"
    if nc in SUN and nc != "ل":
        if SHADDA in nm:
            return "marked"
        return "no" if diac and nm else "unmarked"
    return "marked" if SUKUN in lm else "unmarked"


# relative pronouns spelled with ONE lam for the article l + the root l (al-laðiː): the lam is a geminate
RELATIVE_ONE_LAM = {"الذي", "الذين", "التي"}


def word(w: str, pause: bool = False, after_word: bool = False):
    """One Arabic word -> (phones, flags, diacritised: bool). Phones are emitted one by one; the caller joins them.
    pause: the word ends at a pause (no final short vowel / tanween, ة = a). after_word: connected reading after a
    previous word (the wasl vowel is elided)."""
    u = units(w)
    base = "".join(c for c, _ in u)
    for k in (0, 1):  # with or without a proclitic و / ف
        if base[k:] in RELATIVE_ONE_LAM and (k == 0 or base[0] in "وف"):
            c, m = u[k + 1]
            u[k + 1] = (c, set(m) | {SHADDA})
    ph, fl = [], []
    diac = any(m & (set(SHORT) | {SUKUN, SHADDA} | set(TAN)) for _, m in u)
    art_state = "no"

    def emit(p, f=""):
        ph.append(p)
        fl.append(f)

    i = 0
    # proclitics + article: (و|ف|ب|ك|ل)? + ال
    pro = ""
    if len(u) > 3 and u[0][0] in "وفبكل" and article_reading(u, 1, diac) != "no":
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
    if not art and (art_state := article_reading(u, i, diac)) != "no":
        if not ph and not after_word:
            emit("a", "article_guess" if art_state == "unmarked" else "wasl")
        i += 1
        art = True
    if art and SHADDA in u[i][1]:
        pass  # the lam carries the shadda (الَّذِي): the loop reads it as lː
    elif art:
        nxt = u[i + 1][0] if i + 1 < len(u) else ""
        if nxt in SUN and nxt != "ل":
            # assimilation: the next consonant is geminated, l is not pronounced
            i += 1
            c, m = u[i]
            m = set(m) | {SHADDA}
            u[i] = (c, m)
        else:
            emit("l", "article_guess" if art_state == "unmarked" else "")
            i += 1
    n = len(u)
    while i < n:
        c, m = u[i]
        last = i == n - 1
        nxt = u[i + 1][0] if i + 1 < n else ""
        prev_v = ph[-1] if ph and ph[-1] in ("a", "i", "u") else None
        if c == "ا":
            if i == 0 and m & {KASRA, DAMMA} and nxt and SUKUN in u[i + 1][1]:  # hamzat wasl (اِلْتَقَى, اُكْتُبْ)
                if not after_word:
                    emit(SHORT[next(iter(m & {KASRA, DAMMA}))], "wasl")
            elif i == 0:  # bare initial alif: hamza or wasl not written
                emit("ʔ", "vowel_guess")
                v = SHORT.get(next(iter(m & set(SHORT)), ""), "")
                emit(v or "a", "" if v else "vowel_guess")
            elif last and i > 0 and u[i - 1][0] == "و":
                pass  # silent alif after plural waw
            elif m & set(TAN) or (last and fl and fl[-1] == "tan_fath"):
                # tanween fath (on the alif or on the consonant before it): a at a pause, an in connected reading
                if fl and fl[-1] == "tan_fath":
                    fl[-1] = ""
                elif not (ph and ph[-1] == "a"):
                    emit("a")
                if not pause:
                    emit("n")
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
            v = next(iter(m & set(SHORT)), None)
            t = next(iter(m & set(TAN)), None)
            if not (ph and ph[-1] in ("a", "aː")):
                emit("a", "ta_marbuta")
            if not pause and (v or t):  # connected: construct / case ending written -> t + vowel (+ n)
                emit("t")
                emit(SHORT[v] if v else TAN[t])
                if t:
                    emit("n")
            i += 1
            continue
        if c in "وي" and not (m & (set(SHORT) | {SHADDA, SUKUN} | set(TAN))) and i > 0 and ph and ph[-1] not in ("aː", "iː", "uː"):
            long_v = "uː" if c == "و" else "iː"
            short = "u" if c == "و" else "i"
            if prev_v == short:
                ph[-1] = long_v
                i += 1
                continue
            plural_waw = c == "و" and nxt == "ا" and i + 1 == n - 1  # -uː + silent alif (قالوا); v1 read w
            if prev_v is None and ph[-1] not in ("a",) and (nxt != "ا" or plural_waw):
                # previous consonant has no written vowel: read the letter as a long vowel (mater lectionis)
                if not diac or (i > 0 and not u[i - 1][1]):
                    emit(long_v, "mater_guess")
                    i += 1
                    continue
        if c not in CONS:
            return None
        p = CONS[c]
        if SHADDA in m:
            p += "ː"
        emit(p, "jim_dialect" if c == "ج" else "")
        v = next(iter(m & set(SHORT)), None)
        if DAGGER in m:
            emit("aː")  # dagger alif: long a (a written fatha is the same vowel)
        elif v:
            if not (last and pause):
                emit(SHORT[v])
        elif m & set(TAN):
            t = next(iter(m & set(TAN)))
            if t == "ً" and i + 1 < n and u[i + 1][0] == "ا" and i + 1 == n - 1:
                emit("a", "tan_fath")  # resolved on the seat alif
            elif not (last and pause):
                emit(TAN[t])
                emit("n")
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


def sentence(text: str, mode: str = "connected"):
    """-> dict(ipa, phones_per_word, flags_per_word, diacritised_words, words, mode) or None (rejected)."""
    if mode not in MODES:
        raise ValueError(mode)
    ws = words_of(text)
    if not ws:
        return None
    ipa, flags, dia, spell = [], [], 0, []
    for k, w in enumerate(ws):
        r = word(w, pause=mode == "pausal" or k == len(ws) - 1, after_word=mode == "connected" and k > 0)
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
            "vowels": "written" if guessed == 0 else "guessed", "n_vowel_guess": guessed, "mode": mode,
            "article_unresolved": sum(article_unresolved(w) for w in spell), "g2p": "ar_g2p_v2"}


def article_unresolved(w: str) -> bool:
    """The word starts (after a proclitic) with an ال read as the article without supporting marks (pure)."""
    u = units(w)
    diac = any(m & (set(SHORT) | {SUKUN, SHADDA} | set(TAN)) for _, m in u)
    if len(u) > 3 and u[0][0] in "وفبكل" and article_reading(u, 1, diac) == "unmarked":
        return True
    return article_reading(u, 0, diac) == "unmarked"


SELFTEST = [
    ("قَالَ", "qaːla"), ("الطَّالِبُ", "atˤːaːlibu"), ("حَبِيب", "ħabiːb"), ("عَيْن", "ʕajn"), ("ضَرَبَ", "dˤaraba"),
    ("ظَلَمَ", "ðˤalama"), ("الْقَمَر", "alqamar"), ("مَدْرَسَة", "madrasa"), ("صَبْر", "sˤabr"), ("غَرْب", "ʁarb"),
    ("خُبْز", "χubz"), ("وَالشَّمْس", "waʃːams"), ("كِتَاب", "kitaːb"), ("يَقُولُونَ", "jaquːluːna"),
]


SENT_TESTS = [  # (text, mode, ipa): v2 review fixes
    ("اِلْتَقَى", "connected", "iltaqaː"), ("هٰذَا", "connected", "haːðaː"), ("الرَّحْمَٰن", "connected", "arːaħmaːn"),
    ("مَدْرَسَةُ الطَّالِبِ", "connected", "madrasatu tˤːaːlib"), ("مَدْرَسَةُ الطَّالِبِ", "pausal", "madrasa atˤːaːlib"),
    ("كِتَابٌ جَدِيدٌ", "connected", "kitaːbun d͡ʒadiːd"), ("قَرَأْتُ كِتَابًا", "connected", "qaraʔtu kitaːba"),
    ("كِتَابًا جَدِيدًا", "connected", "kitaːban d͡ʒadiːda"), ("قَالَ الْوَلَدُ", "connected", "qaːla lwalad"),
    ("بَيْت", "connected", "bajt"), ("قَوْل", "connected", "qawl"),
    ("الَّذِينَ", "connected", "alːaðiːn"), ("قَالَ الَّذِي", "connected", "qaːla lːaðiː"), ("الذي", "connected", "alːaðiː"),
    ("والتي", "connected", "walːatiː"), ("قالوا", "connected", "qaːluː"), ("اللَّهُ قَالَ", "connected", "alːahu qaːl"),
]
REJECT_TESTS = [("شڨ", "unsupported_letter:ڨ"), ("abc", "latin_or_digit"), ("قَالَ", None)]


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
    for text, mode, want in SENT_TESTS:
        got = sentence(text, mode)
        got = got and got["ipa"]
        ok = got == want
        bad += not ok
        print(("ok  " if ok else "BAD ") + mode, text, got, "" if ok else f"(want {want})")
    for text, want in REJECT_TESTS:
        got = reject_reason(text)
        bad += got != want
        print(("ok  " if got == want else "BAD ") + "reject", text, got)
    g = sentence("التقى")
    ok = g["ipa_flags"][0][0] == "article_guess" and g["article_unresolved"] == 1
    bad += not ok
    print(("ok  " if ok else "BAD ") + "unvocalised article flagged:", g["ipa"], g["ipa_flags"], g["article_unresolved"])
    g = sentence("الْقَمَر")
    ok = g["article_unresolved"] == 0 and "article_guess" not in g["ipa_flags"][0]
    bad += not ok
    print(("ok  " if ok else "BAD ") + "marked article not flagged:", g["ipa"], g["ipa_flags"])
    print("SELFTEST", "PASS" if bad == 0 else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    for line in sys.stdin:
        print(json.dumps(sentence(line), ensure_ascii=False))

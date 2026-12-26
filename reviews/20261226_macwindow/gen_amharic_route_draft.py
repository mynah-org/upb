"""Generate amharic_route_table_draft.csv from unicodedata (Mac-only, no network).

Enumerates U+1200..U+137F, keeps Lo syllable chars (+ the 3 Mn combining
marks, flagged), parses (series, vowel_order) from the Unicode character
NAME (not codepoint offsets -- offsets break on the labialized rows, which
have unassigned holes), and attaches a DRAFT IPA per series.

Every IPA value here is a DRAFT pending cross-check against a published
Amharic inventory + espeak `-v am` base-series check on a worker.
Ejective-series rows are explicitly DRAFT_EJECTIVE_* statuses.

Usage: python3 gen_amharic_route_draft.py
Writes amharic_route_table_draft.csv next to this script; prints asserts.
"""
import csv
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # workspace root (upbn import below)

# --- series (consonant part of the Unicode name) -> draft IPA consonant ---
# status classes: plain primary DRAFT; mergers DRAFT_MERGED_SERIES;
# ejectives DRAFT_EJECTIVE_PENDING_INVENTORY_CROSSCHECK (PH excluded v1);
# labialized DRAFT_LABIALIZED_SINGLE_SEGMENT (single token, base + U+02B7).
SERIES_IPA = {
    "H": ("h", "DRAFT"), "HH": ("h", "DRAFT_MERGED_SERIES"),
    "X": ("h", "DRAFT_MERGED_SERIES"),
    "L": ("l", "DRAFT"), "M": ("m", "DRAFT"),
    "SZ": ("s", "DRAFT_MERGED_SERIES"), "S": ("s", "DRAFT"),
    "SH": ("ʃ", "DRAFT"), "R": ("r", "DRAFT"),
    "Q": ("q", "DRAFT"), "QW": ("qʷ", "DRAFT_LABIALIZED_SINGLE_SEGMENT"),
    "QH": ("qʰ", "DRAFT_PROVISIONAL_SERIES_FUNCTION"),
    "QHW": ("qʷʰ", "DRAFT_PROVISIONAL_SERIES_FUNCTION"),
    "B": ("b", "DRAFT"), "V": ("v", "DRAFT"),
    "T": ("t", "DRAFT"), "C": ("tʃ", "DRAFT"),
    "KX": ("kʰ", "DRAFT_PROVISIONAL_SERIES_FUNCTION"),
    "N": ("n", "DRAFT"), "NY": ("ɲ", "DRAFT"),
    "GLOTTAL": ("ʔ", "DRAFT"), "PHARYNGEAL": ("ʔ", "DRAFT_MERGED_SERIES"),
    "K": ("k", "DRAFT"), "KW": ("kʷ", "DRAFT_LABIALIZED_SINGLE_SEGMENT"),
    "KXW": ("kʷʰ", "DRAFT_PROVISIONAL_SERIES_FUNCTION"),
    "W": ("w", "DRAFT"), "Z": ("z", "DRAFT"), "ZH": ("ʒ", "DRAFT"),
    "Y": ("j", "DRAFT"), "D": ("d", "DRAFT"),
    "DD": ("d", "DRAFT_MERGED_SERIES"), "J": ("dʒ", "DRAFT"),
    "G": ("ɡ", "DRAFT"), "GW": ("ɡʷ", "DRAFT_LABIALIZED_SINGLE_SEGMENT"),
    "GG": ("ɡ", "DRAFT_MERGED_SERIES"),
    # ejectives (Unicode names TH/PH/TS/TZ/CH at U+1320/U+1330/U+1338/U+1340/U+1328)
    "TH": ("tʼ", "DRAFT_EJECTIVE_PENDING_INVENTORY_CROSSCHECK"),
    "CH": ("t͡ʃʼ", "DRAFT_EJECTIVE_PENDING_INVENTORY_CROSSCHECK"),
    "PH": ("pʼ", "DRAFT_EJECTIVE_EXCLUDE_V1_LOANWORD_RESIDUE"),
    "TS": ("t͡sʼ", "DRAFT_EJECTIVE_PENDING_INVENTORY_CROSSCHECK"),
    "TZ": ("t͡sʼ", "DRAFT_EJECTIVE_MERGED_VARIANT_PENDING_CROSSCHECK"),
    "F": ("f", "DRAFT"), "P": ("p", "DRAFT"),
    "RY": ("rj", "DRAFT_EXCLUDE_V1_ARCHAIC"), "MY": ("mj", "DRAFT_EXCLUDE_V1_ARCHAIC"),
    "FY": ("fj", "DRAFT_EXCLUDE_V1_ARCHAIC"),
}
LABIALIZED_SERIES = {"KW", "GW", "QW", "QHW", "KXW"}
# Unicode-name vowel suffix -> (order label, draft vowel IPA)
# Orders 1/6 ARBITRATED 2026-12-27 (see AMHARIC_ROUTE_DRAFT.md addendum):
# order 1 (A-suffix, <ä>) = ə, order 6 (E-suffix, <ə>) = ɨ for Amharic.
# Sources: Amharic phonology inventory (<ə> /ɨ/, <ä> /ə/) + fidel chart
# (order-6 column [ɨ], order-1 column [ə]); Ge'ez script page: "the ə (/ɨ/)
# form is used (the character in the sixth column)". Unicode CV names are
# not phonetic evidence. espeak-ng 1.52.0 --ipa=2 probe agrees (ጠ->tʼə, ጥ->tʼɨ).
VOWELS = {
    "A": ("1:A", "ə"), "U": ("2:U", "u"), "I": ("3:I", "i"),
    "AA": ("4:AA", "a"), "EE": ("5:EE", "e"), "E": ("6:E", "ɨ"),
    "O": ("7:O", "o"),
}
# Draft vowel override inside labialized series (no U/O forms exist there;
# the A-form is /a/-like, e.g. KWA, not /kʷə/). E-form follows the same
# arbitrated order-6 value ɨ. Remaining overrides PENDING cross-check.
LAB_VOWELS = {"A": "a", "I": "i", "AA": "a", "EE": "e", "E": "ɨ"}
ORDER8_SUFFIXES = ("WAA", "WEE", "WA", "WI", "WE", "OA")
ORDER8_VOWEL = {"WAA": "a", "WEE": "e", "WA": "a", "WI": "i", "WE": "ɨ", "OA": "a"}
CONS_LONGEST_FIRST = sorted(SERIES_IPA, key=len, reverse=True)
VOWEL_SUFFIXES_LONGEST_FIRST = sorted([*VOWELS, *ORDER8_SUFFIXES], key=len, reverse=True)


def parse_name(name):
    """'ETHIOPIC SYLLABLE KXWAA' -> ('KXW', 'AA'); plain-row 8th -> ('H', 'OA')."""
    rest = name.removeprefix("ETHIOPIC SYLLABLE ")
    for cons in CONS_LONGEST_FIRST:
        if rest.startswith(cons):
            suffix = rest[len(cons):].strip()
            if suffix in VOWELS or suffix in ORDER8_SUFFIXES:
                return cons, suffix
    raise ValueError(f"unparsed Ethiopic name: {name!r}")


def main():
    rows, unassigned = [], []
    for cp in range(0x1200, 0x1380):
        ch = chr(cp)
        name = unicodedata.name(ch, None)
        if name is None:
            unassigned.append(cp)
            continue
        cat = unicodedata.category(ch)
        if cat == "Mn":  # U+135D/U+135E/U+135F combining marks
            rows.append([ch, f"U+{cp:04X}", name, "COMBINING_MARK", "n/a", "",
                         "COMBINING_MARK_DRAFT_SEE_MD"])
            continue
        if cat != "Lo" or not name.startswith("ETHIOPIC SYLLABLE"):
            continue  # punctuation/digits: documented in MD, not route rows
        cons, suffix = parse_name(name)
        cons_ipa, status = SERIES_IPA[cons]
        if suffix in ORDER8_SUFFIXES:
            if cons in LABIALIZED_SERIES:  # unreachable if cons-first parse wins; kept safe
                vowel = LAB_VOWELS.get(suffix.rstrip("W") or "A", "a")
                ipa, order, st = cons_ipa + vowel, f"8lab:{suffix}", status
            else:
                ipa = cons_ipa + "w" + ORDER8_VOWEL[suffix]
                order, st = f"8:{suffix}", "DRAFT_8TH_ORDER_EXCLUDE_V1"
        else:
            order, vowel = VOWELS[suffix]
            if cons in LABIALIZED_SERIES:
                try:
                    vowel = LAB_VOWELS[suffix]
                except KeyError:
                    raise ValueError(f"labialized series {cons} with unexpected suffix {suffix}")
                order = f"lab:{order}"
            ipa, st = cons_ipa + vowel, status
        if suffix in ("A", "E") and cons not in LABIALIZED_SERIES:
            st += ";ORDER1_6_ARBITRATED_2026-12-27"
        rows.append([ch, f"U+{cp:04X}", name, cons, order, ipa, st])

    # asserts: every route char is NFC/NFD-stable and non-decomposing
    for r in rows:
        ch = r[0]
        assert unicodedata.normalize("NFC", ch) == ch, r
        assert unicodedata.normalize("NFD", ch) == ch, r
        assert unicodedata.decomposition(ch) == "", r

    out = HERE / "amharic_route_table_draft.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fidel_char", "codepoint", "unicode_name", "series",
                    "vowel_order", "ipa_draft", "status"])
        w.writerows(rows)

    from collections import Counter
    syll = [r for r in rows if r[3] != "COMBINING_MARK"]
    print(f"unicodedata={unicodedata.unidata_version} python={sys.version.split()[0]}")
    print(f"syllable rows (Lo)={len(syll)} combining rows={len(rows)-len(syll)} "
          f"unassigned in U+1200-137F={len(unassigned)}")
    print("unassigned:", " ".join(f"U+{c:04X}" for c in unassigned))
    print("series counts:", dict(sorted(Counter(r[3] for r in syll).items())))
    print("status counts:", dict(sorted(Counter(r[6] for r in rows).items())))
    for ser in ("TH", "CH", "PH", "TS", "TZ", "KW", "GW"):
        ex = [f"{r[0]}={r[5]}" for r in syll if r[3] == ser]
        print(f"{ser}: {' '.join(ex)}")

    # segmenter checks against the real upbn.phonetics_v2 (executed)
    from upbn.phonetics_v2 import (SegmenterConfig, segment_feature_vector,
                                   segment_utterance)
    cfg = SegmenterConfig()
    def segs(ipa):
        return [t.text for t in segment_utterance(ipa, cfg)]
    assert segs("kʷa") == ["kʷ", "a"], segs("kʷa")
    assert segs("ɡʷa") == ["ɡʷ", "a"]
    assert segs("tʼa") == ["tʼ", "a"]
    assert segs("t͡sʼa") == ["t͡sʼ", "a"]
    assert segs("t͡ʃʼa") == ["t͡ʃʼ", "a"]
    assert segs("tsʼa") == ["t", "sʼ", "a"], segs("tsʼa")  # untied hazard, documented
    distinct = sorted({r[5] for r in syll})
    for ipa in distinct:  # every draft token must parse with no unknown symbol
        for tok in segs(ipa):
            segment_feature_vector(tok, allow_unknown=False)
    print(f"segmenter asserts PASS; distinct draft IPA strings checked={len(distinct)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

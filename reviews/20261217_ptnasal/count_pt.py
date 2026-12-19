#!/usr/bin/env python3
"""Count PT nasal-vowel tokens and contexts in the PT donor pool (CPU, no audio).

Pool (dgx2): ~/upb-runtime/exp/s1/pt_dose/{R1,eval}.jsonl. Words are segmented with the STIT pin
`stit.ctc_tail.expected_phones` (the same segmentation the exporter uses, so the global phone index
j matches it); equality with `stit.phonetics.segment` is checked on a sample and reported. Nasal
pairs counted (all tilde segments present in the pool, NFC segment forms):
  U+0250+U+0303 | U+0250   (the most frequent, orthographic a~)
  U+028A+U+0303 | U+028A   (second, mostly the -a~U~ diphthong offglide)
  U+0169 | u               (third, NFC precomposed as segmented)
  U+00F5 | o               (rare)
For every token we record neighbours, position, speaker half (sha256 rule of identity_calib) and
nasal-adjacency strata (next/prev nasal consonant or nasal vowel within word).

Adapted from reviews/20261217_contrasts/count_cells.py. usage:
  count_pt.py OUT.json POOL.jsonl [POOL.jsonl ...] [--stit-src DIR]
Refuses to overwrite OUT.json.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path

HOME = Path.home()

PAIRS = {
    "pt": [("ɐ̃", "ɐ"), ("ʊ̃", "ʊ"),
           ("ũ", "u"), ("õ", "o")],
}
SEG_TO_PAIR = {}
for lang, pairs in PAIRS.items():
    for marked, plain in pairs:
        SEG_TO_PAIR[marked] = (lang, f"{marked}|{plain}", "marked")
        SEG_TO_PAIR[plain] = (lang, f"{marked}|{plain}", "plain")

VOWELS = set("aeiouyɑɐɒæɛɜəɘɚɨɪɔøœɵʉʊʌɯɤʏ")
FRONT_VOWELS = set("eiyøœɛɪʏæ")
BACK_VOWELS = set("aouɑɒɔʊʌɯ")
NASAL_CONS = {"m", "n", "ɲ", "ŋ"}


def strip_length(seg):
    return unicodedata.normalize("NFC", str(seg)).replace("ː", "").replace("ˑ", "")


def base(seg):
    b = strip_length(seg)
    if not b:
        return ""
    return unicodedata.normalize("NFD", b)[0]


def is_vowel(seg):
    if seg is None:
        return False
    b = strip_length(seg)
    if "̃" in unicodedata.normalize("NFD", b):
        return False
    return base(seg) in VOWELS


def seg_class(seg):
    """Coarse class of a neighbouring segment: vowel_front/vowel_back/vowel_other/nasal/other/start."""
    if seg is None:
        return "start"
    b = base(seg)
    if b in NASAL_CONS:
        return "nasal"
    if is_vowel(seg):
        if b in FRONT_VOWELS:
            return "vowel_front"
        if b in BACK_VOWELS:
            return "vowel_back"
        return "vowel_other"
    return "other_cons"


def half_of(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def position(k, n):
    return "initial" if k == 0 else "final" if k == n - 1 else "medial"


def _has_tilde(seg):
    return seg is not None and "̃" in unicodedata.normalize("NFD", strip_length(seg))


def _is_nasal_cons(seg):
    return seg is not None and base(seg) in NASAL_CONS


def strata(prev_word_seg, next_word_seg, prev_utt_seg):
    return {
        "intervocalic_within_word": bool(is_vowel(prev_word_seg) and is_vowel(next_word_seg)),
        "postvocalic_within_word": bool(is_vowel(prev_word_seg)),
        "postvocalic_utt": bool(is_vowel(prev_utt_seg)),
        "postnasal_utt": bool(prev_utt_seg is not None and base(prev_utt_seg) in NASAL_CONS),
        "utt_initial": prev_utt_seg is None,
        "word_initial": prev_word_seg is None,
        "word_final": next_word_seg is None,
        "next_is_nasal_cons": bool(_is_nasal_cons(next_word_seg)),
        "prev_is_nasal_cons": bool(_is_nasal_cons(prev_word_seg)),
        "next_is_nasal_vowel": bool(_has_tilde(next_word_seg)),
        "prev_is_nasal_vowel": bool(_has_tilde(prev_word_seg)),
        "nasal_adjacent_word": bool(_is_nasal_cons(prev_word_seg) or _is_nasal_cons(next_word_seg)
                                   or _has_tilde(prev_word_seg) or _has_tilde(next_word_seg)),
    }


def plan_row(row, phones_by_word):
    """Target-token plans for one utterance (pure; phones_by_word injected)."""
    lang = str(row.get("language", ""))
    speaker = str(row.get("speaker", ""))
    plans = []
    j = 0
    flat = []  # (seg, word_index, k)
    for wi, ph in enumerate(phones_by_word):
        for k, p in enumerate(ph):
            flat.append((unicodedata.normalize("NFC", str(p)), wi, k))
    for idx, (seg, wi, k) in enumerate(flat):
        hit = SEG_TO_PAIR.get(seg)
        if hit is None or hit[0] != lang:
            j += 1
            continue
        word_phones = phones_by_word[wi]
        prev_word = unicodedata.normalize("NFC", str(word_phones[k - 1])) if k > 0 else None
        next_word = unicodedata.normalize("NFC", str(word_phones[k + 1])) if k + 1 < len(word_phones) else None
        prev_utt = flat[idx - 1][0] if idx > 0 else None
        _, pair, kind = hit
        plans.append({
            "filename": str(row.get("filename", "")), "language": lang, "speaker": speaker,
            "half": half_of(speaker), "j": j, "seg": seg, "kind": kind, "pair": pair,
            "word_index": wi, "k": k, "n_phones_word": len(word_phones),
            "position": position(k, len(word_phones)),
            "prev_word_seg": prev_word, "next_word_seg": next_word, "prev_utt_seg": prev_utt,
            "prev_word_class": seg_class(prev_word), "prev_utt_class": seg_class(prev_utt),
            "next_word_class": seg_class(next_word),
            "strata": strata(prev_word, next_word, prev_utt),
        })
        j += 1
    return plans


def _import_segmenters(stit_src):
    cands = [stit_src, os.environ.get("UPB_STIT_PIN_SRC"),
             str(HOME / "upb-runtime/stit/8b9631f/src"), str(HOME / "upb-runtime/stit/current/src")]
    for cand in cands:
        if cand and Path(cand, "stit", "ctc_tail.py").exists():
            sys.path.insert(0, cand)
            try:
                from stit.ctc_tail import expected_phones
                import stit
                seg_note = None
                try:
                    from stit.phonetics import segment as ph_segment
                    seg_note = ph_segment
                except Exception:
                    seg_note = None
                return expected_phones, seg_note, str(Path(stit.__file__).resolve())
            except Exception:
                continue
    raise SystemExit("stit pin not importable: set --stit-src or UPB_STIT_PIN_SRC; refusing a fallback segmenter")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--stit-src")
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6

    expected_phones, ph_segment, stit_path = _import_segmenters(a.stit_src)

    counts = collections.Counter()
    speakers = collections.defaultdict(set)  # (pair, seg, half) -> speakers
    strat_counts = collections.Counter()     # (pair, seg, stratum) -> n
    prevclass_counts = collections.Counter()  # (pair, seg, prev_word_class) -> n
    prevutt_counts = collections.Counter()    # (pair, seg, prev_utt_class) -> n
    stats = collections.Counter()
    seg_check = {"checked": 0, "mismatch_words": 0}

    seen_files = set()
    for pool_path in a.pools:
        for line in open(pool_path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            fn = str(row.get("filename", ""))
            if fn in seen_files:
                stats["rows_duplicate_filename"] += 1
                continue
            seen_files.add(fn)
            stats["rows"] += 1
            stats[f"rows_{row.get('language')}"] += 1
            words = str(row.get("ipa", "")).split()
            phones_by_word = []
            for w in words:
                ph = expected_phones(w)
                phones_by_word.append(ph)
                if ph_segment is not None and seg_check["checked"] < 2000:
                    seg_check["checked"] += 1
                    try:
                        if [unicodedata.normalize("NFC", str(p)) for p in ph_segment(w)] != \
                           [unicodedata.normalize("NFC", str(p)) for p in ph]:
                            seg_check["mismatch_words"] += 1
                    except Exception:
                        seg_check["mismatch_words"] += 1
            for p in plan_row(row, phones_by_word):
                key = (p["pair"], p["seg"])
                counts[key] += 1
                counts[(p["pair"], p["seg"], f"half{p['half']}")] += 1
                speakers[(p["pair"], p["seg"], p["half"])].add(p["speaker"])
                for sname, sval in p["strata"].items():
                    if sval:
                        strat_counts[(p["pair"], p["seg"], sname)] += 1
                prevclass_counts[(p["pair"], p["seg"], p["prev_word_class"])] += 1
                prevutt_counts[(p["pair"], p["seg"], p["prev_utt_class"])] += 1
                stats["tokens_target"] += 1

    def table(counter, extra_keys):
        out = {}
        for (pair, seg), n in sorted(((k[:2], v) for k, v in counter.items() if len(k) == 2)):
            out[f"{pair} :: {seg}"] = n
        return out

    summary = {
        "schema": "upb-contrast-counts/1",
        "stit_module": stit_path,
        "pools": a.pools,
        "stats": dict(sorted(stats.items())),
        "segment_check_expected_vs_phonetics": seg_check,
        "tokens_by_pair_seg": {f"{k[0]} :: {k[1]}": v for k, v in sorted(counts.items()) if len(k) == 2},
        "tokens_by_pair_seg_half": {
            f"{k[0]} :: {k[1]} :: {k[2]}": v for k, v in sorted(counts.items()) if len(k) == 3},
        "speakers_by_pair_seg_half": {
            f"{k[0]} :: {k[1]} :: half{k[2]}": len(v) for k, v in sorted(speakers.items())},
        "strata_counts": {f"{k[0]} :: {k[1]} :: {k[2]}": v for k, v in sorted(strat_counts.items())},
        "prev_word_class_counts": {f"{k[0]} :: {k[1]} :: {k[2]}": v for k, v in sorted(prevclass_counts.items())},
        "prev_utt_class_counts": {f"{k[0]} :: {k[1]} :: {k[2]}": v for k, v in sorted(prevutt_counts.items())},
    }
    a.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

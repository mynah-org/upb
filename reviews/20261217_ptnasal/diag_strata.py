#!/usr/bin/env python3
"""Post-hoc context diagnostic for a calibrated PT nasal cell (pure; no model).

Reads a pt_nasal_export extract, applies the fixed threshold from a calibration JSON
(identity_calib --one-vs-rest feature, both ũ vocab forms for the utilde cell), and reports
recall / twin FA / AUC on speaker half 1 overall and within context subgroups defined by
boolean row fields (nasal_adjacent_word, next_is_nasal_cons, next_is_nasal_vowel, word_final).
A subgroup is applied to BOTH classes (pos and neg tokens in that subgroup), so a drop in a
subgroup means the rule does not transport to that context -- it is a diagnostic, not a
second calibration. Also reports, for atilde positive tokens, how often the recogniser's
combined diphthong symbol (U+0250 U+0303 U+028A U+0303) is present and beats the single
ɐ̃ symbol, split by next_is_nasal_vowel.

usage: diag_strata.py EXTRACT.jsonl PANEL.jsonl CAL.json OUT.json CELL   CELL in {atilde, utilde}
Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from pathlib import Path

A_TILDE = "ɐ̃"
A = "ɐ"
U_TILDE_SEG = "ũ"
U_TILDE_NFD = "ũ"
U = "u"
DIPHTHONG = "ɐ̃ʊ̃"
CELLS = {
    "atilde": {"pos_syms": [A_TILDE], "pos_tok": A_TILDE, "neg_tok": A},
    "utilde": {"pos_syms": [U_TILDE_SEG, U_TILDE_NFD], "pos_tok": U_TILDE_SEG, "neg_tok": U},
}
NO_EVIDENCE = -1e9


def half_of(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def feature(row, pos_syms):
    mp = row.get("max_post")
    if not isinstance(mp, dict):
        return None
    floor = float(row.get("max_post_floor") or 0.001)
    p = max([float(mp.get(s, 0.0)) for s in pos_syms] + [0.0])
    if p < floor:
        return NO_EVIDENCE
    n = max([float(v) for k, v in mp.items() if k not in pos_syms] + [floor])
    return math.log(p) - math.log(n)


def auc(pos, neg):
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rank_sum += r * sum(1 for kk in range(i, j) if allv[kk][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def rates(pos_vals, neg_vals, t):
    return {
        "n_pos": len(pos_vals), "n_neg": len(neg_vals),
        "recall": (sum(v >= t for v in pos_vals) / len(pos_vals)) if pos_vals else None,
        "twin_fa": (sum(v >= t for v in neg_vals) / len(neg_vals)) if neg_vals else None,
        "auc": auc(pos_vals, neg_vals),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extract")
    ap.add_argument("panel")
    ap.add_argument("cal")
    ap.add_argument("out", type=Path)
    ap.add_argument("cell", choices=sorted(CELLS))
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite")
        return 6
    c = CELLS[a.cell]
    cal = json.load(open(a.cal, encoding="utf-8"))
    t = float(cal["threshold"])
    spk = {}
    for line in open(a.panel, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            spk[str(r["filename"])] = str(r.get("speaker"))

    rows = []  # (cls, half, feature, row)
    for line in open(a.extract, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        sym = unicodedata.normalize("NFC", str(r.get("sym", ""))) if a.cell == "utilde" else str(r.get("sym", ""))
        cls = "pos" if sym == c["pos_tok"] else "neg" if sym == c["neg_tok"] else None
        if cls is None:
            continue
        sp = spk.get(str(r.get("filename")))
        v = feature(r, c["pos_syms"])
        rows.append((cls, half_of(sp) if sp else None, v, r))

    def subgroup(name, fn):
        out = {}
        for half_label, half in (("report_half1", 1), ("fit_half0", 0)):
            pos = [v for (cls, h, v, r) in rows if cls == "pos" and h == half and v is not None and fn(r)]
            neg = [v for (cls, h, v, r) in rows if cls == "neg" and h == half and v is not None and fn(r)]
            out[half_label] = rates(pos, neg, t)
        return out

    groups = {
        "all": lambda r: True,
        "nasal_adjacent_word": lambda r: r.get("nasal_adjacent_word") is True,
        "not_nasal_adjacent_word": lambda r: r.get("nasal_adjacent_word") is not True,
        "next_is_nasal_cons": lambda r: r.get("next_is_nasal_cons") is True,
        "next_is_nasal_vowel": lambda r: r.get("next_is_nasal_vowel") is True,
        # exporter rows carry position + next_word_seg, not a word_final boolean
        "word_final": lambda r: r.get("position") == "final" or r.get("next_word_seg") is None,
        "not_word_final": lambda r: not (r.get("position") == "final" or r.get("next_word_seg") is None),
    }
    res = {"schema": "upb-pt-nasal-diag/1", "cell": a.cell,
           "threshold": t, "calibration": str(a.cal),
           "groups": {g: subgroup(g, fn) for g, fn in groups.items()},
           "unread_tokens": sum(1 for (_c, _h, v, _r) in rows if v is None)}

    if a.cell == "atilde":
        # combined diphthong symbol confusability on positive tokens (report half)
        for label, fn in (("next_is_nasal_vowel", lambda r: r.get("next_is_nasal_vowel") is True),
                          ("other", lambda r: r.get("next_is_nasal_vowel") is not True)):
            toks = [r for (cls, h, v, r) in rows if cls == "pos" and h == 1 and v is not None and fn(r)]
            with_diph = [r for r in toks if isinstance(r.get("max_post"), dict) and DIPHTHONG in r["max_post"]]
            beating = [r for r in with_diph
                       if float(r["max_post"].get(DIPHTHONG, 0)) > float(r["max_post"].get(A_TILDE, 0))]
            res.setdefault("diphthong_symbol_on_atilde_pos_report_half1", {})[label] = {
                "n_pos": len(toks), "n_diph_present": len(with_diph), "n_diph_beats_atilde": len(beating),
                "share_diph_beats": (len(beating) / len(toks)) if toks else None}
    if a.cell == "utilde":
        toks = [r for (cls, h, v, r) in rows if cls == "pos" and h == 1 and v is not None]
        nfc_wins = sum(1 for r in toks
                       if float(r["max_post"].get(U_TILDE_SEG, 0)) >= float(r["max_post"].get(U_TILDE_NFD, 0))
                       and float(r["max_post"].get(U_TILDE_SEG, 0)) >= 0.001)
        nfd_wins = sum(1 for r in toks
                       if float(r["max_post"].get(U_TILDE_NFD, 0)) > float(r["max_post"].get(U_TILDE_SEG, 0)))
        res["utilde_vocab_forms_on_pos_report_half1"] = {
            "n_pos": len(toks), "nfc_form_wins": nfc_wins, "nfd_form_wins": nfd_wins}

    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

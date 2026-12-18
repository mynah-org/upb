#!/usr/bin/env python3
"""Candidate posterior features for PT nasal cells, recomputed from an existing
window-max-posterior extract (pt_nasal_export output schema; pure, no model).

Motivation (declared BEFORE any confirmatory eval-reader posterior exists):
prior R1 attempt (reviews/20261217_ptnasal/REPORT.md sec.3.2) measured three
instrument defects: (i) nasal tokens with no nasal-symbol mass in the +-6 frame
window (NO_EVIDENCE), (ii) the combined diphthong symbol atop-tilde+U-tilde
beating the single atilde symbol on 61% of diphthong-context atilde tokens,
(iii) oral vowels before a nasal consonant carrying nasal posterior mass.
Candidates below are the minimal feature redefinitions those diagnostics imply.
All are computed from the SAME max_post dicts as the baseline, so stage-1
screening costs no recogniser pass. Finalists must still pass the deployed
identity_calib --feature route with a speaker-cluster bootstrap, on speakers
disjoint from the fit set.

Symbols are built by codepoint (no shell carries combining characters):
  ATILDE = U+0250 U+0303 ; ADIPH = U+0250 U+0303 U+028A U+0303 (vocab id 183)
  UTILDE_NFC = U+0169 ; UTILDE_NFD = u U+0303
  NASAL_CONS_SYMS = m n U+014B U+0272

Feature definitions (floor 0.001; NO_EVIDENCE=-1e9 when numerator max < floor,
matching identity_calib/bootstrap_ci conventions):
  f0_ovr        baseline one-vs-rest (prior attempt)
  f1_diph_ovr   numerator pos U {ADIPH} (atilde only; utilde = f0), OvR rival
  f2_nascons_ovr numerator pos U NASAL_CONS_SYMS, OvR rival
  f3_diph_nascons_ovr numerator pos U {ADIPH} U NASAL_CONS_SYMS, OvR rival
  f4_pair_twin  log max(pos) - log max({twin sym})   (pairwise, prior two-class)
  f5_diph_pair_twin  log max(pos U {ADIPH}) - log max({twin sym})
  f6_ovr_nonasconsrival  log max(pos U {ADIPH}) - log max(rivals excluding
                       NASAL_CONS_SYMS and pos set)
  f7_diph_nascons_pair  log max(pos U {ADIPH} U NASAL_CONS_SYMS) - log max({twin})
  f8_sum_ovr    log(sum of pos maxes) - log(sum of rival maxes)  (sums of
                window maxima, NOT frame sums; NO_EVIDENCE if pos sum < floor)

usage: feat_candidates.py EXTRACT.jsonl PANEL.jsonl OUT.json [--csv OUT.csv]
Panel supplies filename->speaker. Speaker halves: sha256("identity-calib:"+spk)%2
(identity_calib rule). For every cell x feature x direction (fit half0->rep half1
and swapped) the threshold is best_threshold on the fit half (port of
bootstrap_ci.best_threshold: maximise sens+spec over observed values) and
AUC/recall/twinFA/BA are read on the report half. Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

NO_EVIDENCE = -1e9
FLOOR = 0.001

ATILDE = "ɐ̃"
ADIPH = "ɐ̃ʊ̃"
UTILDE_NFC = "ũ"
UTILDE_NFD = "ũ"
NASAL_CONS_SYMS = {"m", "n", "ŋ", "ɲ"}


def half_of(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def mx(mp, syms):
    return max([float(mp.get(s, 0.0)) for s in syms] + [0.0])


def logratio(p, rival_max):
    if p < FLOOR:
        return NO_EVIDENCE
    return math.log(p) - math.log(max(rival_max, FLOOR))


def ovr_rival(mp, pos_set):
    return max([float(v) for k, v in mp.items() if k not in pos_set] + [FLOOR])


def features(row, cell):
    """Return dict feature-name -> value (or None if unread). cell: 'atilde'|'utilde'."""
    mp = row.get("max_post")
    if not isinstance(mp, dict):
        return None
    if cell == "atilde":
        pos = {ATILDE}
        pos_diph = {ATILDE, ADIPH}
        twin = "ɐ"
    else:
        pos = {UTILDE_NFC, UTILDE_NFD}
        pos_diph = pos
        twin = "u"
    pos_nc = pos | NASAL_CONS_SYMS
    pos_diph_nc = pos_diph | NASAL_CONS_SYMS
    rivals_nonas = max([float(v) for k, v in mp.items()
                        if k not in pos_diph and k not in NASAL_CONS_SYMS] + [FLOOR])
    sum_pos = sum(float(mp.get(s, 0.0)) for s in pos_diph)
    sum_riv = sum(float(v) for k, v in mp.items() if k not in pos_diph)
    return {
        "f0_ovr": logratio(mx(mp, pos), ovr_rival(mp, pos)),
        "f1_diph_ovr": logratio(mx(mp, pos_diph), ovr_rival(mp, pos_diph)),
        "f2_nascons_ovr": logratio(mx(mp, pos_nc), ovr_rival(mp, pos_nc)),
        "f3_diph_nascons_ovr": logratio(mx(mp, pos_diph_nc), ovr_rival(mp, pos_diph_nc)),
        "f4_pair_twin": logratio(mx(mp, pos), mx(mp, {twin})),
        "f5_diph_pair_twin": logratio(mx(mp, pos_diph), mx(mp, {twin})),
        "f6_ovr_nonasconsrival": logratio(mx(mp, pos_diph), rivals_nonas),
        "f7_diph_nascons_pair": logratio(mx(mp, pos_diph_nc), mx(mp, {twin})),
        "f8_sum_ovr": (NO_EVIDENCE if sum_pos < FLOOR else
                       math.log(sum_pos) - math.log(max(sum_riv, FLOOR))),
    }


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


def best_threshold(pos, neg):
    best = (-1.0, 0.0)
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1]


def rates(pos_vals, neg_vals, t):
    rec = sum(v >= t for v in pos_vals) / len(pos_vals)
    fa = sum(v >= t for v in neg_vals) / len(neg_vals)
    return rec, fa, (rec + (1.0 - fa)) / 2.0, auc(pos_vals, neg_vals)


CELLS = {
    "atilde": (ATILDE, "ɐ"),
    "utilde": (UTILDE_NFC, "u"),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extract")
    ap.add_argument("panel")
    ap.add_argument("out", type=Path)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6

    spk = {}
    for line in open(a.panel, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            spk[str(r["filename"])] = str(r.get("speaker"))

    # data[cell][feat][(half, cls)] -> [values]; counts of unread
    data = {c: {} for c in CELLS}
    counts = {c: {"pos": 0, "neg": 0, "unread": 0, "no_speaker": 0} for c in CELLS}
    feat_names = None
    for line in open(a.extract, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        sym = str(r.get("sym", "")).replace("ː", "")
        cell = cls = None
        for c, (p, n) in CELLS.items():
            if sym == p:
                cell, cls = c, "pos"
                break
            if sym == n:
                cell, cls = c, "neg"
                break
        if cell is None:
            continue
        sp = spk.get(str(r.get("filename")))
        if sp is None or sp == "None":
            counts[cell]["no_speaker"] += 1
            continue
        counts[cell][cls] += 1
        fv = features(r, cell)
        if fv is None:
            counts[cell]["unread"] += 1
            continue
        if feat_names is None:
            feat_names = list(fv.keys())
        h = half_of(sp)
        for fn, v in fv.items():
            data[cell].setdefault(fn, {}).setdefault((h, cls), []).append(v)

    results = {"schema": "ptnasal-candidate-screen/1", "counts": counts, "cells": {}}
    rows = []
    for cell in CELLS:
        results["cells"][cell] = {}
        for fn in feat_names:
            d = data[cell].get(fn, {})
            dirs = {}
            for fit_half, rep_half, dname in ((0, 1, "fit0_rep1"), (1, 0, "fit1_rep0")):
                fp, fn_ = d.get((fit_half, "pos"), []), d.get((fit_half, "neg"), [])
                rp, rn = d.get((rep_half, "pos"), []), d.get((rep_half, "neg"), [])
                if not fp or not fn_ or not rp or not rn:
                    dirs[dname] = None
                    continue
                t = best_threshold(fp, fn_)
                rec, fa, ba, A = rates(rp, rn, t)
                dirs[dname] = {"threshold": t, "auc": A, "ba": ba, "recall": rec,
                               "twin_fa": fa, "fit_pos": len(fp), "fit_neg": len(fn_),
                               "rep_pos": len(rp), "rep_neg": len(rn)}
                rows.append({"cell": cell, "feature": fn, "direction": dname,
                             "threshold": t, "auc": A, "ba": ba, "recall": rec,
                             "twin_fa": fa})
            ok = [dirs[k] for k in dirs if dirs[k]]
            results["cells"][cell][fn] = {
                "directions": dirs,
                "min_auc": min(x["auc"] for x in ok) if ok else None,
                "min_ba": min(x["ba"] for x in ok) if ok else None,
            }
    a.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=["cell", "feature", "direction", "threshold",
                                               "auc", "ba", "recall", "twin_fa"])
            w.writeheader()
            for row in rows:
                w.writerow(row)
    for cell in CELLS:
        print(f"== {cell} ==")
        for fn in feat_names:
            e = results["cells"][cell][fn]
            print(f"{fn:24s} minAUC={e['min_auc']} minBA={e['min_ba']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

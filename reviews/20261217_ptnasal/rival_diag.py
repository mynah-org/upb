#!/usr/bin/env python3
"""Rival-symbol diagnostic for a rejected PT nasal cell (pure; no model).

For speaker-half-1 tokens at the calibrated threshold, reports:
  pos judged-negative: share with NO_EVIDENCE (positive symbol below the 0.001 floor) and
    the distribution of the winning rival symbol (argmax over max_post excluding positives);
  neg judged-positive (false alarms): distribution of the positive symbol that fired
    (for utilde: which vocab form) and the winning rival;
  neg judged-negative / pos judged-positive: winning rival for reference.
usage: rival_diag.py EXTRACT.jsonl PANEL.jsonl CAL.json OUT.json CELL
Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import collections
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
CELLS = {
    "atilde": {"pos_syms": [A_TILDE], "pos_tok": A_TILDE, "neg_tok": A},
    "utilde": {"pos_syms": [U_TILDE_SEG, U_TILDE_NFD], "pos_tok": U_TILDE_SEG, "neg_tok": U},
}


def half_of(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def feature(row, pos_syms):
    mp = row.get("max_post")
    if not isinstance(mp, dict):
        return None
    floor = float(row.get("max_post_floor") or 0.001)
    p = max([float(mp.get(s, 0.0)) for s in pos_syms] + [0.0])
    if p < floor:
        return -1e9
    n = max([float(v) for k, v in mp.items() if k not in pos_syms] + [floor])
    return math.log(p) - math.log(n)


def argmax_excl(mp, excl):
    best, bv = None, -1.0
    for k, v in mp.items():
        if k not in excl and float(v) > bv:
            best, bv = k, float(v)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("extract"); ap.add_argument("panel"); ap.add_argument("cal")
    ap.add_argument("out", type=Path); ap.add_argument("cell", choices=sorted(CELLS))
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite"); return 6
    c = CELLS[a.cell]
    t = float(json.load(open(a.cal, encoding="utf-8"))["threshold"])
    spk = {}
    for line in open(a.panel, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); spk[str(r["filename"])] = str(r.get("speaker"))
    buckets = collections.defaultdict(list)
    for line in open(a.extract, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        sym = str(r.get("sym", ""))
        cls = "pos" if sym == c["pos_tok"] else "neg" if sym == c["neg_tok"] else None
        sp = spk.get(str(r.get("filename")))
        if cls is None or sp is None or half_of(sp) != 1:
            continue
        v = feature(r, c["pos_syms"])
        if v is None:
            continue
        judged_pos = v >= t
        key = f"{cls}_{'judged_pos' if judged_pos else 'judged_neg'}"
        buckets[key].append((r, v))

    def summarise(key):
        toks = buckets.get(key, [])
        rivals = collections.Counter()
        pos_form = collections.Counter()
        no_ev = 0
        for r, v in toks:
            mp = r.get("max_post") or {}
            floor = float(r.get("max_post_floor") or 0.001)
            p = max([float(mp.get(s, 0.0)) for s in c["pos_syms"]] + [0.0])
            if p < floor:
                no_ev += 1
            best_pos = max(c["pos_syms"], key=lambda s: float(mp.get(s, 0.0)))
            if float(mp.get(best_pos, 0.0)) >= floor:
                pos_form[best_pos] += 1
            rivals[argmax_excl(mp, set(c["pos_syms"]))] += 1
        return {"n": len(toks), "n_no_evidence_pos_below_floor": no_ev,
                "winning_positive_form": dict(pos_form.most_common()),
                "top_rivals": [[str(k), v] for k, v in rivals.most_common(8)]}

    res = {"schema": "upb-pt-nasal-rivals/1", "cell": a.cell, "threshold": t,
           "report_half1": {k: summarise(k) for k in
                            ("pos_judged_pos", "pos_judged_neg", "neg_judged_pos", "neg_judged_neg")}}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

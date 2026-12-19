#!/usr/bin/env python3
"""Speaker-cluster bootstrap CIs for an identity_calib posterior-ratio cell (pure; no model).

Recomputes exactly the identity_calib --one-vs-rest feature
  log(max posterior of POS) - log(max posterior of any other symbol in the window)
with the NO_EVIDENCE sentinel (-1e9) when the POS max is below the row floor, splits speakers by
the identity_calib hash rule (fit half 0 / report half 1), fits the threshold on half 0 as
identity_calib.best_threshold does (or takes it from --cal CAL.json), and reports on half 1:
point recall / twin FA / AUC, plus 95% percentile CIs from a cluster bootstrap that resamples
SPEAKERS (not tokens) in the report half (`--nboot` replicates, fixed `--seed`).

usage: bootstrap_ci.py EXTRACT.jsonl PANEL.jsonl OUT.json POS_TOK NEG_TOK [--cal CAL.json]
       [--nboot 2000] [--seed 12345] [--pos-syms "SYM1,SYM2"]
POS_TOK/NEG_TOK are the expected segment symbols (class membership by `sym`); the recogniser
symbols scored are the same strings unless --pos-syms overrides the positive symbol list
(PT ũ cell: the vocab carries the same nasal-u symbol in NFC (U+0169) and NFD (u+U+0303)
forms as two ids, so both count as positive evidence; class token stays the NFC segment).
Ported from reviews/20261217_contrasts/bootstrap_ci.py. Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

NO_EVIDENCE = -1e9


def half_of(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


SCALAR_FEATURE = None  # --feature FIELD: use the presigned scalar row[FIELD] instead of the posterior ratio


def feature(row, pos_syms):
    """identity_calib.feature in --one-vs-rest mode, ported verbatim (or the presigned scalar field)."""
    if SCALAR_FEATURE:
        v = row.get(SCALAR_FEATURE)
        return None if v is None else float(v)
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


def best_threshold(pos, neg):
    best = (-1.0, 0.0)
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1]


def rates(pos_vals, neg_vals, t):
    if not pos_vals or not neg_vals:
        return None, None, None
    rec = sum(v >= t for v in pos_vals) / len(pos_vals)
    fa = sum(v >= t for v in neg_vals) / len(neg_vals)
    return rec, fa, auc(pos_vals, neg_vals)


def pct_ci(sorted_vals, lo=2.5, hi=97.5):
    if not sorted_vals:
        return [None, None]
    n = len(sorted_vals)
    a = sorted_vals[max(0, min(n - 1, int(math.floor(lo / 100 * n))))]
    b = sorted_vals[max(0, min(n - 1, int(math.ceil(hi / 100 * n)) - 1))]
    return [a, b]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extract")
    ap.add_argument("panel")
    ap.add_argument("out", type=Path)
    ap.add_argument("pos_tok")
    ap.add_argument("neg_tok")
    ap.add_argument("--cal")
    ap.add_argument("--pos-syms", help="comma-separated recogniser symbols counted as positive evidence (default: POS_TOK)")
    ap.add_argument("--feature", help="presigned scalar row field to use instead of the posterior ratio")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args(argv)
    if a.feature:
        globals().__setitem__("SCALAR_FEATURE", a.feature)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6

    spk = {}
    for line in open(a.panel, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            spk[str(r["filename"])] = str(r.get("speaker"))

    # (speaker, cls) -> [feature values]; unread tokens (feature None) counted apart
    by = {}
    counts = {"pos": 0, "neg": 0, "unread": 0, "other_sym": 0, "no_speaker": 0}
    for line in open(a.extract, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        sym = str(r.get("sym", "")).replace("ː", "")
        cls = "pos" if sym == a.pos_tok else "neg" if sym == a.neg_tok else None
        if cls is None:
            counts["other_sym"] += 1
            continue
        sp = spk.get(str(r.get("filename")))
        if sp is None or sp == "None":
            counts["no_speaker"] += 1
            continue
        counts[cls] += 1
        v = feature(r, a.pos_syms.split(",") if a.pos_syms else [a.pos_tok])
        if v is None:
            counts["unread"] += 1
            continue
        by.setdefault((sp, half_of(sp), cls), []).append(v)

    def pooled(half, cls, speakers=None):
        vals = []
        for (sp, h, c), vs in by.items():
            if h == half and c == cls and (speakers is None or sp in speakers):
                vals += vs
        return vals

    fit_pos, fit_neg = pooled(0, "pos"), pooled(0, "neg")
    rep_pos, rep_neg = pooled(1, "pos"), pooled(1, "neg")
    if a.cal:
        threshold = float(json.load(open(a.cal, encoding="utf-8"))["threshold"])
        thr_src = a.cal
    else:
        threshold = best_threshold(fit_pos, fit_neg) if fit_pos and fit_neg else None
        thr_src = "fit half0 (best_threshold port)"
    rec, fa, A = rates(rep_pos, rep_neg, threshold) if threshold is not None else (None, None, None)

    # cluster bootstrap over report-half speakers (speakers with any read pos or neg token)
    rep_speakers = sorted({sp for (sp, h, c) in by if h == 1})
    per_spk = {}
    for sp in rep_speakers:
        per_spk[sp] = (by.get((sp, 1, "pos"), []), by.get((sp, 1, "neg"), []))
    rng = random.Random(a.seed)
    boot = {"recall": [], "false_alarm": [], "auc": []}
    for _ in range(a.nboot):
        bp, bn = [], []
        for _i in range(len(rep_speakers)):
            sp = rep_speakers[rng.randrange(len(rep_speakers))]
            bp += per_spk[sp][0]
            bn += per_spk[sp][1]
        r2, f2, a2 = rates(bp, bn, threshold)
        if r2 is not None:
            boot["recall"].append(r2)
        if f2 is not None:
            boot["false_alarm"].append(f2)
        if a2 is not None:
            boot["auc"].append(a2)
    for k in boot:
        boot[k].sort()

    res = {
        "schema": "upb-contrast-bootstrap/1",
        "pos_token": a.pos_tok, "neg_token": a.neg_tok,
        "pos_syms": (a.pos_syms.split(",") if a.pos_syms else [a.pos_tok]),
        "feature": (f"scalar field {SCALAR_FEATURE!r} (presigned; identity_calib --feature mode)"
                    if SCALAR_FEATURE else
                    "log max_post(POS) - log max_post(any other symbol), NO_EVIDENCE=-1e9 if POS below floor"),
        "counts": counts,
        "fit_half0": {"pos_read": len(fit_pos), "neg_read": len(fit_neg)},
        "report_half1": {"pos_read": len(rep_pos), "neg_read": len(rep_neg),
                         "speakers": len(rep_speakers)},
        "threshold": threshold, "threshold_source": thr_src,
        "point": {"recall": rec, "twin_false_alarm": fa, "auc": A},
        "bootstrap_speaker_cluster": {"nboot_requested": a.nboot, "seed": a.seed,
                                      "recall_ci95": pct_ci(boot["recall"]),
                                      "false_alarm_ci95": pct_ci(boot["false_alarm"]),
                                      "auc_ci95": pct_ci(boot["auc"]),
                                      "n_valid_replicates": {k: len(v) for k, v in boot.items()}},
    }
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

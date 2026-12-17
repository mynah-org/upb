#!/usr/bin/env python3
"""Fit-half AUC diagnostics for the lenition scalars (pure; no gating, no report-half peeking for selection).

For each lenition pair in the postvocalic-utterance stratum, computes on speaker half 0 only:
AUC of the posterior feature and of each acoustic scalar (presigned as written by
acoustic_lenition.py; hf_share/zcr_mean raw). The gated feature was neg_closure_share, fixed
before calibration; this table only documents whether any other scalar looked different on the
fit half. usage: feature_diag.py ACOUSTIC_ROWS.jsonl OUT.json  (refuses to overwrite OUT)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import bootstrap_ci as bc

PAIRS = [("β", "b"), ("ð", "d"), ("ɣ", "ɡ")]
SCALARS = ["neg_closure_share", "neg_dip_db", "neg_low_share20", "hf_share", "zcr_mean"]


def half_of(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows")
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    data = {}
    for line in open(a.rows, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("postvocalic_utt") is not True:
            continue
        for marked, plain in PAIRS:
            if r.get("pair") != f"{marked}|{plain}":
                continue
            if half_of(r.get("speaker", "")) != 0:
                continue
            cls = "pos" if r.get("sym") == marked else "neg" if r.get("sym") == plain else None
            if cls is None:
                continue
            cell = data.setdefault(f"{marked}|{plain}", {"pos": [], "neg": []})
            cell[cls].append(r)
    res = {}
    for pair, cell in sorted(data.items()):
        marked = pair.split("|")[0]
        aucs = {"posterior_one_vs_rest": bc.auc(
            [bc.feature(r, [marked]) for r in cell["pos"] if bc.feature(r, [marked]) is not None],
            [bc.feature(r, [marked]) for r in cell["neg"] if bc.feature(r, [marked]) is not None])}
        for s in SCALARS:
            aucs[s] = bc.auc([r[s] for r in cell["pos"] if r.get(s) is not None],
                             [r[s] for r in cell["neg"] if r.get(s) is not None])
        res[pair] = {"fit_half0_n": {"pos": len(cell["pos"]), "neg": len(cell["neg"])}, "auc_fit_half0": aucs}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

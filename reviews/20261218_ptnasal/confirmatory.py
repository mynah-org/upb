#!/usr/bin/env python3
"""Confirmatory evaluation on FRESH speakers (pt_dose eval readers, disjoint
from all R1 calibration speakers). Pure/no-model for posterior features;
numpy for probes. Thresholds are fitted ONLY on R1 (all 28 speakers), then
read once on eval speakers, with speaker-cluster bootstrap CIs over eval
speakers (2,000 replicates, seed 12345, threshold held fixed -- same
conventions as bootstrap_ci.py).

Inputs:
  --r1-extract / --r1-panel : R1 token extract (max_post schema) + panel
  --eval-extract            : eval token extract (same schema, hidden-export pass)
  --r1-prefix / --eval-prefix : hidden-export prefixes (meta+pools) for probes
  --probe-config JSON       : FROZEN choice from the R1 dev screen:
      {"atilde": {"pooling": "span", "layer": 12, "rel": 0.1}, "utilde": {...}}
      plus "primary" key reported regardless ( span_L12_rel0.1 ).
  --feat-config JSON        : FROZEN posterior features to confirm:
      {"atilde": "f5_diph_pair_twin", "utilde": "f2_nascons_ovr"} (example shape)
Both configs must be written (from R1 dev results only) BEFORE this script is
run on eval; the script stamps their hashes into the output.

Reports per cell: posterior confirmatory (recall/FA/AUC/BA + CIs) and probe
confirmatory (same), plus token counts and alignment coverage on eval.
Gates (prior report / identity_calib): AUC>=0.90, BA>=0.85, >=20/class.
Quotable rule (this task): lower 95% CI bound of AUC >= 0.90 AND BA>=0.85 AND
recall>=0.80 AND twin FA<=0.15 (F8 usability bounds) -- applied mechanically
in the output's "quotable" field; prose verdicts stay with the report author.

usage: confirmatory.py --out OUT.json --r1-extract E --r1-panel P --eval-extract E2
       --r1-prefix PRE --eval-prefix PRE2 --probe-config C.json --feat-config C2.json
Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feat_candidates as F  # noqa: E402
import probe_fit as PF  # noqa: E402

SEED = 12345
NBOOT = 2000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pct_ci(sorted_vals):
    if not sorted_vals:
        return [None, None]
    n = len(sorted_vals)
    lo = sorted_vals[max(0, min(n - 1, int(np.floor(0.025 * n))))]
    hi = sorted_vals[max(0, min(n - 1, int(np.ceil(0.975 * n)) - 1))]
    return [float(lo), float(hi)]


def speaker_bootstrap(per_spk, threshold, nboot=NBOOT, seed=SEED):
    """per_spk: {speaker: (pos_vals list, neg_vals list)}. Returns point + CIs."""
    speakers = sorted(per_spk)
    bp0 = [v for s in speakers for v in per_spk[s][0]]
    bn0 = [v for s in speakers for v in per_spk[s][1]]
    rec = sum(v >= threshold for v in bp0) / len(bp0) if bp0 else None
    fa = sum(v >= threshold for v in bn0) / len(bn0) if bn0 else None
    ba = (rec + 1 - fa) / 2 if rec is not None else None
    A = F.auc(bp0, bn0)
    rng = random.Random(seed)
    boot = {"recall": [], "false_alarm": [], "ba": [], "auc": []}
    for _ in range(nboot):
        bp, bn = [], []
        for _i in range(len(speakers)):
            sp = speakers[rng.randrange(len(speakers))]
            bp += per_spk[sp][0]
            bn += per_spk[sp][1]
        if not bp or not bn:
            continue
        r2 = sum(v >= threshold for v in bp) / len(bp)
        f2 = sum(v >= threshold for v in bn) / len(bn)
        boot["recall"].append(r2)
        boot["false_alarm"].append(f2)
        boot["ba"].append((r2 + 1 - f2) / 2)
        a2 = F.auc(bp, bn)
        if a2 is not None:
            boot["auc"].append(a2)
    for k in boot:
        boot[k].sort()
    return {"point": {"recall": rec, "twin_false_alarm": fa, "ba": ba, "auc": A},
            "ci95": {"recall": pct_ci(boot["recall"]), "false_alarm": pct_ci(boot["false_alarm"]),
                     "ba": pct_ci(boot["ba"]), "auc": pct_ci(boot["auc"])},
            "n_pos": len(bp0), "n_neg": len(bn0), "n_speakers": len(speakers),
            "n_valid_replicates": {k: len(v) for k, v in boot.items()}}


def quotable(res):
    p, ci = res["point"], res["ci95"]
    return bool(p["auc"] is not None and ci["auc"][0] is not None and ci["auc"][0] >= 0.90
                and p["auc"] >= 0.90 and p["ba"] >= 0.85
                and p["recall"] >= 0.80 and p["twin_false_alarm"] <= 0.15
                and res["n_pos"] >= 20 and res["n_neg"] >= 20)


def posterior_values(extract_path, panel_path, cell, feat_name):
    """{(speaker): (pos list, neg list)} + coverage counts for one cell/feature."""
    spk = {}
    for line in open(panel_path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            spk[str(r["filename"])] = str(r.get("speaker"))
    pos_tok, neg_tok = F.CELLS[cell]
    per = {}
    counts = {"pos_selected": 0, "neg_selected": 0, "pos_read": 0, "neg_read": 0}
    for line in open(extract_path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        sym = str(r.get("sym", "")).replace("ː", "")
        cls = "pos" if sym == pos_tok else "neg" if sym == neg_tok else None
        if cls is None:
            continue
        counts[f"{cls}_selected"] += 1
        fv = F.features(r, cell)
        if fv is None:
            continue
        counts[f"{cls}_read"] += 1
        sp = spk.get(str(r.get("filename")), str(r.get("speaker", "")))
        per.setdefault(sp, ([], []))
        per[sp][0 if cls == "pos" else 1].append(fv[feat_name])
    return per, counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--r1-extract", required=True)
    ap.add_argument("--r1-panel", required=True)
    ap.add_argument("--eval-extract", required=True)
    ap.add_argument("--eval-panel", required=True)
    ap.add_argument("--r1-prefix", required=True)
    ap.add_argument("--eval-prefix", required=True)
    ap.add_argument("--probe-config", required=True)
    ap.add_argument("--feat-config", required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    probe_cfg = json.load(open(a.probe_config, encoding="utf-8"))
    feat_cfg = json.load(open(a.feat_config, encoding="utf-8"))

    out = {"schema": "ptnasal-confirmatory/1",
           "configs": {"probe_config_sha256": sha(a.probe_config),
                       "feat_config_sha256": sha(a.feat_config),
                       "probe_config": probe_cfg, "feat_config": feat_cfg},
           "gates": {"auc_point": 0.90, "auc_ci_lower": 0.90, "ba": 0.85,
                     "recall": 0.80, "twin_fa_max": 0.15, "min_per_class": 20},
           "cells": {}}

    # ---- posterior confirmatory ----
    for cell in ("atilde", "utilde"):
        feat_name = feat_cfg[cell]
        r1_per, _ = posterior_values(a.r1_extract, a.r1_panel, cell, feat_name)
        fit_pos = [v for s in r1_per for v in r1_per[s][0]]
        fit_neg = [v for s in r1_per for v in r1_per[s][1]]
        t = F.best_threshold(fit_pos, fit_neg)
        ev_per, ev_counts = posterior_values(a.eval_extract, a.eval_panel, cell, feat_name)
        res = speaker_bootstrap(ev_per, t)
        res.update({"feature": feat_name, "threshold_fit_on_all_R1": t,
                    "fit_pos": len(fit_pos), "fit_neg": len(fit_neg),
                    "coverage": ev_counts})
        res["quotable"] = quotable(res)
        cov = ev_counts["pos_read"] + ev_counts["neg_read"]
        sel = ev_counts["pos_selected"] + ev_counts["neg_selected"]
        res["coverage"]["read_fraction_of_selected"] = (cov / sel) if sel else None
        out["cells"].setdefault(cell, {})["posterior"] = res

    # ---- probe confirmatory (fit on all R1, score R1 for threshold, read eval) ----
    r1_meta, r1_span, r1_win, layers = PF.load(a.r1_prefix)
    ev_meta, ev_span, ev_win, ev_layers = PF.load(a.eval_prefix)
    assert layers == ev_layers
    li = {L: i for i, L in enumerate(layers)}
    r1_pools = {"span": r1_span, "win": r1_win}
    ev_pools = {"span": ev_span, "win": ev_win}
    for cell in ("atilde", "utilde"):
        pos_tok, neg_tok = PF.CELLS[cell]
        entries = {"frozen": probe_cfg[cell],
                   "primary_span_L12_rel0.1": {"pooling": "span", "layer": 12, "rel": 0.1}}
        for tag, cfg in entries.items():
            pool, L, rel = cfg["pooling"], int(cfg["layer"]), float(cfg["rel"])
            Xr = r1_pools[pool][:, li[L], :]
            r1_pos = np.array([str(m["sym"]).replace("ː", "") == pos_tok for m in r1_meta])
            r1_neg = np.array([str(m["sym"]).replace("ː", "") == neg_tok for m in r1_meta])
            fit = PF.fit_lda(Xr[r1_pos], Xr[r1_neg], rel)
            sp = PF.score(Xr[r1_pos], fit)
            sn = PF.score(Xr[r1_neg], fit)
            t = PF.best_threshold(list(sp), list(sn))
            Xe = ev_pools[pool][:, li[L], :]
            ev_syms = [str(m["sym"]).replace("ː", "") for m in ev_meta]
            ev_scores = PF.score(Xe, fit)
            per = {}
            npos = nneg = 0
            for m, s, v in zip(ev_meta, ev_syms, ev_scores):
                if s == pos_tok:
                    cls = 0
                    npos += 1
                elif s == neg_tok:
                    cls = 1
                    nneg += 1
                else:
                    continue
                per.setdefault(str(m["speaker"]), ([], []))
                per[str(m["speaker"])][cls].append(float(v))
            res = speaker_bootstrap(per, t)
            res.update({"pooling": pool, "layer": L, "rel": rel,
                        "threshold_fit_on_all_R1": float(t),
                        "n_eval_tokens_pooled": {"pos": npos, "neg": nneg}})
            res["quotable"] = quotable(res)
            out["cells"][cell][f"probe_{tag}"] = res

    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

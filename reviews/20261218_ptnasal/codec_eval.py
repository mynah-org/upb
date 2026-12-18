#!/usr/bin/env python3
"""Codec-tier evaluation for the PT nasal legs (pure scoring; no model pass).

Protocol (FR codec-ceiling mould, stated before codec scoring): thresholds
and probes are fitted ONLY on real R1 speech (as in confirmatory.py); the
codec-tier readout applies them unchanged to Mimi-roundtripped EVAL real
speech (same 14 fresh speakers as the real confirmatory set). Per leg:
speaker-cluster bootstrap over eval speakers; codec PASS iff AUC drop vs the
real-eval AUC (from --real-conf) <= 0.05 AND codec point BA>=0.85,
recall>=0.80, twin FA<=0.15 (the FR compare tolerance 0.05 is stated, not
calibrated -- codec_ceiling.DEFAULT_AUC_TOLERANCE precedent).

Legs: posterior frozen features (atilde f5, utilde f2) + posterior baseline
f0 (descriptive, atilde only, it passed the real tier); probe frozen +
primary. Probe scores need pools; posterior values need the codec extract.

usage: codec_eval.py --out OUT.json --r1-extract E --r1-panel P
       --codec-extract E2 --codec-panel P2 --r1-prefix PRE --codec-prefix PRE2
       --probe-config C.json --feat-config C2.json --real-conf CONF.json
Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirmatory as CF  # noqa: E402
import feat_candidates as F  # noqa: E402
import probe_fit as PF  # noqa: E402

AUC_TOLERANCE = 0.05


def verdict(real_auc, res):
    p = res["point"]
    drop = (real_auc - p["auc"]) if (real_auc is not None and p["auc"] is not None) else None
    ok = (drop is not None and drop <= AUC_TOLERANCE and p["ba"] >= 0.85
          and p["recall"] >= 0.80 and p["twin_false_alarm"] <= 0.15)
    return {"real_eval_auc": real_auc, "codec_auc": p["auc"], "auc_drop": drop,
            "auc_tolerance": AUC_TOLERANCE, "codec_pass": bool(ok)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for nm, req in (("out", True), ("r1-extract", True), ("r1-panel", True),
                    ("codec-extract", True), ("codec-panel", True),
                    ("r1-prefix", True), ("codec-prefix", True),
                    ("probe-config", True), ("feat-config", True), ("real-conf", True)):
        ap.add_argument(f"--{nm}", required=req, type=Path if nm == "out" else str)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    probe_cfg = json.load(open(a.probe_config, encoding="utf-8"))
    feat_cfg = json.load(open(a.feat_config, encoding="utf-8"))
    real_conf = json.load(open(a.real_conf, encoding="utf-8"))

    out = {"schema": "ptnasal-codec-tier/1", "cells": {}}

    # posterior legs (frozen feature + f0 baseline descriptive)
    for cell in ("atilde", "utilde"):
        out["cells"][cell] = {}
        for tag, fn in (("frozen", feat_cfg[cell]), ("f0_baseline", "f0_ovr")):
            if tag == "f0_baseline" and cell == "utilde":
                continue
            r1_per, _ = CF.posterior_values(a.r1_extract, a.r1_panel, cell, fn)
            fp = [v for s in r1_per for v in r1_per[s][0]]
            fnn = [v for s in r1_per for v in r1_per[s][1]]
            t = F.best_threshold(fp, fnn)
            cd_per, counts = CF.posterior_values(a.codec_extract, a.codec_panel, cell, fn)
            res = CF.speaker_bootstrap(cd_per, t)
            if cell == "atilde" and tag == "frozen":
                real_auc = real_conf["cells"][cell]["posterior"]["point"]["auc"]
            elif cell == "atilde":
                real_auc = None  # f0 real-eval AUC lives in diag_eval.json; caller-supplied below
            else:
                real_auc = real_conf["cells"][cell]["posterior"]["point"]["auc"]
            res.update({"feature": fn, "threshold_fit_on_R1_real": t, "coverage": counts,
                        "verdict_vs_real": verdict(real_auc, res)})
            out["cells"][cell][f"posterior_{tag}"] = res

    # probe legs
    r1_meta, r1_span, r1_win, layers = PF.load(a.r1_prefix)
    cd_meta, cd_span, cd_win, cd_layers = PF.load(a.codec_prefix)
    li = {L: i for i, L in enumerate(layers)}
    r1_pools = {"span": r1_span, "win": r1_win}
    cd_pools = {"span": cd_span, "win": cd_win}
    for cell in ("atilde", "utilde"):
        pos_tok, neg_tok = PF.CELLS[cell]
        for tag, cfg in (("frozen", probe_cfg[cell]),
                         ("primary", {"pooling": "span", "layer": 12, "rel": 0.1})):
            pool, L, rel = cfg["pooling"], int(cfg["layer"]), float(cfg["rel"])
            Xr = r1_pools[pool][:, li[L], :]
            rp = np.array([str(m["sym"]).replace("ː", "") == pos_tok for m in r1_meta])
            rn = np.array([str(m["sym"]).replace("ː", "") == neg_tok for m in r1_meta])
            fit = PF.fit_lda(Xr[rp], Xr[rn], rel)
            t = PF.best_threshold(list(PF.score(Xr[rp], fit)), list(PF.score(Xr[rn], fit)))
            scores = PF.score(cd_pools[pool][:, li[L], :], fit)
            per = {}
            npos = nneg = 0
            for m, v in zip(cd_meta, scores):
                s = str(m["sym"]).replace("ː", "")
                if s == pos_tok:
                    cls, npos = 0, npos + 1
                elif s == neg_tok:
                    cls, nneg = 1, nneg + 1
                else:
                    continue
                per.setdefault(str(m["speaker"]), ([], []))
                per[str(m["speaker"])][cls].append(float(v))
            res = CF.speaker_bootstrap(per, float(t))
            leg = "probe_frozen" if tag == "frozen" else "probe_primary_span_L12_rel0.1"
            real_auc = real_conf["cells"][cell][leg]["point"]["auc"]
            res.update({"pooling": pool, "layer": L, "rel": rel,
                        "threshold_fit_on_R1_real": float(t),
                        "n_codec_tokens_pooled": {"pos": npos, "neg": nneg},
                        "verdict_vs_real": verdict(real_auc, res)})
            out["cells"][cell][leg] = res

    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

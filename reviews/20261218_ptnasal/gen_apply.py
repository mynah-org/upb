#!/usr/bin/env python3
"""Apply FROZEN PT nasal instruments (fit on all R1 speakers) to generation
token pools/extracts from pt_hidden_export.py. Pure numpy/json, no model pass.

Per cell reports, on generation positive-class tokens (frontend-expected
nasal vowel at the aligned position): probe-positive rate (marking leg),
posterior-feature-positive rate (identity-ish leg: frozen posterior feature
f5/f2 at its R1-fitted threshold), and joint rate (both). On generation
negative-class tokens (expected oral twin): probe FA, posterior FA, joint FA.
CONDITION: only meaningful if the confirmatory real-speech evaluation
(confirmatory.py on eval readers) passed the quotable gate for that leg;
this script itself does not check that -- the report author must not quote
rates for a leg that did not pass.

usage: gen_apply.py --out OUT.json --r1-prefix PRE --r1-extract E --r1-panel P
       --gen-prefix PRE2 --gen-extract E2 --arm NAME
       --probe-config C.json --feat-config C2.json
Refuses to overwrite OUT. Gen extract rows carry speaker=prompt speaker from
the gen panel (eval-manifest speaker), used only for token grouping.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirmatory as CF  # noqa: E402  (posterior_values, speaker_bootstrap unused here)
import feat_candidates as F  # noqa: E402
import probe_fit as PF  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--r1-prefix", required=True)
    ap.add_argument("--r1-extract", required=True)
    ap.add_argument("--r1-panel", required=True)
    ap.add_argument("--gen-prefix", required=True)
    ap.add_argument("--gen-extract", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--probe-config", required=True)
    ap.add_argument("--feat-config", required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    probe_cfg = json.load(open(a.probe_config, encoding="utf-8"))
    feat_cfg = json.load(open(a.feat_config, encoding="utf-8"))

    r1_meta, r1_span, r1_win, layers = PF.load(a.r1_prefix)
    g_meta, g_span, g_win, g_layers = PF.load(a.gen_prefix)
    assert layers == g_layers
    li = {L: i for i, L in enumerate(layers)}
    r1_pools = {"span": r1_span, "win": r1_win}
    g_pools = {"span": g_span, "win": g_win}

    # posterior thresholds + per-token values keyed by (filename, j)
    def post_values(extract, panel, cell, feat_name):
        spk = {}
        if panel:
            for line in open(panel, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    spk[str(r["filename"])] = str(r.get("speaker"))
        pos_tok, neg_tok = F.CELLS[cell]
        vals = {}
        spill = []
        for line in open(extract, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            sym = str(r.get("sym", "")).replace("ː", "")
            if sym not in (pos_tok, neg_tok):
                continue
            fv = F.features(r, cell)
            v = None if fv is None else fv[feat_name]
            vals[(str(r.get("filename")), int(r.get("j")))] = v
            if v is not None:
                spill.append((sym, v))
        return vals, spill

    out = {"schema": "ptnasal-gen-apply/1", "arm": a.arm, "cells": {}}
    for cell in ("atilde", "utilde"):
        pos_tok, neg_tok = PF.CELLS[cell]
        # --- probe leg (frozen + primary) ---
        legs = {}
        for tag, cfg in (("frozen", probe_cfg[cell]),
                         ("primary", {"pooling": "span", "layer": 12, "rel": 0.1})):
            pool, L, rel = cfg["pooling"], int(cfg["layer"]), float(cfg["rel"])
            Xr = r1_pools[pool][:, li[L], :]
            rp = np.array([str(m["sym"]).replace("ː", "") == pos_tok for m in r1_meta])
            rn = np.array([str(m["sym"]).replace("ː", "") == neg_tok for m in r1_meta])
            fit = PF.fit_lda(Xr[rp], Xr[rn], rel)
            t = PF.best_threshold(list(PF.score(Xr[rp], fit)), list(PF.score(Xr[rn], fit)))
            gs = PF.score(g_pools[pool][:, li[L], :], fit)
            legs[tag] = {"threshold": float(t), "pooling": pool, "layer": L, "rel": rel,
                         "scores_by_key": {(str(m["filename"]), int(m["j"])): float(gs[i])
                                           for i, m in enumerate(g_meta)}}
        # --- posterior leg (frozen feature) ---
        feat_name = feat_cfg[cell]
        _, r1_spill = post_values(a.r1_extract, a.r1_panel, cell, feat_name)
        fp = [v for s, v in r1_spill if s == pos_tok]
        fn_ = [v for s, v in r1_spill if s == neg_tok]
        post_t = F.best_threshold(fp, fn_)
        g_post, _ = post_values(a.gen_extract, None, cell, feat_name)

        # --- aggregate over gen tokens (meta defines pooled/located tokens) ---
        agg = {}
        for cls_name, tok in (("pos", pos_tok), ("neg", neg_tok)):
            toks = [m for m in g_meta if str(m["sym"]).replace("ː", "") == tok]
            rec = {"n_pooled": len(toks)}
            for tag in legs:
                key = lambda m: (str(m["filename"]), int(m["j"]))  # noqa: E731
                vals = [legs[tag]["scores_by_key"].get(key(m)) for m in toks]
                vals = [v for v in vals if v is not None]
                rec[f"probe_{tag}_positive_rate"] = (
                    sum(v >= legs[tag]["threshold"] for v in vals) / len(vals) if vals else None)
                rec[f"probe_{tag}_n_scored"] = len(vals)
            pvals = [g_post.get((str(m["filename"]), int(m["j"]))) for m in toks]
            pvals_read = [v for v in pvals if v is not None]
            rec["posterior_positive_rate"] = (
                sum(v >= post_t for v in pvals_read) / len(pvals_read) if pvals_read else None)
            rec["posterior_n_read"] = len(pvals_read)
            # joint: posterior read AND probe(frozen) positive
            joint_num = joint_den = 0
            for m, pv in zip(toks, pvals):
                if pv is None:
                    continue
                sv = legs["frozen"]["scores_by_key"].get((str(m["filename"]), int(m["j"])))
                if sv is None:
                    continue
                joint_den += 1
                if pv >= post_t and sv >= legs["frozen"]["threshold"]:
                    joint_num += 1
            rec["joint_positive_rate"] = (joint_num / joint_den) if joint_den else None
            rec["joint_n"] = joint_den
            agg[cls_name] = rec
        out["cells"][cell] = {
            "posterior_feature": feat_name, "posterior_threshold_fit_on_R1": post_t,
            "probe_frozen": {k: legs["frozen"][k] for k in ("pooling", "layer", "rel", "threshold")},
            "probe_primary": {k: legs["primary"][k] for k in ("pooling", "layer", "rel", "threshold")},
            "pos_expected_nasal_tokens": agg["pos"],
            "neg_expected_oral_tokens": agg["neg"],
        }
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

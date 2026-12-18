#!/usr/bin/env python3
"""Descriptive diagnostics on the eval-reader confirmatory set (no selection
consequences; thresholds always fit on all R1 speakers):

1. ALL posterior candidate features (feat_candidates f0..f8) per cell on eval:
   point AUC/recall/FA/BA with speaker-cluster bootstrap CIs (eval speakers).
2. Probe (frozen + primary) recall/FA split by nasal-adjacency context of the
   token (next_is_nasal_cons / nasal_adjacent_word from the export meta):
   the coda-context guard -- does the marking probe fire on oral vowels that
   merely precede a nasal consonant?
3. Speaker-disjointness check R1 vs eval speaker sets.

usage: diag_eval.py --out OUT.json --r1-extract E --r1-panel P
       --eval-extract E2 --eval-panel P2 --r1-prefix PRE --eval-prefix PRE2
       --probe-config C.json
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("out", "r1-extract", "r1-panel", "eval-extract", "eval-panel",
                 "r1-prefix", "eval-prefix", "probe-config"):
        ap.add_argument(f"--{name}", required=True)
    a = ap.parse_args(argv)
    out_path = Path(a.out)
    if out_path.exists():
        print(f"{out_path} exists: refusing to overwrite", file=sys.stderr)
        return 6
    probe_cfg = json.load(open(a.probe_config, encoding="utf-8"))

    def speakers(panel):
        s = set()
        for line in open(panel, encoding="utf-8"):
            if line.strip():
                s.add(str(json.loads(line).get("speaker")))
        return s

    r1_spk, ev_spk = speakers(a.r1_panel), speakers(a.eval_panel)
    out = {"schema": "ptnasal-eval-diag/1",
           "speaker_disjoint": {"r1_speakers": len(r1_spk), "eval_speakers": len(ev_spk),
                                "intersection": sorted(r1_spk & ev_spk)},
           "cells": {}}

    # 1. all posterior features on eval (fit threshold on all R1)
    feat_names = ["f0_ovr", "f1_diph_ovr", "f2_nascons_ovr", "f3_diph_nascons_ovr",
                  "f4_pair_twin", "f5_diph_pair_twin", "f6_ovr_nonasconsrival",
                  "f7_diph_nascons_pair", "f8_sum_ovr"]
    for cell in ("atilde", "utilde"):
        out["cells"][cell] = {"posterior_all_features_on_eval": {}}
        for fn in feat_names:
            r1_per, _ = CF.posterior_values(a.r1_extract, a.r1_panel, cell, fn)
            fp = [v for s in r1_per for v in r1_per[s][0]]
            fnn = [v for s in r1_per for v in r1_per[s][1]]
            t = F.best_threshold(fp, fnn)
            ev_per, counts = CF.posterior_values(a.eval_extract, a.eval_panel, cell, fn)
            res = CF.speaker_bootstrap(ev_per, t)
            out["cells"][cell]["posterior_all_features_on_eval"][fn] = {
                "threshold_fit_on_all_R1": t, "point": res["point"], "ci95": res["ci95"],
                "quotable": CF.quotable(res), "coverage": counts}

    # 2. probe context strata on eval
    r1_meta, r1_span, r1_win, layers = PF.load(a.r1_prefix)
    ev_meta, ev_span, ev_win, ev_layers = PF.load(a.eval_prefix)
    li = {L: i for i, L in enumerate(layers)}
    r1_pools = {"span": r1_span, "win": r1_win}
    ev_pools = {"span": ev_span, "win": ev_win}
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
            ev_scores = PF.score(ev_pools[pool][:, li[L], :], fit)
            strata = {}
            for stratum, key in (("next_is_nasal_cons", "next_is_nasal_cons"),
                                 ("not_next_is_nasal_cons", None),
                                 ("nasal_adjacent_word", "nasal_adjacent_word")):
                rec = {}
                for cls_name, tok in (("pos", pos_tok), ("neg", neg_tok)):
                    vals = []
                    for m, v in zip(ev_meta, ev_scores):
                        if str(m["sym"]).replace("ː", "") != tok:
                            continue
                        if key is None:
                            if m.get("next_is_nasal_cons"):
                                continue
                        elif not m.get(key):
                            continue
                        vals.append(float(v))
                    rec[cls_name] = {"n": len(vals),
                                     "positive_rate": (sum(x >= t for x in vals) / len(vals)
                                                       if vals else None)}
                strata[stratum] = rec
            out["cells"][cell][f"probe_{tag}_context_strata"] = {
                "threshold_fit_on_all_R1": float(t), "strata": strata}

    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out_path)
    for cell, v in out["cells"].items():
        print(f"== {cell} posterior-on-eval ==")
        for fn, r in v["posterior_all_features_on_eval"].items():
            p, ci = r["point"], r["ci95"]
            print(f"  {fn:24s} AUC={p['auc']:.4f} [{ci['auc'][0]:.3f},{ci['auc'][1]:.3f}] "
                  f"BA={p['ba']:.3f} rec={p['recall']:.3f} FA={p['twin_false_alarm']:.3f} quot={r['quotable']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

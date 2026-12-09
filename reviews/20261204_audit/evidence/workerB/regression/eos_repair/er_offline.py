#!/usr/bin/env python3
"""Arm R offline replay (PREREG_20261204.md §3): first threshold crossing of three heads on the regime-matched
trajectories of the B11 lora4000-adapted backbone (er_dump.py), relative to the audio-labelled content end.
usage: er_offline.py DUMP/eos HEAD_ORIG.pt HEAD_TAE2.pt HEAD_R.pt OUT.json
early = first crossing > 0.1 s before the content end; late = > 0.6 s after it or never; spike = first crossing at
decoder step <= 2. Groups: Tamil vs non-Tamil, content end <= 8 s vs > 8 s, fit / eval split.
MECHANISM (TAE2 vs orig, non-Tamil items, all splits; TAE2 never saw these trajectories):
  REGIME_MISMATCH_SUPPORTED  early(TAE2) - early(orig) >= .10 overall AND >= .10 on items ending <= 8 s
  LENGTH_EXTRAPOLATION       increase >= .10 on items ending > 8 s and < .05 on items ending <= 8 s
  NOT_REPRODUCED             increase < .05 overall (the free-running damage is not visible offline)
  MIXED                      otherwise
SCREEN for the R head (eval split only): n(non-Tamil eval) >= 20 AND early(R) <= early(orig) + .03 on non-Tamil AND on
  Tamil AND late(R) <= late(orig) on all eval items -> COMPLETE (free-running evaluation runs), else SCREEN_FAILED."""
import json, sys, collections
from pathlib import Path
import numpy as np, torch
src = Path(sys.argv[1]); H = {n: torch.load(p, weights_only=False) for n, p in zip(("orig", "tae2", "r"), sys.argv[2:5])}; out = sys.argv[5]
H = {n: (torch.as_tensor(h["weight"]).float().reshape(-1).numpy(), float(torch.as_tensor(h["bias"]).reshape(-1)[0])) for n, h in H.items()}
R = [json.loads(l) for f in sorted(src.glob("index_*.jsonl")) for l in open(f)]
FPS, THR = 12.5, -1.0
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    if not r["ok"]:
        continue
    z = np.load(src / "dump" / f"{r['regime']}_{r['system']}" / r["language"] / f"{r['id']}.v.npz")["zc"]
    grp = "ta" if r["language"] == "ta" else "non_ta"; ln = "end_le8s" if r["end_min"] <= 8.0 else "end_gt8s"
    for hn, (w, b) in H.items():
        lg = z @ w + b; t = next((k for k, v in enumerate(lg) if v > THR), None)
        d = None if t is None else t / FPS - r["end_min"]
        rec = {"early": d is not None and d < -0.1, "late": d is None or d > 0.6, "spike": t is not None and t <= 2}
        for key in ((r["split"], grp, "all"), (r["split"], grp, ln), ("all", grp, "all"), ("all", grp, ln), (r["split"], "all", "all")):
            cells["|".join(key)][hn].append(rec)
rep = {k: {hn: {"n": len(v), **{m: round(sum(x[m] for x in v) / len(v), 4) for m in ("early", "late", "spike")}} for hn, v in d.items()} for k, d in sorted(cells.items())}
for k, d in rep.items():
    print(k.ljust(26), "  ".join(f"{hn}: n {a['n']} early {a['early']:.3f} late {a['late']:.3f} spike {a['spike']:.3f}" for hn, a in d.items()))
g = lambda k, hn, m: rep.get(k, {}).get(hn, {}).get(m)
inc = lambda k: (g(k, "tae2", "early") or 0) - (g(k, "orig", "early") or 0)
a, s, l = inc("all|non_ta|all"), inc("all|non_ta|end_le8s"), inc("all|non_ta|end_gt8s")
mech = ("REGIME_MISMATCH_SUPPORTED" if a >= .10 and s >= .10 else "LENGTH_EXTRAPOLATION" if l >= .10 and s < .05
        else "NOT_REPRODUCED" if a < .05 else "MIXED")
ne = g("eval|non_ta|all", "r", "n") or 0
ok = (ne >= 20 and g("eval|non_ta|all", "r", "early") <= g("eval|non_ta|all", "orig", "early") + .03
      and (g("eval|ta|all", "r", "early") or 0) <= (g("eval|ta|all", "orig", "early") or 0) + .03
      and g("eval|all|all", "r", "late") <= g("eval|all|all", "orig", "late"))
res = {"mechanism": mech, "tae2_minus_orig_early_non_ta": {"all": round(a, 4), "end_le8s": round(s, 4), "end_gt8s": round(l, 4)},
       "screen": "COMPLETE" if ok else "SCREEN_FAILED", "n_eval_non_ta": ne, "cells": rep, "rule": __doc__}
json.dump(res, open(out, "w"), indent=1)
print("MECHANISM", mech, res["tae2_minus_orig_early_non_ta"]); print("SCREEN", res["screen"])

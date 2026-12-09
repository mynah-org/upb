#!/usr/bin/env python3
"""Dev-cell power / precision (CPU; coordinator item 3; hold split untouched). For each dev cell of the frozen readouts
(candidate vs single specialist, paired item-cluster bootstrap 95 % CI of delta d), the bootstrap standard error is
estimated as SE = (upper - lower) / 3.92; minimum detectable effect (two-sided alpha .05, power .80) MDE = 2.80 * SE;
non-inferiority interval width = upper - lower; power to show lower 95 >= -.10 when the true difference is 0:
Phi(.10 / SE - 1.96); the n at which that power reaches .80 is n_obs * (2.80 * SE / .10)^2 (units scale as 1 / SE^2).
usage: wk_power.py OUT_PREFIX READOUT_DIR:ARM ..."""
import json, math, sys
from pathlib import Path
outp = sys.argv[1]; rows = []
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
for spec in sys.argv[2:]:
    d, arm = spec.split(":"); c = json.load(open(Path(d) / "cand" / arm / "CMERGE.json"))
    for cell, v in c["cells"].items():
        s = v.get("vs_single")
        r = {"readout": Path(d).name, "arm": arm, "cell": cell, "units_marked": v["units_marked"], "units_plain": v["units_plain"], "verdict": v["verdict"]}
        if s:
            lo, hi = s["delta_d_ci95"]; se = (hi - lo) / 3.92
            r.update(delta_d=s["delta_d"], ci95=[lo, hi], ni_interval_width=round(hi - lo, 3), se=round(se, 4), mde80=round(2.80 * se, 3),
                     power_ni_at_true0=round(Phi(.10 / se - 1.96), 3) if se > 0 else None,
                     units_for_power80=int(math.ceil(min(v["units_marked"], v["units_plain"]) * (2.80 * se / .10) ** 2)) if se > 0 else None)
        rows.append(r)
json.dump({"rule": __doc__.split("usage")[0].strip(), "cells": rows}, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
L = ["# Dev-cell power / precision (CPU; hold untouched)", "", __doc__.split("usage")[0].strip(), "",
     "| readout | arm | cell | units m/p | delta d [95 %] | NI width | SE | MDE80 | P(show NI) at true 0 | units for P=.8 |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if "se" in r:
        L.append(f"| {r['readout']} | {r['arm']} | {r['cell']} | {r['units_marked']}/{r['units_plain']} | {r['delta_d']:+.3f} {r['ci95']} | {r['ni_interval_width']} | {r['se']} | {r['mde80']} | {r['power_ni_at_true0']} | {r['units_for_power80']} |")
    else:
        L.append(f"| {r['readout']} | {r['arm']} | {r['cell']} | {r['units_marked']}/{r['units_plain']} | not evaluable | | | | | |")
open(outp + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

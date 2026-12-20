#!/usr/bin/env python3
"""Q3-2: variance decomposition of PV caps across items and generation seeds.

usage: caps_variance_decomp.py NC1_ROOT ARM_TOKEN SUFFIX
Reads recognition.json for PV500 (s11/s29), PV47 (s47), PV47S{53,59,61,67,71}
panels (valid languages only, seed-matched contract as caps8_count.py).
Per (item, seed) hit_max_frames -> item rates, seed rates, and a two-way
split: Var = item-effect + seed-effect + residual (method of moments on the
balanced item x seed grid; missing cells reported, not imputed).
CPU only; fail-closed on missing files.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

nc1 = Path(sys.argv[1])
token, suffix = sys.argv[2], sys.argv[3]
panels = [(f"{token}PV500{suffix}", "PV500"), (f"{token}PV47{suffix}", "PV47")] + [
    (f"{token}PV47S{s}{suffix}", f"PV47S{s}") for s in (53, 59, 61, 67, 71)]

cell = {}  # (filename, seed) -> hit
for dirname, _tag in panels:
    path = nc1 / f"{dirname}/{dirname}_preserve/recognition.json"
    d = json.load(open(path))
    vl = {l for l, v in (d.get("valid_languages") or {}).items() if v}
    for i in d["items"]:
        if i["language"] in vl:
            cell[(i["filename"], str(i.get("seed")))] = bool(i.get("hit_max_frames"))

items = sorted({f for f, _s in cell})
seeds = sorted({s for _f, s in cell}, key=lambda x: int(x))
n_item, n_seed = len(items), len(seeds)
present = {(f, s) for f in items for s in seeds if (f, s) in cell}
print(f"items={n_item} seeds={n_seed} cells_present={len(present)}/{n_item*n_seed}")

def rate(pred):
    vals = [v for (f, s), v in cell.items() if pred(f, s)]
    return sum(vals) / len(vals) if vals else None

grand = rate(lambda f, s: True)
item_rate = {f: rate(lambda ff, s, f=f: ff == f) for f in items}
seed_rate = {s: rate(lambda f, ss, s=s: ss == s) for s in seeds}

# Method-of-moments two-way split on the (mostly balanced) grid.
import statistics as st
item_means = [item_rate[f] for f in items if item_rate[f] is not None]
seed_means = [seed_rate[s] for s in seeds if seed_rate[s] is not None]
var_item_means = st.pvariance(item_means) if len(item_means) > 1 else 0.0
var_seed_means = st.pvariance(seed_means) if len(seed_means) > 1 else 0.0
resid = []
for (f, s), v in cell.items():
    if item_rate[f] is not None and seed_rate[s] is not None:
        resid.append(v - item_rate[f] - seed_rate[s] + grand)
var_resid = st.pvariance(resid) if len(resid) > 1 else 0.0
# Expected sampling contribution to var(item_means) from Bernoulli noise:
bern = grand * (1 - grand) / max(n_seed, 1) if grand is not None else 0.0
print(f"grand_rate={grand:.4f} pooled={sum(cell.values())}/{len(cell)}")
print(f"seed_rates: { {s: round(seed_rate[s],3) for s in seeds} }")
print(f"var_item_means={var_item_means:.5f} (bernoulli sampling expect ~{bern:.5f}) "
      f"-> item_effect_var~{max(var_item_means-bern,0):.5f}")
print(f"var_seed_means={var_seed_means:.5f} (bernoulli expect ~{(grand*(1-grand)/max(n_item,1)) if grand is not None else 0:.5f}) "
      f"-> seed_effect_var~{max(var_seed_means-(grand*(1-grand)/max(n_item,1) if grand is not None else 0),0):.5f}")
print(f"var_residual={var_resid:.5f}")
always = sum(1 for f in items if item_rate[f] == 1.0)
never = sum(1 for f in items if item_rate[f] == 0.0)
print(f"items_always_cap={always} items_never_cap={never} items_mixed={n_item-always-never}")

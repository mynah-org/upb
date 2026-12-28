#!/usr/bin/env python3
"""Paired pilot readout: C0/C2/D3 battery json (analyze_battery output) -> verdict vs PILOT_M0_PREREG.

usage: pilot_readout.py BATTERY.json [SEED]   (pure python, no torch)
Endpoints (paired by (filename, seed), percentile bootstrap 95% CI over items):
  primary: trail_s > 2s rate diff (D3-C0, D3-C2), cap-trace rate diff.
  guardrail proxy: dur_ratio < 0.6 rate diff (labelled proxy, not ASR-verified).
Decision per prereg: D3 credited only if primary CI excludes 0 vs C0 AND
D3 <= C2 on the same endpoint; guardrail breach (>+2pp proxy, CI>0) rejects.
"""
import json, random, statistics, sys
from collections import defaultdict

data = json.load(open(sys.argv[1]))
arms = data["arms"]
print("arms:", {k: v.get("n_rows", "?") for k, v in arms.items()})

def keyed(arm):
    rows = arms[arm].get("rows") or []
    return {(r["filename"], r["seed"]): r for r in rows if r.get("trail_s") is not None}

def rate_diff(a, b, pred):
    keys = sorted(set(a) & set(b), key=lambda k: (str(k[0]), str(k[1])))
    d = [pred(b[k]) - pred(a[k]) for k in keys]  # b - a per item
    if not d:
        return None
    point = statistics.mean(d)
    rng = random.Random(20261228)
    boots = []
    for _ in range(4000):
        boots.append(statistics.mean(d[rng.randrange(len(d))] for _ in range(len(d))))
    boots.sort()
    return {"n_paired": len(d), "diff": point,
            "ci95": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]}

K = {name: keyed(name) for name in arms}
for other in ("C0", "C2"):
    if other not in K or "D3" not in K:
        continue
    print(f"\nD3 - {other}:")
    for label, pred in (("trail>2s", lambda r: 1.0 if r["trail_s"] > 2 else 0.0),
                        ("trail>5s", lambda r: 1.0 if r["trail_s"] > 5 else 0.0),
                        ("capped", lambda r: 1.0 if r.get("capped_trace") else 0.0),
                        ("dur_ratio<0.6 (proxy)", lambda r: 1.0 if (r.get("dur_ratio") or 9) < 0.6 else 0.0)):
        res = rate_diff(K[other], K["D3"], pred)
        if res:
            print(f"  {label:22s} diff={res['diff']:+.4f}  CI95=[{res['ci95'][0]:+.4f},{res['ci95'][1]:+.4f}]  n={res['n_paired']}")
    # median trail per arm on common keys
    common = set(K[other]) & set(K["D3"])
    for name in (other, "D3"):
        xs = sorted(K[name][k]["trail_s"] for k in common)
        print(f"  {name} trail median={statistics.median(xs):.2f}s p90={xs[int(0.9*len(xs))]:.2f}s (common n={len(xs)})")

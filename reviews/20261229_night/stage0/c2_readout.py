#!/usr/bin/env python3
"""C2 shootout readout: paired A1-A0 endpoints vs SHOOTOUT_PREREG kill criteria.
usage: c2_readout.py BATTERY.json [TELEM_A0.jsonl TELEM_A1.jsonl]
Endpoints (paired by (filename, seed), item bootstrap 95% CI):
  primary: trail>2s diff (kill if CI includes 0), capped diff.
  guardrail: dur_ratio<0.6 proxy diff.
  flow degradation (kill iii): mean logged flow loss A1 vs A0 over steps>50
  (telemetry files optional; reported as UNMEASURED when absent).
"""
import json, random, statistics, sys

data = json.load(open(sys.argv[1]))
arms = data["arms"]
print("arms:", {k: v.get("n_rows", "?") for k, v in arms.items()})

def keyed(arm):
    return {(r["filename"], r["seed"]): r for r in arms[arm].get("rows") or [] if r.get("trail_s") is not None}

def rate_diff(a, b, pred):
    keys = sorted(set(a) & set(b), key=lambda k: (str(k[0]), str(k[1])))
    d = [pred(b[k]) - pred(a[k]) for k in keys]
    if not d: return None
    rng = random.Random(20261229)
    boots = sorted(statistics.mean(d[rng.randrange(len(d))] for _ in range(len(d))) for _ in range(4000))
    return {"n_paired": len(d), "diff": statistics.mean(d),
            "ci95": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]}

K = {name: keyed(name) for name in arms}
A0, A1 = K["A0"], K["A1"]
print("\nA1 - A0 (negative = improvement):")
kill_primary = kill_caps = False
for label, pred in (("trail>2s", lambda r: 1.0 if r["trail_s"] > 2 else 0.0),
                    ("trail>5s", lambda r: 1.0 if r["trail_s"] > 5 else 0.0),
                    ("capped", lambda r: 1.0 if r.get("capped_trace") else 0.0),
                    ("dur_ratio<0.6 (proxy)", lambda r: 1.0 if (r.get("dur_ratio") or 9) < 0.6 else 0.0)):
    res = rate_diff(A0, A1, pred)
    if res:
        print(f"  {label:22s} diff={res['diff']:+.4f}  CI95=[{res['ci95'][0]:+.4f},{res['ci95'][1]:+.4f}]  n={res['n_paired']}")
        if label == "trail>2s" and res["ci95"][0] <= 0 <= res["ci95"][1]: kill_primary = True
        if label == "capped" and res["diff"] > 0: kill_caps = True
common = set(A0) & set(A1)
for name in ("A0", "A1"):
    xs = sorted(K[name][k]["trail_s"] for k in common)
    print(f"  {name} trail median={statistics.median(xs):.2f}s p90={xs[int(0.9*len(xs))]:.2f}s cap_rate={statistics.mean(1.0 if K[name][k].get('capped_trace') else 0.0 for k in common):.4f} (common n={len(xs)})")
if len(sys.argv) > 3:
    def flowmean(path):
        vals = [json.loads(l)["flow"] for l in open(path) if l.strip()]
        rows = [json.loads(l) for l in open(path) if l.strip()]
        v = [r["flow"] for r in rows if r.get("step", 0) > 50]
        return statistics.mean(v) if v else None
    f0, f1 = flowmean(sys.argv[2]), flowmean(sys.argv[3])
    if f0 and f1:
        rel = (f1 - f0) / f0
        print(f"\nflow loss (steps>50): A0={f0:.4f} A1={f1:.4f} rel={rel:+.3%}")
        print("kill(iii) flow degradation >2%:", "FIRED" if rel > 0.02 else "not fired")
    else:
        print("\nflow comparison UNMEASURED (no step>50 rows)")
else:
    print("\nflow comparison UNMEASURED (telemetry not passed)")
print("\nkill(ii) primary CI includes 0:", kill_primary, "| caps worsened:", kill_caps)
print("kill(i) free-running progress AUC: UNMEASURED in this readout (separate capture run required)")

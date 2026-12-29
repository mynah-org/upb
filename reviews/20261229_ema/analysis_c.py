#!/usr/bin/env python3
"""Mac-only reanalysis of paired RAW/EMA evidence (Analysis C, 2026-12-29).

Pure stdlib. Reads ONLY committed artifacts in this checkout:
  reviews/20261229_night/stage0/battery_v2.json   (D3A3000 raw+EMA, D3b-R1 EMA)
  reviews/20261229_night/stage0/battery_v1.json   (same rows, 2-arm cut)
  reviews/20261229_night/stage0/pilot_battery.json (C0/C2/D3, EMA-only)
  reviews/20261229_night/stage0/c2_battery.json    (A0/A1, EMA-only)
  reviews/20261229_night/stage0/spec_battery*.json (checkpoint/weights identity)
Plus §14.1 discordant counts transcribed from docs/SUPERVISED_TRACK.md
(formal reading) — p-values recomputed exactly here.

Primary question: on the ONE checkpoint-matched raw-vs-EMA battery pair
(D3A3000 @3000, battery_v2: D3A3Kraw vs D3A3Kema), what is the paired
descriptive difference in trail/cap endpoints? Endpoint pairing is by
(filename, seed); CIs are by filename-cluster bootstrap (94 clusters x
seeds 11+29), mirroring pilot_readout.py/c2_readout.py conventions.
McNemar exact p-values are recomputed from discordant counts.

This script measures association on historical generations. It does NOT
establish that delivery weights caused any difference beyond the matched
pair's own design (same checkpoint/panel/seeds/bundle), and the
D3BARema-vs-raw contrast is reported only to flag its checkpoint confound.

usage: python3 reviews/20261229_ema/analysis_c.py [--json OUT.json]
"""
import json, math, random, statistics, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S0 = ROOT / "reviews/20261229_night/stage0"
RNG_SEED = 20261229
N_BOOT = 20000

def load(p):
    with open(p) as f:
        return json.load(f)

def by_key(arm):
    return {(r["filename"], r["seed"]): r for r in arm["rows"] if r.get("trail_s") is not None}

def exact_mcnemar_p(b, c):
    """Two-sided exact McNemar p from discordant counts b/c (binomial)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)

def paired_endpoint(a_rows, b_rows, fn):
    """a_rows/b_rows: dict key->row. fn(row)->0/1 or float value.
    Returns n, sum_a, sum_b, mean_diff (b-a in fn units), discordants, p."""
    keys = sorted(set(a_rows) & set(b_rows))
    va = [fn(a_rows[k]) for k in keys]
    vb = [fn(b_rows[k]) for k in keys]
    diffs = [y - x for x, y in zip(va, vb)]
    both_bin = all(v in (0, 1) for v in va + vb)
    b_only = sum(1 for x, y in zip(va, vb) if y == 1 and x == 0)  # B-only event
    a_only = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
    return {
        "n": len(keys), "sum_a": sum(va), "sum_b": sum(vb),
        "mean_diff_b_minus_a": (sum(diffs) / len(diffs) if diffs else None),
        "discord_b_only": b_only if both_bin else None,
        "discord_a_only": a_only if both_bin else None,
        "mcnemar_p": exact_mcnemar_p(a_only, b_only) if both_bin else None,
        "diffs": diffs, "keys": keys,
    }

def cluster_boot_ci(a_rows, b_rows, fn, level=0.95):
    """Filename-cluster bootstrap CI for mean paired diff (b-a).
    Resamples filenames with replacement (both seeds ride along)."""
    keys = sorted(set(a_rows) & set(b_rows))
    by_fn = defaultdict(list)
    for k in keys:
        by_fn[k[0]].append(fn(b_rows[k]) - fn(a_rows[k]))
    fns = sorted(by_fn)
    all_d = [d for ds in by_fn.values() for d in ds]
    point = statistics.fmean(all_d) if all_d else None
    rng = random.Random(RNG_SEED)
    boots = []
    for _ in range(N_BOOT):
        tot, cnt = 0.0, 0
        for _ in range(len(fns)):
            ds = by_fn[fns[rng.randrange(len(fns))]]
            tot += sum(ds); cnt += len(ds)
        boots.append(tot / cnt if cnt else 0.0)
    boots.sort()
    lo = boots[int((1 - level) / 2 * N_BOOT)]
    hi = boots[min(N_BOOT - 1, int((1 + level) / 2 * N_BOOT))]
    return point, lo, hi

def seed_sensitivity(arm_rows):
    """Within-arm seed 11 vs 29 noise floor: cap discordance + |log dur| spread."""
    by_fn = defaultdict(dict)
    for r in arm_rows:
        if r.get("seed") is not None:
            by_fn[r["filename"]][r["seed"]] = r
    both = {f: s for f, s in by_fn.items() if len(s) >= 2}
    cap_disc = sum(1 for s in both.values() if len({v["capped_trace"] for v in s.values()}) > 1)
    spreads = []
    for s in both.values():
        ds = [v["duration_s"] for v in s.values() if v.get("duration_s")]
        if len(ds) >= 2 and min(ds) > 0:
            spreads.append(math.log(max(ds) / min(ds)))
    return {"matched_filenames": len(both), "cap_discordant_pairs": cap_disc,
            "median_log_duration_spread": (statistics.median(spreads) if spreads else None)}

ENDPOINTS = [
    ("capped(trace)", lambda r: 1 if r["capped_trace"] else 0),
    ("trail>0.5s", lambda r: 1 if r["trail_s"] > 0.5 else 0),
    ("trail>1s", lambda r: 1 if r["trail_s"] > 1 else 0),
    ("trail>2s", lambda r: 1 if r["trail_s"] > 2 else 0),
    ("trail>5s", lambda r: 1 if r["trail_s"] > 5 else 0),
    ("trail>10s", lambda r: 1 if r["trail_s"] > 10 else 0),
    ("dur_ratio<0.6", lambda r: 1 if (r.get("dur_ratio") or 9) < 0.6 else 0),
    ("trail_s (mean)", lambda r: r["trail_s"]),
    ("log1p(trail_s) (mean)", lambda r: math.log1p(r["trail_s"])),
]

def paired_report(label_a, arm_a, label_b, arm_b, out):
    A, B = by_key(arm_a), by_key(arm_b)
    print(f"\n== PAIRED {label_b} - {label_a} (n keys {len(set(A)&set(B))}) ==")
    rec = {}
    for name, fn in ENDPOINTS:
        r = paired_endpoint(A, B, fn)
        pt, lo, hi = cluster_boot_ci(A, B, fn)
        is_bin = "mean" not in name
        scale = 100 if is_bin else 1
        unit = "pp" if is_bin else ""
        disc = f" disc {r['discord_a_only']}/{r['discord_b_only']} p={r['mcnemar_p']:.4g}" if is_bin else ""
        print(f"  {name:22s} {label_a}={r['sum_a']} {label_b}={r['sum_b']} "
              f"diff={pt*scale:+.3f}{unit} 95%CI [{lo*scale:+.3f},{hi*scale:+.3f}]{disc}")
        rec[name] = {"n": r["n"], "sum_a": r["sum_a"], "sum_b": r["sum_b"],
                     "diff_b_minus_a": pt, "ci_lo": lo, "ci_hi": hi,
                     "discord_a_only": r["discord_a_only"], "discord_b_only": r["discord_b_only"],
                     "mcnemar_p": r["mcnemar_p"]}
    # per-seed trail>2s + caps (descriptive split of the paired key space)
    for seed in (11, 29):
        As = {k: v for k, v in A.items() if k[1] == seed}
        Bs = {k: v for k, v in B.items() if k[1] == seed}
        r2 = paired_endpoint(As, Bs, lambda r: 1 if r["trail_s"] > 2 else 0)
        rc = paired_endpoint(As, Bs, lambda r: 1 if r["capped_trace"] else 0)
        print(f"  seed {seed}: trail>2s {r2['sum_a']}->{r2['sum_b']} (disc {r2['discord_a_only']}/{r2['discord_b_only']}, p={r2['mcnemar_p']:.3g}); "
              f"caps {rc['sum_a']}->{rc['sum_b']} (disc {rc['discord_a_only']}/{rc['discord_b_only']}, p={rc['mcnemar_p']:.3g})")
        rec[f"seed{seed}"] = {"trail2s": {k: r2[k] for k in ("n","sum_a","sum_b","discord_a_only","discord_b_only","mcnemar_p")},
                              "caps": {k: rc[k] for k in ("n","sum_a","sum_b","discord_a_only","discord_b_only","mcnemar_p")}}
    # per-language trail>2s counts (descriptive; n=24/lang, 20 rw)
    langs = sorted({r["language"] for r in arm_a["rows"]})
    rec["by_language"] = {}
    for lang in langs:
        As = {k: v for k, v in A.items() if v["language"] == lang}
        Bs = {k: v for k, v in B.items() if v["language"] == lang}
        r2 = paired_endpoint(As, Bs, lambda r: 1 if r["trail_s"] > 2 else 0)
        rec["by_language"][lang] = {"n": r2["n"], "a": r2["sum_a"], "b": r2["sum_b"]}
    print("  by language trail>2s (a->b): " +
          ", ".join(f"{l} {v['a']}->{v['b']}/{v['n']}" for l, v in rec["by_language"].items()))
    out[label_a + " vs " + label_b] = rec
    return rec

# §14.1 discordants transcribed from docs/SUPERVISED_TRACK.md formal reading
# (raw-only / EMA-only, exact two-sided McNemar as published). Recompute p.
S141 = [
    ("K0L z-marked joint /150", 29, 7, 0.0003),
    ("K0L z-marked /150seg", 18, 4, 0.0043),
    ("K0L plain-k kept /72", 12, 1, 0.0034),
    ("K0b q-marked /430", 51, 26, 0.0059),
    ("AB6n q-marked /433", 24, 49, 0.0046),
    ("B6d z-identity /150", 3, 15, 0.0075),
    ("G1 anchor q-marked(spurious) /432", 55, 16, 0.0001),
]

def main():
    out = {}
    v2 = load(S0 / "battery_v2.json")
    v1 = load(S0 / "battery_v1.json")
    # identity check: v1 rows == v2 rows for the two shared arms?
    ident = {}
    for arm in ("D3A3Kraw", "D3BARema"):
        ident[arm] = (v1["arms"][arm]["rows"] == v2["arms"][arm]["rows"])
    print("battery_v1 rows identical to battery_v2 for shared arms:", ident)
    out["v1_v2_row_identity"] = ident

    # spec identity (the matched-pair licence)
    for p in ("spec_battery.json", "spec_battery_ema.json"):
        sp = load(S0 / p)
        print(f"\n{p}: {sp['hypothesis']}")
        for e in sp["entries"]:
            print(f"  {e['id']}: env={e.get('env')} args={e['args']}")
    out["specs"] = {p: load(S0 / p) for p in ("spec_battery.json", "spec_battery_ema.json")}

    raw, ema, d3b = v2["arms"]["D3A3Kraw"], v2["arms"]["D3A3Kema"], v2["arms"]["D3BARema"]
    print("\ncontract_weights recorded in battery JSONs:",
          {k: v2["arms"][k].get("contract_weights") for k in v2["arms"]},
          "(None = not recorded in readout; identity rests on specs above)")

    # PRIMARY: same checkpoint (SEQSTEP5D3AAR-S23 @003000), raw vs EMA delivery.
    paired_report("D3A3Kraw", raw, "D3A3Kema", ema, out)
    # CONFOUNDED (different checkpoint SEQSTEP5D3BAR-S23R1): descriptive only.
    print("\nNOTE: D3BARema is a DIFFERENT checkpoint (SEQSTEP5D3BAR-S23R1) — the "
          "next table mixes checkpoint + weights. Reported to flag the confound, "
          "not as a delivery effect.")
    paired_report("D3A3Kraw", raw, "D3BARema", d3b, out)

    # Noise floor: within-arm seed 11 vs 29 (same weights, different sampling seed).
    print("\n== WITHIN-ARM SEED NOISE FLOOR (seed11 vs seed29, matched filenames) ==")
    out["seed_noise_floor"] = {}
    for label, arm in [("D3A3Kraw", raw), ("D3A3Kema", ema), ("D3BARema", d3b)]:
        ss = seed_sensitivity(arm["rows"])
        stored = arm.get("seed_sensitivity")
        print(f"  {label}: recomputed {ss} | stored {stored}")
        out["seed_noise_floor"][label] = {"recomputed": ss, "stored": stored}
    # Same floor for the EMA-only pilot/C2 batteries (calibration context only).
    for fname in ("pilot_battery.json", "c2_battery.json"):
        d = load(S0 / fname)
        out[fname] = {}
        print(f"  {fname} (EMA-only arms; seed floor only, no raw twin):")
        for label, arm in d["arms"].items():
            ss = seed_sensitivity(arm["rows"])
            print(f"    {label}: {ss}")
            out[fname][label] = ss

    # §14.1 recomputation.
    print("\n== §14.1 McNemar recomputation (transcribed discordants, SUPERVISED_TRACK.md) ==")
    out["s141"] = []
    for name, b, c, pub in S141:
        p = exact_mcnemar_p(b, c)
        print(f"  {name:38s} raw-only={b} ema-only={c} recomputed p={p:.4g} published p={pub}")
        out["s141"].append({"cell": name, "raw_only": b, "ema_only": c,
                            "recomputed_p": p, "published_p": pub})

    print("\nDone. Descriptive only: paired within (filename,seed); "
          "between-checkpoint contrasts are confounded (see RAW_EMA_EVIDENCE.md).")
    if "--json" in sys.argv:
        dst = Path(sys.argv[sys.argv.index("--json") + 1])
        with open(dst, "w") as f:
            json.dump(out, f, indent=1, sort_keys=True)
        print(f"wrote {dst}")

if __name__ == "__main__":
    main()

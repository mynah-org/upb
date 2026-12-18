#!/usr/bin/env python3
"""Local merge/analysis of worker CSVs (pure python3, no wavs read). Outputs printed tables + CSVs."""
from __future__ import annotations
import collections, csv, json, math, random, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
def load(*names):
    rows = []
    for n in names: rows += list(csv.DictReader(open(HERE / n)))
    return rows
def fnum(v):
    try: return float(v)
    except (TypeError, ValueError): return None
def med(xs): return round(statistics.median(xs), 4) if xs else None
def quant(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs)-1, int(p*len(xs)))], 4) if xs else None
def boot_ci_median(xs, reps=10000, seed=20261218):
    if len(xs) < 4: return (None, None)
    rng = random.Random(seed); n = len(xs); meds = []
    for _ in range(reps):
        meds.append(statistics.median([xs[rng.randrange(n)] for _ in range(n)]))
    meds.sort()
    return (round(meds[int(0.025*reps)], 4), round(meds[int(0.975*reps)]))

# ---------- Item 1 caps ----------
caps = load("caps_dgx.csv", "caps_dgx2.csv")
print("=== ITEM1 caps v2 (primary arms DE+PV) ===")
prim = [r for r in caps if r["primary"] == "1"]
valid_prim = [r for r in prim if r["valid_language"] == "True"]
for scope, rows in [("primary_all_langs", prim), ("primary_valid_only", valid_prim),
                    ("primary_valid_HIGH", [r for r in valid_prim if r["evidence_quality"] == "HIGH"])]:
    c = collections.Counter((r["type_v2"], r["subtype_v2"]) for r in rows)
    tot = collections.Counter(r["type_v2"] for r in rows)
    print(f"{scope}: n={len(rows)} types={dict(sorted(tot.items()))}")
    for k, v in sorted(c.items()): print(f"   {k}: {v}")
print("\nby arm/panel (primary, valid-only, v2):")
cc = collections.Counter((r["arm"], r["panel"], r["type_v2"]) for r in valid_prim)
arms = sorted(set((r["arm"], r["panel"]) for r in valid_prim))
for a in arms:
    print(f"  {a}: A={cc.get(a+('A',),0)} B={cc.get(a+('B',),0)} AMBIG={cc.get(a+('AMBIG',),0)} "
          f"total={sum(v for (x,y,t),v in cc.items() if (x,y)==a)}")
print("\nby arm/panel (primary, ALL langs incl invalid, v2) [invalid = LOW quality, orientative]:")
cc2 = collections.Counter((r["arm"], r["panel"], r["type_v2"]) for r in prim)
for a in sorted(set((r["arm"], r["panel"]) for r in prim)):
    print(f"  {a}: A={cc2.get(a+('A',),0)} B={cc2.get(a+('B',),0)} AMBIG={cc2.get(a+('AMBIG',),0)}")
diff = [r for r in caps if r["type"] != r["type_v2"]]
print(f"\nv1->v2 reclassifications: {len(diff)} of {len(caps)} (v1 strict last-5 rule)")
print("trail_s: min overall", min(fnum(r["trail_s"]) for r in caps if fnum(r["trail_s"]) is not None),
      "| caps with speech_found!=True:", sum(1 for r in caps if r["speech_found"] != "True"),
      "| loop_repeat>=8:", sum(1 for r in caps if int(r["loop_repeat_len"]) >= 8),
      "| wav missing:", sum(1 for r in caps if r["wav_found"] != "True"))
print("B_v2 valid items (detail):")
for r in caps:
    if r["type_v2"] == "B" and r["valid_language"] == "True":
        print(f"  {r['arm']} {r['panel']} {r['language']} {r['filename'][-14:]} per={r['per']} cov={r['coverage']} "
              f"trailing_run={r['trailing_del_run']} del={r['n_del']} hyp={r['hyp_len']}/{r['ref_len']} trail={r['trail_s']} q={r['evidence_quality']}")
# supplementary ES/PT
supp = [r for r in caps if r["primary"] == "0"]
print(f"\nsupplementary ES/PT caps (not task-primary): {collections.Counter((r['arm'],r['panel'],r['type_v2']) for r in supp)}")
# caps summary csv
with open(HERE/"caps_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["scope","arm","panel","language","type_v2","subtype_v2","n"])
    for scope, rows in [("primary_valid", valid_prim), ("primary_all", prim), ("supplementary", supp)]:
        c = collections.Counter((r["arm"], r["panel"], r["language"], r["type_v2"], r["subtype_v2"]) for r in rows)
        for k, v in sorted(c.items()): w.writerow([scope, *k, v])

# ---------- Item 2 trajectories ----------
traj = load("traj_dgx.csv", "traj_dgx2.csv")
print("\n=== ITEM2 trajectories ===")
print("rows", len(traj), "arms", sorted(set((r["lineage"], r["arm"], r["panel"]) for r in traj)))
print("seeds DE:", sorted(set(r["seed"] for r in traj if r["panel"] == "DE")),
      "seeds PV:", sorted(set(r["seed"] for r in traj if r["panel"] == "PV")))
print("end_agree share overall:", round(statistics.mean(int(r["end_agree"]) for r in traj), 4),
      "| by arm:")
for a in sorted(set((r["lineage"], r["arm"], r["panel"]) for r in traj)):
    sub = [r for r in traj if (r["lineage"], r["arm"], r["panel"]) == a]
    print(f"  {a}: n={len(sub)} agree={statistics.mean(int(r['end_agree']) for r in sub):.3f} "
          f"capped={sum(int(r['capped']) for r in sub)} trail_med={med([fnum(r['trail_s']) for r in sub if fnum(r['trail_s']) is not None])}")
idx = {}
for r in traj:
    idx[(r["lineage"], r["panel"], r["filename"], r["seed"], int(r["step"]))] = r
out_rows = []
print("\npaired complete-case (never capped at any step), trail_s (speech_bounds substitute):")
for lineage in ("s11", "s23"):
    for panel in ("DE", "PV"):
        keys = sorted(set((r["filename"], r["seed"]) for r in traj
                          if r["lineage"] == lineage and r["panel"] == panel))
        trips = []
        for fn, seed in keys:
            t = [idx.get((lineage, panel, fn, seed, s)) for s in (1, 2, 3)]
            if any(x is None for x in t): continue
            if any(int(x["capped"]) for x in t): continue
            if any(fnum(x["trail_s"]) is None for x in t): continue
            trips.append((fn, seed, t))
        for valid_only in (True, False):
            tt = [x for x in trips if (x[2][0]["valid_language"] == "True") == valid_only] if valid_only else trips
            if valid_only and panel == "DE": tt = trips  # DE always valid; avoid double
            if not tt: continue
            d21 = [fnum(t[2][1]["trail_s"]) - fnum(t[2][0]["trail_s"]) for t in tt]
            d32 = [fnum(t[2][2]["trail_s"]) - fnum(t[2][1]["trail_s"]) for t in tt]
            d31 = [fnum(t[2][2]["trail_s"]) - fnum(t[2][0]["trail_s"]) for t in tt]
            mono_up = sum(1 for t in tt if fnum(t[2][0]["trail_s"]) <= fnum(t[2][1]["trail_s"]) <= fnum(t[2][2]["trail_s"])
                          and fnum(t[2][2]["trail_s"]) > fnum(t[2][0]["trail_s"]))
            mono_dn = sum(1 for t in tt if fnum(t[2][0]["trail_s"]) >= fnum(t[2][1]["trail_s"]) >= fnum(t[2][2]["trail_s"])
                          and fnum(t[2][2]["trail_s"]) < fnum(t[2][0]["trail_s"]))
            flat = sum(1 for t in tt if abs(fnum(t[2][2]["trail_s"]) - fnum(t[2][0]["trail_s"])) < 0.1)
            scope = "valid_only" if valid_only else "all_langs"
            if panel == "DE" and not valid_only: continue
            print(f"{lineage} {panel} {scope}: n_complete={len(tt)} mono_up={mono_up} mono_down={mono_dn} flat_|d31|<0.1={flat}")
            print(f"   trail med step1/2/3 = {[med([fnum(t[2][s]['trail_s']) for t in tt]) for s in range(3)]}")
            print(f"   d21 med={med(d21)} bootCI={boot_ci_median(d21)} | d32 med={med(d32)} bootCI={boot_ci_median(d32)} | d31 med={med(d31)} bootCI={boot_ci_median(d31)}")
            print(f"   d31 quantiles p10/p25/p75/p90 = {[quant(d31,p) for p in (0.1,0.25,0.75,0.9)]} share d31>0.25s={sum(1 for d in d31 if d>0.25)/len(d31):.3f} share d31<-0.25s={sum(1 for d in d31 if d<-0.25)/len(d31):.3f}")
            out_rows.append(dict(lineage=lineage, panel=panel, scope=scope, n=len(tt),
                trail_med1=med([fnum(t[2][0]["trail_s"]) for t in tt]), trail_med2=med([fnum(t[2][1]["trail_s"]) for t in tt]),
                trail_med3=med([fnum(t[2][2]["trail_s"]) for t in tt]),
                d21_med=med(d21), d21_ci_lo=boot_ci_median(d21)[0], d21_ci_hi=boot_ci_median(d21)[1],
                d32_med=med(d32), d32_ci_lo=boot_ci_median(d32)[0], d32_ci_hi=boot_ci_median(d32)[1],
                d31_med=med(d31), d31_ci_lo=boot_ci_median(d31)[0], d31_ci_hi=boot_ci_median(d31)[1],
                mono_up=mono_up, mono_down=mono_dn, flat=fallen if False else flat,
                share_d31_gt_0_25=round(sum(1 for d in d31 if d > 0.25)/len(d31), 4),
                share_d31_lt_minus_0_25=round(sum(1 for d in d31 if d < -0.25)/len(d31), 4)))
        # per-language d31 for PV valid
        if panel == "PV":
            langs = sorted(set(t[2][0]["language"] for t in trips if t[2][0]["valid_language"] == "True"))
            for lang in langs:
                tt = [t for t in trips if t[2][0]["language"] == lang]
                d31 = [fnum(t[2][2]["trail_s"]) - fnum(t[2][0]["trail_s"]) for t in tt]
                if tt: print(f"   PV {lang}: n={len(tt)} d31_med={med(d31)} CI={boot_ci_median(d31)}")
with open(HERE/"trajectories_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
# per-item trajectory csv (complete cases, valid scope labels)
with open(HERE/"trajectories_per_item.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["lineage","panel","filename","seed","language","valid_language",
        "trail1","trail2","trail3","d21","d32","d31","margin1","margin2","margin3","dmargin21","dmargin32"])
    for (lineage, panel, fn, seed, step), r in sorted(idx.items()):
        if step != 1: continue
        t = [idx.get((lineage, panel, fn, seed, s)) for s in (1, 2, 3)]
        if any(x is None for x in t) or any(int(x["capped"]) for x in t): continue
        tr = [fnum(x["trail_s"]) for x in t]; mg = [fnum(x["end_margin_proxy"]) for x in t]
        w.writerow([lineage, panel, fn, seed, t[0]["language"], t[0]["valid_language"],
            *[round(v,3) if v is not None else "" for v in tr],
            round(tr[1]-tr[0],3), round(tr[2]-tr[1],3), round(tr[2]-tr[0],3),
            *[round(v,3) if v is not None else "" for v in mg],
            round(mg[1]-mg[0],3) if None not in (mg[0], mg[1]) else "",
            round(mg[2]-mg[1],3) if None not in (mg[1], mg[2]) else ""])

# eos_margin proxy paired (complete cases, all 3 proxy-verified)
print("\neos_margin PROXY paired (complete cases with end_margin at all 3 steps):")
for lineage in ("s11", "s23"):
    for panel in ("DE", "PV"):
        keys = sorted(set((r["filename"], r["seed"]) for r in traj if r["lineage"] == lineage and r["panel"] == panel))
        tt = []
        for fn, seed in keys:
            t = [idx.get((lineage, panel, fn, seed, s)) for s in (1, 2, 3)]
            if any(x is None for x in t) or any(int(x["capped"]) for x in t): continue
            if any(fnum(x["end_margin_proxy"]) is None for x in t): continue
            if panel == "PV" and t[0]["valid_language"] != "True": continue
            tt.append(t)
        if not tt: print(f"  {lineage} {panel}: n=0"); continue
        dm31 = [fnum(t[2]["end_margin_proxy"]) - fnum(t[0]["end_margin_proxy"]) for t in tt]
        mono_dn = sum(1 for t in tt if fnum(t[0]["end_margin_proxy"]) >= fnum(t[1]["end_margin_proxy"]) >= fnum(t[2]["end_margin_proxy"]))
        print(f"  {lineage} {panel}: n={len(tt)} margin med={[med([fnum(t[s]['end_margin_proxy']) for t in tt]) for s in range(3)]} "
              f"d31_med={med(dm31)} CI={boot_ci_median(dm31)} mono_nonincreasing={mono_dn}")

# ---------- Item 3 manifests ----------
print("\n=== ITEM3 manifests (from manifest_summary.csv) ===")
for r in csv.DictReader(open(HERE/"manifest_summary.csv")):
    print(r)

# ---------- Item 4 cx ----------
print("\n=== ITEM4 cx recall (real+codec) ===")
cxrows = []
for arm, realf, codecf in [("SEQREPLAYC-S11", "apply_replayc_real.json", "apply_replayc_codec.json"),
                           ("SEQSTEP3-S11", "apply_step3s11_real.json", "apply_step3s11_codec.json"),
                           ("SEQSTEP3-S23", "apply_step3s23_real.json", "apply_step3s23_codec.json")]:
    for rule, fn_ in [("real", realf), ("codec", codecf)]:
        d = json.load(open(HERE/fn_)); sysd = list(d["systems"].values())[0]["ç"]
        cxrows.append(dict(arm=arm, rule=rule, tokens_selected=sysd["tokens"], tokens_read=sysd["read"],
                           judged_positive=sysd["judged_positive"], recall_selected=round(sysd["judged_positive"]/sysd["tokens"],4)))
        print(f"{arm} {rule}: ç {sysd['judged_positive']}/{sysd['tokens']} read={sysd['read']} recall={sysd['judged_positive']/sysd['tokens']:.4f}")
with open(HERE/"cx_recall.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(cxrows[0].keys())); w.writeheader(); w.writerows(cxrows)
print("\nDONE")

#!/usr/bin/env python3
"""Implements the reading rule pre-registered in eos_early_gen.py (docstring). usage: analyse.py GEN_DIR OUT_PREFIX
Writes OUT_PREFIX.json / .txt. Content numbers are recogniser-based and EXPLORATORY for Tamil; no listening."""
import collections, json, statistics, sys
from pathlib import Path

G, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RUNS = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"
EV = {"B9": RUNS / "B9-ta3-eval-20261203T221345Z/gen", "B11": RUNS / "B11-ta3-eval-20261204T034926Z/gen"}
CAND = ("lora1500", "lora4000")


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def per_of(h):
    return ed(h["ref"], h["hyp"]) / max(1, len(h["ref"]))


# original evaluations
orig, orig_frames = {}, {}
for ev, g in EV.items():
    res = json.load(open(g / "results.json")); per = json.load(open(g / "per.json"))
    P = {(x["condition"], x["filename"], x["seed"]): x for x in per["items"]}
    for x in res["records"]:
        h = P[(x["condition"], x["filename"], x["seed"])]
        orig[(x["model"], x["role"], x["filename"], x["seed"])] = len(h["hyp"]) == 0
        if ev == "B11":
            orig_frames[(x["model"], x["role"], x["filename"], x["seed"])] = x["frames"]

res = json.load(open(G / "results.json")); per = json.load(open(G / "per.json"))
P = {(x["condition"], x["filename"], x["seed"]): x for x in per["items"]}
R = {}
for x in res["records"]:
    h = P.get((x["condition"], x["filename"], x["seed"]))
    x = dict(x)
    x["empty"] = None if h is None else len(h["hyp"]) == 0
    x["per"] = None if h is None else per_of(h)
    x["hyp_len"] = None if h is None else len(h["hyp"])
    R[(x["model"], x["role"], x["filename"], x["seed"])] = x
LOG = {(l["model"], l["role"], l["filename"], l["seed"]): l for l in map(json.loads, open(G / "eos_logits.jsonl"))}
lines = []
p = lambda *a: lines.append(" ".join(str(v) for v in a))
out = {"rule": "pre-registered in eos_early_gen.py docstring", "exploratory": True, "listening": "none"}

# harness checks
par = [(k, R[k]["frames"], orig_frames.get(k)) for k in R if k[0] in ("base", "lora4000") and k in orig_frames]
par_ok = sum(a == b for _, a, b in par) / max(1, len(par))
same = []
for k, x in R.items():
    if x["group"] == "failing" or x["suppress_n"] != 10:
        continue
    k0 = (x["base_model"], k[1], k[2], k[3])
    if k0 in R and R[k0]["frames"] > 10:
        same.append(R[k0]["frames"] == x["frames"])
same_ok = sum(same) / max(1, len(same))
harness = same_ok >= 0.95  # amendment: B11 parity reported only (CPU run)
p(f"harness: N0 frames == original B11 on {par_ok:.3f} of {len(par)} pairs; N10 == N0 frames on {same_ok:.3f} of {len(same)} control pairs (>10 frames) -> {'VALID' if harness else 'INVALID'}")
out["harness"] = {"parity_b11": par_ok, "n_parity": len(par), "n10_identity": same_ok, "n_identity": len(same), "valid": harness}

# threshold T
ctl = [R[k]["per"] for k in R if k[0] in CAND and R[k]["group"] == "short_ctl" and R[k]["empty"] is False]
ctl.sort()
T = min(0.80, max(0.35, ctl[int(0.9 * (len(ctl) - 1))])) if ctl else 0.35
p(f"T = {T:.3f} (90th pct PER of lora1500/lora4000 N0 non-empty short Tamil controls, n={len(ctl)}, median {statistics.median(ctl) if ctl else None})")
out["T"] = T

# primary set F
F, dropped = [], []
for (m, role, fn, s), x in R.items():
    if m in CAND and x["group"] == "failing" and orig.get((m, role, fn, s)):
        (F if x["empty"] else dropped).append((m, role, fn, s))
p(f"F: {len(F)} triples reproduced empty at N0; {len(dropped)} original empties not reproduced")
rows, rec, gar = [], 0, 0
for k in sorted(F, key=lambda k: (k[2], k[0], k[3])):
    m, role, fn, s = k
    line = {"model": m, "role": role, "filename": fn, "seed": s, "ref_phones": None}
    for N in (0, 5, 10, 20):
        kk = (m if N == 0 else f"{m}_n{N}", role, fn, s)
        if kk in R:
            line[f"n{N}"] = {"frames": R[kk]["frames"], "hyp_len": R[kk]["hyp_len"], "per": None if R[kk]["per"] is None else round(R[kk]["per"], 3),
                             "first_fire": LOG.get(kk, {}).get("first_fire"), "logits_0_12": LOG.get(kk, {}).get("logits", [])[:12]}
    b = R.get(("base", role, fn, s))
    line["base"] = {"frames": b["frames"], "per": round(b["per"], 3), "logits_0_12": LOG[("base", role, fn, s)]["logits"][:12]} if b else None
    x10 = line.get("n10")
    r_ = bool(x10 and x10["hyp_len"] and x10["frames"] >= 6 and x10["per"] is not None and x10["per"] <= T)
    g_ = bool(x10 and (not x10["hyp_len"] or (x10["per"] or 0) > 0.80))
    line["recovered_n10"], line["garbage_n10"] = r_, g_
    rec += r_; gar += g_
    rows.append(line)
    p(f"  {m:9s} {fn} s{s}: base fr={line['base']['frames']} per={line['base']['per']} | "
      + " | ".join(f"N{N} fr={line[f'n{N}']['frames']} per={line[f'n{N}']['per']} fire@{line[f'n{N}']['first_fire']}" for N in (0, 5, 10, 20) if f"n{N}" in line)
      + f" -> {'RECOVERED' if r_ else ('GARBAGE' if g_ else 'neither')}")
    p(f"      logits N0 {line['n0']['logits_0_12']}  base {line['base']['logits_0_12']}")
nF = len(F)
if not harness or nF < 4:
    verdict = "INCONCLUSIVE"
elif rec / nF >= 0.70:
    verdict = "EOS_CALIBRATION"
elif rec / nF <= 0.30 and gar / nF >= 0.50:
    verdict = "ACOUSTIC"
else:
    verdict = "INCONCLUSIVE"
p(f"\nPRIMARY: recovered {rec}/{nF}, garbage/silence {gar}/{nF} -> VERDICT {verdict}")
out.update({"F": rows, "dropped": dropped, "recovered": rec, "garbage": gar, "n_F": nF, "verdict": verdict})

# secondary: all short-subset empties per model at N0 and their fate at N5/N10/N20
p("\nSECONDARY (all models, short subset): empties at N0 and outcome under suppression")
sec = {}
for m in ("lora4000", "lora1500", "lora500", "replay1500"):
    e0 = [k for k in R if k[0] == m and R[k]["empty"]]
    d = {"n0_empty": len(e0)}
    for N in (5, 10, 20):
        ks = [(f"{m}_n{N}",) + k[1:] for k in e0 if (f"{m}_n{N}",) + k[1:] in R]
        if ks:
            d[f"n{N}"] = {"n": len(ks), "nonempty": sum(not R[k]["empty"] for k in ks),
                          "per_le_T": sum((not R[k]["empty"]) and R[k]["per"] <= T for k in ks),
                          "median_per": statistics.median([R[k]["per"] for k in ks]),
                          "median_frames": statistics.median([R[k]["frames"] for k in ks])}
    sec[m] = d
    p(f"  {m}: {d}")
out["secondary"] = sec

# EOS logit trajectory: first-frame logits, base vs adapted, short vs long items (N0)
p("\nEOS logit at decoder steps 0-3 (median; threshold -1), N0")
traj = {}
for m in ("base", "lora4000", "lora1500", "lora500", "replay1500"):
    for grp in ("failing", "short_ctl", "long_ctl", "replay_ctl"):
        ls = [LOG[k]["logits"] for k in LOG if k[0] == m and R[k]["group"] == grp and len(LOG[k]["logits"]) >= 1]
        if not ls:
            continue
        med = [round(statistics.median([l[i] for l in ls if len(l) > i]), 2) if any(len(l) > i for l in ls) else None for i in range(4)]
        mx = [round(max([l[i] for l in ls if len(l) > i]), 2) if any(len(l) > i for l in ls) else None for i in range(4)]
        traj[f"{m}|{grp}"] = {"n": len(ls), "median": med, "max": mx}
        p(f"  {m:10s} {grp:10s} n={len(ls):3d} median {med} max {mx}")
out["trajectory"] = traj

# frames ratio adapted / base on long controls (stopping behaviour beyond the empties)
p("\nmedian frames, N0, by group")
for m in ("base", "lora4000", "lora1500"):
    p("  " + m + " " + " ".join(f"{g}={statistics.median(v)}" for g in ("failing", "short_ctl", "long_ctl", "replay_ctl") for v in [[R[k]['frames'] for k in R if k[0]==m and R[k]['group']==g]] if v))

# probes (exploratory): tokens added by suppression = cell(model_n10) - cell(model)
pf = G / "probes.json"
if pf.exists():
    pr = json.load(open(pf)); cells = pr.get("cells", {})
    p("\nprobes (EXPLORATORY): implied p_retroflex / rate>.5 of the tokens that suppression adds (model_n10 minus model)")
    pc = {}
    for m in CAND:
        for key, c in cells.items():
            mm, sym, nov = key.split("|")
            if mm != f"{m}_n10" or nov != "all":
                continue
            c0 = cells.get(f"{m}|{sym}|all", {"n": 0, "p_retroflex": 0, "rate_above_half": 0})
            dn = c["n"] - c0["n"]
            if dn > 0:
                ip = (c["p_retroflex"] * c["n"] - c0["p_retroflex"] * c0["n"]) / dn
                ir = (c["rate_above_half"] * c["n"] - c0["rate_above_half"] * c0["n"]) / dn
                pc[f"{m}|{sym}"] = {"added_tokens": dn, "implied_p": round(ip, 3), "implied_rate": round(ir, 3),
                                    "model_rate_all": c0["rate_above_half"], "base_rate_all": cells.get(f"base|{sym}|all", {}).get("rate_above_half")}
                p(f"  {m} {sym}: +{dn} tokens, implied rate>.5 {ir:.3f} (model {c0['rate_above_half']}, base {pc[f'{m}|{sym}']['base_rate_all']})")
    out["probes"] = pc
else:
    p("\nprobes: NOT MEASURED (probes.json missing)")
    out["probes"] = "NOT_MEASURED"
Path(str(OUT) + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
Path(str(OUT) + ".txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

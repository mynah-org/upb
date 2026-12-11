"""A20H-v1 readout (CPU, stdlib). Rule: weekend2_dgx1/a20h/PREREG_A20H.md (frozen before any A20H training).
Token universe (frozen, text only): the A20P census (weekend2_dgx1/a20p/census.json) restricted to the 297 A20 items:
  ðˤ|ð marked = scoreable ðˤ in medial / final (the two validated cells); plain = scoreable ð in medial / final;
  zˤ|z (pooled cell validated): marked = scoreable zˤ, plain = scoreable z.
Systems x seeds 11, 12: held+fac (A20 HO factorised), held+hyb, held+hybp (modifier-permuted control), held+upb (floor),
held+table, ceil+facc (exposed ceiling). Seed-11 outputs of fac / upb / table / facc are the A20 evaluation wavs, rescored here
with --tokens-out (same scorer, unchanged).
d = hit(marked judged marked) - fa(plain judged marked). CC = complete case; MF = missing as failure (marked missing -> 0, plain
missing -> 1). Paired differences use the SAME bootstrap resample for both systems: two-stage cluster bootstrap (speakers, then
items within speaker), 2,000 resamples, seed 0 (pdose_an.two_stage, unchanged), statistic computed on the pooled tokens of the
resampled items.
v2 (2026-12-05, before any A20H training; LM2 scorer correction): complete cases intersected per contrast pair; per-system rates
use their own complete cases; MF scores every contract token; speaker -> item resampling on both denominators.
usage: a20h_an.py CENSUS.json OUT_PREFIX GEN_RESULTS.json TOKENS.jsonl [TOKENS.jsonl ...]"""
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/voice_inv"))
from pdose_an import two_stage  # noqa: E402

cen_p, pre, gen_p = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
tok_ps = [Path(p) for p in sys.argv[4:]]
for ext in (".json", ".txt"):
    assert not Path(pre + ext).exists(), f"{pre}{ext} exists"
cen = json.load(open(cen_p, encoding="utf-8"))
gen = json.load(open(gen_p, encoding="utf-8"))
items = sorted({r["filename"] for r in gen["references"]})
assert len(items) == 297, len(items)
spk = {it["filename"]: it["speaker"] for it in cen["items"]}
tg = {it["filename"]: it["targets"] for it in cen["items"]}
U = {"dh": {"marked": "ðˤ", "plain": "ð", "pos": {"medial", "final"}, "pair": "ðˤ|ð"},
     "z": {"marked": "zˤ", "plain": "z", "pos": None, "pair": "zˤ|z"}}
SYS = ["held+fac", "held+hyb", "held+hybp", "held+upb", "held+table", "ceil+facc"]
SEEDS = (11, 12)
judg = {}
for tp in tok_ps:
    for line in open(tp, encoding="utf-8"):
        d = json.loads(line)
        if d["rec"] != "token" or d["model"] not in SYS:
            continue
        seed = int(d["file"].rsplit("__s", 1)[1].split(".")[0])
        pair = next((U[k]["pair"] for k in U if d["sym"] in (U[k]["marked"], U[k]["plain"])), None)
        if pair is None:
            continue
        ok = d.get("status") == "ok" and pair in d.get("scores", {})
        judg[(d["model"], d["filename"], seed, d["j"])] = (1 if d["scores"][pair] > 0 else 0) if ok else None
clipf = {}
for r in gen["records"]:
    clipf[(r["model"], r["filename"], r["seed"])] = (r["frames"] <= 3, r["hit_max_frames"])


def item_tallies(f, fam, den, syss):
    """v2 (LM2): per system in syss: (hit_sum, hit_n, fa_sum, fa_n) over the item's contract tokens and both seeds. CC keeps a
    token-seed only when EVERY system in syss located it (pair-intersected support); MF scores every contract token."""
    u = U[fam]
    out = {s: [0, 0, 0, 0] for s in syss}
    for t in tg.get(f, []):
        if not t["scoreable"] or (u["pos"] and t["position"] not in u["pos"]):
            continue
        if t["sym"] not in (u["marked"], u["plain"]):
            continue
        for seed in SEEDS:
            v = {s: judg.get((s, f, seed, t["j"])) for s in syss}
            if any(x is None for x in v.values()):
                if den == "CC":
                    continue
                v = {s: (x if x is not None else (0 if t["sym"] == u["marked"] else 1)) for s, x in v.items()}
            for s, x in v.items():
                if t["sym"] == u["marked"]:
                    out[s][0] += x; out[s][1] += 1
                else:
                    out[s][2] += x; out[s][3] += 1
    return out


def dval(vals, s, what="d"):
    hs = sum(v[s][0] for v in vals); hn = sum(v[s][1] for v in vals); fs = sum(v[s][2] for v in vals); fn = sum(v[s][3] for v in vals)
    if not hn or not fn:
        return None
    return {"d": hs / hn - fs / fn, "hit": hs / hn, "fa": fs / fn}[what]


def analyse(fam, den):
    def units_for(syss):
        un = collections.defaultdict(list)
        for f in items:
            un[spk[f]].append(item_tallies(f, fam, den, syss))
        return un
    res = {"systems": {}, "contrasts": {}}
    for s in SYS:
        units = units_for([s])
        allv = [v for vs in units.values() for v in vs]
        res["systems"][s] = {w: (None if dval(allv, s, w) is None else round(dval(allv, s, w), 4)) for w in ("d", "hit", "fa")}
        res["systems"][s]["ci95_d"] = two_stage(units, lambda vs, s=s: dval(vs, s))
        res["systems"][s]["n_marked"] = sum(v[s][1] for v in allv); res["systems"][s]["n_plain"] = sum(v[s][3] for v in allv)
    for a, b, w in (("held+hyb", "held+fac", "d"), ("held+hyb", "held+hybp", "d"), ("held+hyb", "held+table", "d"), ("held+hybp", "held+fac", "d"),
                    ("held+hyb", "held+upb", "d"), ("held+fac", "held+upb", "d"), ("held+hyb", "held+fac", "fa"), ("held+hyb", "held+upb", "fa")):
        units = units_for([a, b])                       # pair-intersected complete cases (CC) / all expected (MF)
        allv = [v for vs in units.values() for v in vs]

        def fn(vs, a=a, b=b, w=w):
            x, y = dval(vs, a, w), dval(vs, b, w)
            return None if x is None or y is None else x - y
        pv = fn(allv)
        res["contrasts"][f"{a}-{b}:{w}"] = {"value": None if pv is None else round(pv, 4), "ci95": two_stage(units, fn),
                                            "n_marked_pair": sum(v[a][1] for v in allv)}
    return res


R = {fam: {den: analyse(fam, den) for den in ("CC", "MF")} for fam in U}
eos = {}
for s in SYS:
    v = [clipf[k] for k in clipf if k[0] == s]
    if v:
        eos[s] = {"n": len(v), "le3_rate": round(sum(a for a, _ in v) / len(v), 4), "cap_rate": round(sum(b for _, b in v) / len(v), 4)}
missing_seed11 = [s for s in SYS if not any(k[0] == s and k[2] == 11 for k in judg)]


def g(fam, den, s, k="d"):
    return R[fam][den]["systems"][s][k]


def c(fam, den, name):
    return R[fam][den]["contrasts"][name]


reasons, verdict = [], None
both = lambda fn: all(fn(den) for den in ("CC", "MF"))
if gen.get("status") != "COMPLETE" or missing_seed11:
    verdict = "TECHNICAL_FAILURE"; reasons.append(f"generation {gen.get('status')}; systems without seed-11 tokens {missing_seed11}")
else:
    ceil_ok = both(lambda d: g("dh", d, "ceil+facc") is not None and g("dh", d, "ceil+facc") >= .50)
    seen_ok = both(lambda d: g("z", d, "held+hyb") is not None and g("z", d, "held+hyb") >= .30)
    eos_ok = bool(eos.get("held+hyb") and eos.get("held+fac") and eos["held+hyb"]["cap_rate"] <= eos["held+fac"]["cap_rate"] + .02
                  and eos["held+hyb"]["le3_rate"] <= eos["held+fac"]["le3_rate"] + .02)
    lo = lambda den, n: c("dh", den, n)["ci95"][0]
    hi = lambda den, n: c("dh", den, n)["ci95"][1]
    if not ceil_ok:
        verdict = "INCONCLUSIVE"; reasons.append("broken ceiling (d_ceil < .50)")
    elif not seen_ok:
        verdict = "INCONCLUSIVE"; reasons.append("hybrid not competent on the seen modifier (d zˤ|z < .30): lane not learned")
    else:
        passed = both(lambda d: g("dh", d, "held+hyb") >= .5 * g("dh", d, "ceil+facc") and lo(d, "held+hyb-held+fac:d") is not None
                      and lo(d, "held+hyb-held+fac:d") > 0 and lo(d, "held+hyb-held+hybp:d") > 0 and hi(d, "held+hyb-held+fac:fa") <= .05) and eos_ok
        failed = both(lambda d: R["dh"][d]["systems"]["held+hyb"]["ci95_d"][1] < .5 * g("dh", d, "ceil+facc") and hi(d, "held+hyb-held+fac:d") < .15)
        if passed:
            verdict = "PASS"; reasons.append("hybrid >= half the exposed ceiling, above factorised and modifier-permuted controls, FA and EOS clear")
        elif failed:
            verdict = "FAIL"; reasons.append("upper d_hyb < half ceiling and upper (hyb - fac) < .15 in both denominators, controls working")
        else:
            verdict = "INCONCLUSIVE"
            reasons.append("; ".join(f"{d}: d_hyb {g('dh', d, 'held+hyb')} vs half ceiling {round(.5 * g('dh', d, 'ceil+facc'), 3)}, "
                                     f"hyb-fac {c('dh', d, 'held+hyb-held+fac:d')}, hyb-hybp {c('dh', d, 'held+hyb-held+hybp:d')}, "
                                     f"fa {c('dh', d, 'held+hyb-held+fac:fa')}" for d in ("CC", "MF")) + f"; eos_ok {eos_ok}")
out = {"schema": "a20h-readout/1", "prereg": "weekend2_dgx1/a20h/PREREG_A20H.md", "verdict": verdict, "reasons": reasons, "results": R, "eos": eos,
       "secondary_hybrid_minus_table": {d: c("dh", d, "held+hyb-held+table:d") for d in ("CC", "MF")},
       "inputs": {"census_sha256": hashlib.sha256(cen_p.read_bytes()).hexdigest(), "gen_sha256": hashlib.sha256(gen_p.read_bytes()).hexdigest(),
                  "tokens": [str(p) for p in tok_ps]},
       "limits": "Kabyle L12 probe endpoint, native held-out voices; one training seed per arm; frozen held teacher; preservation of other "
                 "languages through the hybrid CPE path NOT TESTED (dev distillation loss only); no listening."}
json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
L = [f"# A20H-v1 hybrid modifier-lane readout — verdict {verdict}", *reasons, ""]
for fam in U:
    for den in ("CC", "MF"):
        L.append(f"## {U[fam]['pair']} {den}")
        for s in SYS:
            x = R[fam][den]["systems"][s]
            L.append(f"  {s:11s} d {x['d']} {x['ci95_d']} hit {x['hit']} fa {x['fa']} n {x['n_marked']}/{x['n_plain']}")
        for k, v in R[fam][den]["contrasts"].items():
            L.append(f"  {k:28s} {v['value']} {v['ci95']}")
L.append(f"EOS {json.dumps(eos)}")
open(pre + ".txt", "w").write("\n".join(L) + "\n")
print("\n".join(L)); print("A20H_AN_DONE")

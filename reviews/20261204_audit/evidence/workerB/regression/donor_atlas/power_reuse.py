"""Power for the pilot's reuse read-out, from the measured H1KV-x pairs (CPU). Same pair construction and unit
bootstrap as regression/reuse_h1kv/h1kv_summary.py (worker A), inputs copied read-only into inputs_workerA/.

Statistic: paired difference of host-language d between two systems on the same pairs (an arm comparison), and the
H1KV difference-in-differences. For m units drawn with replacement from the observed units, the bootstrap SE at m is
measured; power for a true difference .15 at two-sided alpha .05 = Phi(.15 / SE - 1.96).
usage: power_reuse.py INPUT_DIR OUT.json"""
import collections
import json
import math
import random
import sys

D, OUTP = sys.argv[1], sys.argv[2]
SYSTEMS = ["kab+realign", "base+upb", "kab+realign_replay", "kab+upb", "kab+table"]
KV = "hosttag_kabvoice"
it = json.load(open(f"{D}/items_x.json", encoding="utf-8"))
rc = json.load(open(f"{D}/realcal.json", encoding="utf-8"))["cells"]
R = {}
for f in ("H1_scores.json", "H1KV_scores.json", "H1KVX_scores.json"):
    for r in json.load(open(f"{D}/{f}", encoding="utf-8"))["records"]:
        R[(r["system"], r["condition"], r["text_id"])] = r


def usable(p):
    if p["contrast"] == "ħ|h":
        return False
    c = rc.get(f"{p['language']}|{p['contrast']}|medial")
    return bool(c and c.get("usable"))


def cell(system, cond, p):
    e, c = R.get((system, cond, p["edited"])), R.get((system, cond, p["control"]))
    if e is None or c is None:
        return None
    te, tc = e["targets"].get(str(p["phone_index"]), {}), c["targets"].get(str(p["phone_index"]), {})
    if te.get("status") != "ok" or tc.get("status") != "ok":
        return None
    return (te["scores"][p["contrast"]] > 0, tc["scores"][p["contrast"]] > 0)


rows = []
for p in it["pairs"]:
    if not (p.get("sub2x2") and usable(p)):
        continue
    cells = {(s, c): cell(s, c, p) for s in SYSTEMS for c in ("host", KV)}
    if all(v is not None for v in cells.values()):
        rows.append({"unit": p["unit"], "contrast": p["contrast"], "cells": cells})
units = collections.defaultdict(list)
for r in rows:
    units[r["unit"]].append(r)
keys = list(units)


def d(rs, s, c):
    return (sum(r["cells"][(s, c)][0] for r in rs) - sum(r["cells"][(s, c)][1] for r in rs)) / len(rs)


STATS = {
    "arm_diff_host_d(kab+realign - base+upb)": lambda rs: d(rs, "kab+realign", "host") - d(rs, "base+upb", "host"),
    "arm_diff_host_d(kab+realign - kab+table)": lambda rs: d(rs, "kab+realign", "host") - d(rs, "kab+table", "host"),
    "arm_diff_kabvoice_d(kab+realign - kab+upb)": lambda rs: d(rs, "kab+realign", KV) - d(rs, "kab+upb", KV),
    "DID(kab+realign - base+upb)": lambda rs: (d(rs, "kab+realign", KV) - d(rs, "kab+realign", "host"))
    - (d(rs, "base+upb", KV) - d(rs, "base+upb", "host")),
}


def se_at(m, fn, B=1500, seed=1):
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        rs = [r for k in (rng.choice(keys) for _ in range(m)) for r in units[k]]
        vals.append(fn(rs))
    mu = sum(vals) / len(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))


def phi(x):
    return .5 * (1 + math.erf(x / math.sqrt(2)))


pairs_per_unit = len(rows) / len(keys)
out = {"n_pairs": len(rows), "n_units": len(keys), "pairs_per_unit": round(pairs_per_unit, 3),
       "by_contrast": dict(collections.Counter(r["contrast"] for r in rows)), "delta": .15, "alpha": .05, "stats": {}}
for name, fn in STATS.items():
    obs = fn(rows)
    tab = []
    for m in (40, 60, 83, 100, 120, 150, 200, 250, 300):
        se = se_at(m, fn)
        tab.append({"units": m, "pairs_approx": round(m * pairs_per_unit), "se": round(se, 4),
                    "ci_halfwidth": round(1.96 * se, 3), "power_delta_.15": round(phi(.15 / se - 1.96), 3)})
    need80 = next((t["units"] for t in tab if t["power_delta_.15"] >= .8), None)
    need90 = next((t["units"] for t in tab if t["power_delta_.15"] >= .9), None)
    out["stats"][name] = {"observed": round(obs, 3), "table": tab, "units_for_power_.80": need80, "units_for_power_.90": need90}
    print(name, "obs", round(obs, 3), "units80", need80, "units90", need90, [(t["units"], t["se"], t["power_delta_.15"]) for t in tab], flush=True)
json.dump(out, open(OUTP, "w"), indent=1, ensure_ascii=False)
print("POWER_DONE")

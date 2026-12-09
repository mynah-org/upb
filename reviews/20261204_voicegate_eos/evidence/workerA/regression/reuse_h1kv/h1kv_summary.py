"""H1KV readout (CPU). Pre-registered: regression/reuse_h1kv/PREREG_H1KV_20261204.md.
usage: h1kv_summary.py ITEMS.json REALCAL.json H1_SCORES.json H1KV_SCORES.json OUT_PREFIX"""
import collections
import json
import random
import sys

NOT_USABLE_ANYWHERE = {"ħ|h"}
MIN_PAIRS = 15
SYSTEMS = ["kab+realign", "base+upb", "kab+realign_replay", "kab+upb", "kab+table"]
KV = "hosttag_kabvoice"


def boot(units, fn, n=2000, seed=0):
    rng = random.Random(seed)
    keys = list(units)
    if len(keys) < 2:
        return [None, None]
    vals = []
    for _ in range(n):
        rows = [r for k in (rng.choice(keys) for _ in keys) for r in units[k]]
        v = fn(rows)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)]


def main():
    items, realcal, s_old, s_new, outp = sys.argv[1:6]
    it = json.load(open(items, encoding="utf-8"))
    rc = json.load(open(realcal, encoding="utf-8"))["cells"]
    R = {}
    for f in (s_old, s_new):
        for r in json.load(open(f, encoding="utf-8"))["records"]:
            R[(r["system"], r["condition"], r["text_id"])] = r

    def usable(p):
        if p["contrast"] in NOT_USABLE_ANYWHERE:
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

    sub = [p for p in it["pairs"] if p.get("sub2x2") and usable(p)]
    # pairs complete in all 2 x |SYSTEMS| cells, so every comparison uses the same pairs
    rows = []
    for p in sub:
        cells = {(s, c): cell(s, c, p) for s in SYSTEMS for c in ("host", KV)}
        if all(v is not None for v in cells.values()):
            rows.append({"unit": p["unit"], "contrast": p["contrast"], "language": p["language"], "cells": cells})
    units = collections.defaultdict(list)
    for r in rows:
        units[r["unit"]].append(r)

    def d(s, c):
        return lambda rs: (sum(r["cells"][(s, c)][0] for r in rs) - sum(r["cells"][(s, c)][1] for r in rs)) / len(rs) if rs else None

    def ve(s):
        return lambda rs: d(s, KV)(rs) - d(s, "host")(rs) if rs else None

    def did(s):
        return lambda rs: ve("kab+realign")(rs) - ve(s)(rs) if rs else None

    out = {"schema": "h1kv/1", "prereg": "regression/reuse_h1kv/PREREG_H1KV_20261204.md", "n_pairs": len(rows), "n_units": len(units),
           "by_contrast": dict(collections.Counter(r["contrast"] for r in rows)), "systems": {}, "did": {}, "readings": []}
    lines = [f"# H1KV — Kabyle-voice controls ({len(rows)} complete pairs, {len(units)} units, {out['by_contrast']})"]
    if len(rows) < MIN_PAIRS:
        out["readings"].append(f"INCONCLUSIVE: {len(rows)} complete pairs < {MIN_PAIRS}")
    else:
        for s in SYSTEMS:
            st = {}
            for c in ("host", KV):
                st[c] = {"d": round(d(s, c)(rows), 3), "ci95": boot(units, d(s, c)),
                         "hit": round(sum(r["cells"][(s, c)][0] for r in rows) / len(rows), 3),
                         "fa": round(sum(r["cells"][(s, c)][1] for r in rows) / len(rows), 3)}
            st["VE"] = {"value": round(ve(s)(rows), 3), "ci95": boot(units, ve(s))}
            out["systems"][s] = st
            lines.append(f"  {s:20s} host d {st['host']['d']:+.3f} (hit {st['host']['hit']:.2f} fa {st['host']['fa']:.2f})  "
                         f"kabvoice d {st[KV]['d']:+.3f} (hit {st[KV]['hit']:.2f} fa {st[KV]['fa']:.2f})  VE {st['VE']['value']:+.3f} {st['VE']['ci95']}")
        for s in SYSTEMS[1:]:
            out["did"][s] = {"value": round(did(s)(rows), 3), "ci95": boot(units, did(s))}
            lines.append(f"  DID(kab+realign − {s}) {out['did'][s]['value']:+.3f} {out['did'][s]['ci95']}")
        fl, dd = out["systems"]["base+upb"]["VE"], out["did"]["base+upb"]
        lo = lambda x: x["ci95"][0] is not None and x["ci95"][0] > 0
        inc0 = dd["ci95"][1] is not None and dd["ci95"][1] < .15  # not specific to acquisition
        if dd["value"] >= .15 and lo(dd):
            out["readings"].append("V1 supported: the voice effect is specific to the acquired backbone (acquired capability gated by voice)")
        elif fl["value"] >= .15 and lo(fl) and inc0:
            out["readings"].append("V2/V3 supported: the floor shows the same voice effect; the H1 2x2 voice effect is not evidence of acquisition")
        else:
            out["readings"].append("INCONCLUSIVE between V1 and V2/V3 (see intervals)")
        rp = out["did"]["kab+realign_replay"]
        if rp["value"] >= .15 and lo(rp):
            out["readings"].append("encoder realignment needed under the Kabyle voice")
    lines += ["", "readings:"] + ["  " + x for x in out["readings"]]
    lines.append("limits: Kabyle probes validated on Kabyle speech only; cross-language readings exploratory; one seed; no listening")
    json.dump(out, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    open(outp + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("H1KV_SUMMARY_DONE")


if __name__ == "__main__":
    main()

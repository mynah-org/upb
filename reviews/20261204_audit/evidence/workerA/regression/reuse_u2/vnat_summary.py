"""V-NAT readout (CPU, stdlib). Pre-registered: regression/reuse_u2/PREREG_VNAT.md. Pair logic as u2_summary.py (usable
host cell from realcal, ħ|h never, edited judged marked = hit, control judged marked = false alarm, d = hit - FA).
Prompt conditions (host language tag throughout): vn_kQ / vn_kE / vn_k0 = the unit's Kabyle speaker, natural prompt with
q (no emphatic) / with an emphatic (no q) / with neither; vn_aQ / vn_a0 = the unit's Arabic speaker with / without q;
host = the host voice (H1 cells, same code, seed, scorer). Systems: candidate C = kab+realign, floor F = base+upb.
Per contrast (q|k and zˤ|z SEPARATELY):
  W(s)   = d(s, with) - d(s, without)        with = vn_kQ for q|k, vn_kE for zˤ|z; without = vn_k0
  DID    = W(C) - W(F)                        rule: contrast-specific presence effect if lower 95 % > 0
  mismatched presence (off-target control): q|k under vn_kE vs vn_k0, zˤ|z under vn_kQ vs vn_k0 (same DID form)
  specificity (descriptive) = DID_matched - DID_mismatched
  Arabic: DID_ar = [d(C,vn_aQ) - d(C,vn_a0)] - [d(F,vn_aQ) - d(F,vn_a0)]; primary on q|k, zˤ|z = off-target control
Intervals: two-way (pigeonhole) bootstrap over sentence units and prompt speakers, 2000 resamples, seed 0.
usage: vnat_summary.py ITEMS_X.json REALCAL.json VNAT_MAP.json SELECTION.json OUT_PREFIX H1_SCORES.json VNAT_SCORES.json"""
import collections
import json
import random
import sys
from pathlib import Path

C, F = "kab+realign", "base+upb"
MIN_PAIRS = 15
WITH = {"q|k": "vn_kQ", "zˤ|z": "vn_kE"}
MISM = {"q|k": "vn_kE", "zˤ|z": "vn_kQ"}


def main():
    items, realcal, vmap, selp, pre = sys.argv[1:6]
    for ext in (".txt", ".json"):
        if Path(pre + ext).exists():
            sys.exit(f"{pre}{ext} exists: refusing to overwrite")
    it = json.load(open(items, encoding="utf-8"))
    rc = json.load(open(realcal, encoding="utf-8"))["cells"]
    vm = json.load(open(vmap, encoding="utf-8"))
    sel = json.load(open(selp, encoding="utf-8"))
    R = {}
    for f in sys.argv[6:]:
        for r in json.load(open(f, encoding="utf-8"))["records"]:
            R[(r["system"], r["condition"], r["text_id"])] = r
    usable = lambda p: p["contrast"] != "ħ|h" and bool((rc.get(f"{p['language']}|{p['contrast']}|medial") or {}).get("usable"))
    sub = [p for p in it["pairs"] if p.get("sub2x2") and usable(p) and p["unit"] in vm["unit_speakers"]]

    def cell(s, cond, p):
        e, c = R.get((s, cond, p["edited"])), R.get((s, cond, p["control"]))
        if e is None or c is None:
            return None
        te, tc = e["targets"].get(str(p["phone_index"]), {}), c["targets"].get(str(p["phone_index"]), {})
        if te.get("status") != "ok" or tc.get("status") != "ok":
            return None
        return (te["scores"][p["contrast"]] > 0, tc["scores"][p["contrast"]] > 0)

    def rows_for(contrast, conds, lang):
        rows, missing = [], 0
        for p in sub:
            if p["contrast"] != contrast:
                continue
            cs = {(s, k): cell(s, k, p) for s in (C, F) for k in conds}
            if all(v is not None for v in cs.values()):
                rows.append({"unit": p["unit"], "spk": vm["unit_speakers"][p["unit"]][lang], "cells": cs})
            else:
                missing += 1
        return rows, missing

    def d(rows, w, s, k):
        tw = sum(w[i] for i in range(len(rows)))
        if tw == 0:
            return None
        return sum(w[i] * (rows[i]["cells"][(s, k)][0] - rows[i]["cells"][(s, k)][1]) for i in range(len(rows))) / tw

    def did(a, b):
        return lambda rows, w: (d(rows, w, C, a) - d(rows, w, C, b)) - (d(rows, w, F, a) - d(rows, w, F, b))

    def within(s, a, b):
        return lambda rows, w: d(rows, w, s, a) - d(rows, w, s, b)

    def boot(rows, fn, n=2000, seed=0):
        rng = random.Random(seed)
        us, ss = sorted({r["unit"] for r in rows}), sorted({r["spk"] for r in rows})
        if len(us) < 2 or len(ss) < 2:
            return [None, None]
        vals = []
        for _ in range(n):
            cu = collections.Counter(rng.choice(us) for _ in us)
            cs = collections.Counter(rng.choice(ss) for _ in ss)
            w = [cu[r["unit"]] * cs[r["spk"]] for r in rows]
            if sum(w) == 0:
                continue
            vals.append(fn(rows, w))
        vals.sort()
        return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)]

    def stat(rows, fn):
        if not rows:
            return {"value": None, "ci95": [None, None], "n_pairs": 0}
        v = fn(rows, [1] * len(rows))
        return {"value": round(v, 3), "ci95": boot(rows, fn), "n_pairs": len(rows), "n_units": len({r["unit"] for r in rows}),
                "n_speakers": len({r["spk"] for r in rows})}

    def hitfa(rows, s, k):
        n = len(rows)
        return {"hit": round(sum(r["cells"][(s, k)][0] for r in rows) / n, 3), "fa": round(sum(r["cells"][(s, k)][1] for r in rows) / n, 3),
                "d": round(d(rows, [1] * n, s, k), 3), "n": n} if n else None

    out = {"schema": "vnat/1", "prereg": "regression/reuse_u2/PREREG_VNAT.md", "contrasts": {}, "readings": [],
           "selection": {k: sel.get(k) for k in ("n_units", "n_pairs", "pairs_by_contrast", "kab_speakers_used", "ar_speakers_used",
                                                  "dropped", "presence_check", "balance")}}
    L = [f"# V-NAT natural prompt crossover ({len(sub)} usable pairs; Kabyle prompt speakers {sel.get('kab_speakers_used')}, "
         f"Arabic {sel.get('ar_speakers_used')}); host tag throughout; d = hit - FA"]
    holds = lambda x: x["value"] is not None and x["ci95"][0] is not None and x["ci95"][0] > 0
    for ct in ("q|k", "zˤ|z"):
        o = {}
        rows, miss = rows_for(ct, [WITH[ct], MISM[ct], "vn_k0"], "kab")
        o["kab"] = {"n_complete": len(rows), "n_incomplete": miss,
                    "cells": {f"{s}|{k}": hitfa(rows, s, k) for s in (C, F) for k in (WITH[ct], MISM[ct], "vn_k0")},
                    "W_cand": stat(rows, within(C, WITH[ct], "vn_k0")), "W_floor": stat(rows, within(F, WITH[ct], "vn_k0")),
                    "DID": stat(rows, did(WITH[ct], "vn_k0")), "DID_mismatched": stat(rows, did(MISM[ct], "vn_k0")),
                    "specificity": stat(rows, lambda r, w: did(WITH[ct], "vn_k0")(r, w) - did(MISM[ct], "vn_k0")(r, w))}
        rh, missh = rows_for(ct, ["host", "vn_k0"], "kab")
        o["kab"]["k0_minus_host_cand"] = stat(rh, within(C, "vn_k0", "host"))
        o["kab"]["k0_minus_host_DID"] = stat(rh, did("vn_k0", "host"))
        ra, missa = rows_for(ct, ["vn_aQ", "vn_a0"], "ar")
        o["ar"] = {"n_complete": len(ra), "n_incomplete": missa,
                   "cells": {f"{s}|{k}": hitfa(ra, s, k) for s in (C, F) for k in ("vn_aQ", "vn_a0")},
                   "W_cand": stat(ra, within(C, "vn_aQ", "vn_a0")), "DID": stat(ra, did("vn_aQ", "vn_a0"))}
        out["contrasts"][ct] = o
        L.append(f"\n## {ct}")
        for lang in ("kab", "ar"):
            L.append(f"  [{lang}] complete pairs {o[lang]['n_complete']} (incomplete {o[lang]['n_incomplete']})")
            for k, v in o[lang]["cells"].items():
                L.append(f"    {k:<22} {v}")
            for k in ("W_cand", "W_floor", "DID", "DID_mismatched", "specificity", "k0_minus_host_cand", "k0_minus_host_DID"):
                if k in o[lang]:
                    L.append(f"    {k:<22} {o[lang][k]['value']} {o[lang][k]['ci95']}")
        k = o["kab"]
        if k["n_complete"] < MIN_PAIRS:
            out["readings"].append(f"{ct} Kabyle: INCONCLUSIVE ({k['n_complete']} complete pairs < {MIN_PAIRS})")
        else:
            tgt = "q" if ct == "q|k" else "emphatic"
            out["readings"].append((f"{ct} Kabyle: CONTRAST-SPECIFIC PRESENCE EFFECT ({tgt} in a natural same-speaker prompt raises d beyond the floor)"
                                    if holds(k["DID"]) else f"{ct} Kabyle: presence effect NOT shown") +
                                   f": DID {k['DID']['value']} {k['DID']['ci95']}; mismatched-presence DID {k['DID_mismatched']['value']} "
                                   f"{k['DID_mismatched']['ci95']}; specificity {k['specificity']['value']} {k['specificity']['ci95']}")
        a = o["ar"]
        if a["n_complete"] < MIN_PAIRS:
            out["readings"].append(f"{ct} Arabic: INCONCLUSIVE ({a['n_complete']} complete pairs < {MIN_PAIRS})")
        else:
            role = "primary" if ct == "q|k" else "off-target control"
            out["readings"].append(f"{ct} Arabic ({role}): " + ("q-PRESENCE EFFECT" if holds(a["DID"]) else "presence effect NOT shown") +
                                   f": DID {a['DID']['value']} {a['DID']['ci95']}")
    out["readings"].append("not available: bilingual same-speaker prompts (Common Voice client ids are not linkable across locales)")
    out["readings"].append("scope: Kabyle probes (validated on Kabyle speech; host cells usable by realcal); prompt absence rests on labels + spelling; one seed; no listening")
    L += ["", "readings:"] + ["  " + x for x in out["readings"]]
    json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
    open(pre + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("VNAT_SUMMARY_DONE")


if __name__ == "__main__":
    main()

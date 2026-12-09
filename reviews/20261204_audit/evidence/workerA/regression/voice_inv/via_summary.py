"""VI-A readout (CPU). Pre-registered: regression/voice_inv/PREREG_VI_A_20261204.md.
Pair usability, the per-cell judgement (probe score > 0 at the pair's phone index, edited = hit, control = false alarm)
and the unit bootstrap are those of regression/reuse_h1kv/h1kv_summary.py (functions copied unchanged).
d(c) = hit - fa over the pairs complete in EVERY condition that is reported; E(c) = d(c) - d(R_host);
recovery(c) = E(c) / E(R_kab) (bootstrap within resample; undefined when E(R_kab) <= .05 in a resample).
Also writes OUT_PREFIX_layers.json = the pre-registered layer choice for training arm B2.
usage: via_summary.py ITEMS.json REALCAL.json SCORES.json GEN_RESULTS.json OUT_PREFIX"""
import collections, json, random, sys
from pathlib import Path

NOT_USABLE_ANYWHERE = {"ħ|h"}
MIN_PAIRS = 15
HOLD = .15
WIN = {"w1": list(range(0, 6)), "w2": list(range(6, 12)), "w3": list(range(12, 18)), "w4": list(range(18, 24))}
FALLBACK_FROZEN = list(range(0, 6))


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
    if len(vals) < 100:
        return [None, None]
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)]


def main():
    items, realcal, scores, genp, outp = sys.argv[1:6]
    for ext in (".txt", ".json", "_layers.json"):
        if Path(outp + ext).exists():
            sys.exit(f"{outp}{ext} exists: refusing to overwrite")
    it = json.load(open(items, encoding="utf-8"))
    rc = json.load(open(realcal, encoding="utf-8"))["cells"]
    gen = json.load(open(genp, encoding="utf-8"))
    R, VC = {}, collections.defaultdict(list)
    for r in json.load(open(scores, encoding="utf-8"))["records"]:
        R[(r["condition"], r["text_id"])] = r
        if r.get("voice_cos") is not None:
            VC[r["condition"]].append(r["voice_cos"])
    conds = [c for c in gen["conditions"] if c != "NOOP"]

    def usable(p):
        if p["contrast"] in NOT_USABLE_ANYWHERE:
            return False
        c = rc.get(f"{p['language']}|{p['contrast']}|medial")
        return bool(c and c.get("usable"))

    def cell(cond, p):
        e, c = R.get((cond, p["edited"])), R.get((cond, p["control"]))
        if e is None or c is None:
            return None
        te, tc = e["targets"].get(str(p["phone_index"]), {}), c["targets"].get(str(p["phone_index"]), {})
        if te.get("status") != "ok" or tc.get("status") != "ok":
            return None
        return (te["scores"][p["contrast"]] > 0, tc["scores"][p["contrast"]] > 0)

    sub = [p for p in it["pairs"] if p.get("sub2x2") and usable(p)]
    core = ["R_host", "R_kab"]
    out = {"schema": "vi-a/1", "prereg": "regression/voice_inv/PREREG_VI_A_20261204.md", "conditions": {}, "readings": [], "notes": []}
    L = []

    # primary pair set: complete in R_host, R_kab and every condition that was generated for every pair it covers;
    # the marked / wrong / D_mark conditions can miss texts without a mapped window -> they get their own pair sets
    MARKISH = {"T_mark", "T_wrong", "D_mark1", "D_mark2"}
    main_conds = [c for c in conds if c not in MARKISH]
    mark_conds = [c for c in conds if c in MARKISH]

    def rows_for(cs):
        rows = []
        for p in sub:
            cells = {c: cell(c, p) for c in cs}
            if all(v is not None for v in cells.values()):
                rows.append({"unit": p["unit"], "contrast": p["contrast"], "cells": cells})
        u = collections.defaultdict(list)
        for r in rows:
            u[r["unit"]].append(r)
        return rows, u

    def d(c):
        return lambda rs: (sum(r["cells"][c][0] for r in rs) - sum(r["cells"][c][1] for r in rs)) / len(rs) if rs else None

    def E(c, ref="R_host"):
        return lambda rs: d(c)(rs) - d(ref)(rs) if rs else None

    def diff(a, b):
        return lambda rs: E(a)(rs) - E(b)(rs) if rs else None

    def rec(c):
        def f(rs):
            den = E("R_kab")(rs)
            return None if den is None or den <= .05 else E(c)(rs) / den
        return f

    holds = lambda v: v["value"] is not None and v["value"] >= HOLD and v["ci95"][0] is not None and v["ci95"][0] > 0

    def stat(fn, units, rows):
        return {"value": round(fn(rows), 3) if rows and fn(rows) is not None else None, "ci95": boot(units, fn)}

    present = [c for c in main_conds if any(k[0] == c for k in R)]
    rows, units = rows_for(present)
    out["n_pairs"], out["n_units"] = len(rows), len(units)
    out["by_contrast"] = dict(collections.Counter(r["contrast"] for r in rows))
    L.append(f"# VI-A voice-gate localisation on the candidate (kab+realign, host tag): {len(rows)} complete pairs, {len(units)} units, {out['by_contrast']}")
    if len(rows) < MIN_PAIRS or "R_host" not in present or "R_kab" not in present:
        out["readings"].append(f"INCONCLUSIVE: {len(rows)} complete pairs < {MIN_PAIRS} or references missing")
    else:
        for c in present:
            hit = sum(r["cells"][c][0] for r in rows) / len(rows)
            fa = sum(r["cells"][c][1] for r in rows) / len(rows)
            s = {"d": round(d(c)(rows), 3), "hit": round(hit, 3), "fa": round(fa, 3), "E": stat(E(c), units, rows),
                 "recovery": stat(rec(c), units, rows),
                 "voice_cos_mean": round(sum(VC[c]) / len(VC[c]), 4) if VC[c] else None}
            out["conditions"][c] = s
        ve = out["conditions"]["R_kab"]["E"]
        p0 = holds(ve)
        L.append(f"  P0 reference voice effect E(R_kab) = d(R_kab) - d(R_host) {ve['value']:+.3f} {ve['ci95']}  -> {'PASS' if p0 else 'FAIL'}")
        L.append("  condition        d      hit   fa    E = d - d(R_host)          recovery = E / E(R_kab)       voice_cos")
        for c in present:
            s = out["conditions"][c]
            L.append(f"  {c:12s} {s['d']:+.3f}  {s['hit']:.2f}  {s['fa']:.2f}  {s['E']['value']:+.3f} {str(s['E']['ci95']):18s} "
                     f"{s['recovery']['value'] if s['recovery']['value'] is not None else float('nan'):+.2f} {str(s['recovery']['ci95']):18s} {s['voice_cos_mean']}")
        # contrasts between conditions
        C = {}
        for a, b in (("T_all", "T_rand"), ("T_floorK", "T_floorH"), ("T_all", "V_all")):
            if a in present and b in present:
                C[f"{a} - {b}"] = stat(diff(a, b), units, rows)
        if not p0:
            out["readings"].append("INCONCLUSIVE: the voice effect does not reproduce under the common-length prompts (P0 fails)")
        else:
            cs = out["conditions"]
            rv = lambda c: cs[c]["recovery"]["value"] if c in cs and cs[c]["recovery"]["value"] is not None else -9
            t_all = holds(cs["T_all"]["E"]) if "T_all" in cs else False
            v_all = holds(cs["V_all"]["E"]) if "V_all" in cs else False
            if t_all and rv("T_all") >= .5:
                out["readings"].append(f"TEXT-PATHWAY: the gate is carried by the text-position states (prefix voice->text integration); T_all recovers {rv('T_all'):.2f} of the voice effect")
            if v_all and rv("V_all") >= .5:
                out["readings"].append(f"DIRECT-VOICE-PATHWAY: generated frames read the gate from the voice-prefix K/V; V_all recovers {rv('V_all'):.2f}")
            if not (t_all and rv("T_all") >= .5) and not (v_all and rv("V_all") >= .5):
                out["readings"].append("NEITHER pathway alone recovers >= .5 of the voice effect (gate needs both, or is non-additive)")
            for fam in ("T", "V"):
                held = [w for w in WIN if f"{fam}_{w}" in cs and holds(cs[f"{fam}_{w}"]["E"])]
                out[f"windows_holding_{fam}"] = held
                allc = f"{fam}_all"
                if len(held) == 1 and allc in cs and cs[allc]["E"]["value"] and cs[f"{fam}_{held[0]}"]["E"]["value"] >= .5 * cs[allc]["E"]["value"]:
                    out["readings"].append(f"{fam}-family LOCALISED in {held[0]} (layers {WIN[held[0]][0]}-{WIN[held[0]][-1]})")
                elif held:
                    out["readings"].append(f"{fam}-family windows holding: {held} (not a single dominant window)")
                elif allc in cs and holds(cs[allc]["E"]):
                    out["readings"].append(f"{fam}-family DISTRIBUTED: the all-layer patch holds, no single 6-layer window does")
            for c in ("RT_all", "RV_all"):  # reciprocal: loss of the Kabyle-voice capability
                if c in cs:
                    lo = stat(lambda rs, c=c: d("R_kab")(rs) - d(c)(rs), units, rows)
                    out.setdefault("reciprocal", {})[c] = lo
                    L.append(f"  reciprocal loss d(R_kab) - d({c}) {lo['value']:+.3f} {lo['ci95']}")
                    if holds(lo):
                        out["readings"].append(f"RECIPROCAL {c}: host-voice {'text-position' if c == 'RT_all' else 'voice-prefix'} states close the gate in the Kabyle-voice run ({lo['value']:+.3f} {lo['ci95']})")
            k = "T_all - T_rand"
            if k in C:
                out["readings"].append(("SPECIFIC: " if holds(C[k]) else "NOT SHOWN SPECIFIC: ") + f"T_all - T_rand {C[k]['value']:+.3f} {C[k]['ci95']}")
            k = "T_floorK - T_floorH"
            if k in C:
                out["readings"].append(("FLOOR-SIGNAL: the floor's Kabyle-voice text states also open the candidate's gate " if holds(C[k]) else
                                        "NO FLOOR-SIGNAL shown: the floor's Kabyle-voice text states do not open the gate ") + f"({C[k]['value']:+.3f} {C[k]['ci95']})")
        out["contrasts"] = C
        for k, v in C.items():
            L.append(f"  {k:24s} {v['value']:+.3f} {v['ci95']}")

    # marked-window conditions (own pair set: texts with a mapped marked and wrong window)
    mpres = [c for c in mark_conds if any(k[0] == c for k in R)]
    if mpres:
        mrows, munits = rows_for(["R_host", "R_kab"] + mpres)
        out["mark_n_pairs"] = len(mrows)
        L.append(f"\n## marked-window conditions ({len(mrows)} complete pairs, {len(munits)} units)")
        if len(mrows) >= MIN_PAIRS:
            out["mark_conditions"] = {}
            for c in ["R_kab"] + mpres:
                s = {"E": stat(E(c), munits, mrows), "voice_cos_mean": round(sum(VC[c]) / len(VC[c]), 4) if VC[c] else None}
                out["mark_conditions"][c] = s
                L.append(f"  {c:10s} E {s['E']['value']:+.3f} {s['E']['ci95']}  voice_cos {s['voice_cos_mean']}")
            if "T_mark" in mpres and "T_wrong" in mpres:
                lc = stat(diff("T_mark", "T_wrong"), munits, mrows)
                out["mark_conditions"]["T_mark - T_wrong"] = lc
                L.append(f"  T_mark - T_wrong {lc['value']:+.3f} {lc['ci95']}")
                m = out["mark_conditions"]
                if holds(m["T_mark"]["E"]) and holds(lc):
                    out["readings"].append("LOCAL: patching the marked segment +-1 opens the gate and the wrong window does not")
                elif holds(m["T_mark"]["E"]):
                    out["readings"].append("NON-LOCAL: the marked window opens the gate but not more than a wrong window")
            host_vc = out["conditions"].get("R_host", {}).get("voice_cos_mean")
            for c in ("D_mark1", "D_mark2"):
                if c in out["mark_conditions"]:
                    s = out["mark_conditions"][c]
                    timbre_ok = host_vc is not None and s["voice_cos_mean"] is not None and s["voice_cos_mean"] >= host_vc - .005
                    if holds(s["E"]):
                        out["readings"].append(f"STEERABLE ({c}): a mean Kabyle-minus-host direction at the marked positions opens the gate"
                                               + (" with host timbre kept (voice_cos within .005)" if timbre_ok else " BUT timbre proxy moved"))
        else:
            out["readings"].append(f"marked-window conditions INCONCLUSIVE: {len(mrows)} pairs < {MIN_PAIRS}")

    # ---- B2 layer choice (pre-registered rule)
    cs = out["conditions"]
    cand = []
    for fam in ("T", "V"):
        for w in WIN:
            c = f"{fam}_{w}"
            if c in cs and holds(cs[c]["E"]):
                cand.append((cs[c]["E"]["value"], w, fam))
    cand.sort(reverse=True)
    chosen = []
    for _, w, _ in cand:
        if w not in chosen:
            chosen.append(w)
    chosen = chosen[:2]
    if chosen:
        frozen = sorted({l for w in chosen for l in WIN[w]})
        why = f"windows whose single-window patch holds, largest E first, at most 2: {chosen} ({cand})"
    else:
        frozen = FALLBACK_FROZEN
        why = "no single window holds (or VI-A inconclusive): fallback = early layers 0-5 frozen (idea 10)"
    lay = {"frozen_layers": frozen, "lora_layers": [l for l in range(24) if l not in frozen], "rule": why}
    out["b2_layers"] = lay
    L.append(f"\nB2 layer choice: freeze {frozen} -> LoRA on {lay['lora_layers']}  ({why})")

    rd = gen.get("meta", {})
    if rd:
        rt = [m["rel_diff_text"] for m in rd.values() if "rel_diff_text" in m]
        rv_ = [m["rel_diff_voice"] for m in rd.values() if "rel_diff_voice" in m]
        if rt:
            out["rel_diff_text_by_layer"] = [round(sum(x[j] for x in rt) / len(rt), 4) for j in range(24)]
            out["rel_diff_voice_by_layer"] = [round(sum(x[j] for x in rv_) / len(rv_), 4) for j in range(24)]
            L.append("descriptive: mean relative |kab - host| of the layer INPUT at text positions, by layer: " + " ".join(f"{v:.3f}" for v in out["rel_diff_text_by_layer"]))
            L.append("descriptive: same at voice positions: " + " ".join(f"{v:.3f}" for v in out["rel_diff_voice_by_layer"]))
    if gen.get("not_generated"):
        L.append("not generated: " + json.dumps([{k: v for k, v in x.items() if k != "text_ids"} for x in gen["not_generated"]], ensure_ascii=False))
    L += ["", "readings:"] + ["  " + x for x in out["readings"]]
    L.append("limits: Kabyle probes validated on Kabyle speech only (host-language readings exploratory); one seed; voice_cos is a coarse log-mel proxy; no listening")
    json.dump(out, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    json.dump(lay, open(outp + "_layers.json", "w"), indent=1)
    open(outp + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("VIA_SUMMARY_DONE")


if __name__ == "__main__":
    main()

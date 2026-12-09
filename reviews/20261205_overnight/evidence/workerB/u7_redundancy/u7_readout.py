"""U7 readout (CPU). Rules pre-registered in regression/u7_redundancy/PREREG_U7_20261204.md (sha in the job log).
usage: u7_readout.py sentinel|full ITEMS_U7.json INLANG_TOKENS.jsonl H1_SCORES.json OUT_PREFIX [--gates G.json ...]
       u7_readout.py s2 U7S2_ITEMS.json TOKENS.jsonl GEN_RESULTS.json OUT_PREFIX     (U7S2, rules in PREREG_U7S2.md)
Systems: base (Mixed23 + own table, the floor), a (kab-40), b (kab+ar-40), c (kab-120), d (kab+ar, Arabic rows without q).
Units: in-language = generated item (both seeds of one item are one unit); panel = host sentence (pair unit)."""
import collections
import json
import random
import sys

ARMS = ["a", "b", "c"]
OPT = ["d"]
NB = 2000


def boot(units, fn, seed=0):
    keys = list(units)
    if len(keys) < 2:
        return [None, None]
    rng, vals = random.Random(seed), []
    for _ in range(NB):
        rows = [r for k in (rng.choice(keys) for _ in keys) for r in units[k]]
        v = fn(rows)
        if v is not None:
            vals.append(v)
    if len(vals) < NB // 2:  # most resamples undefined (too few tokens / pairs): no interval
        return [None, None]
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)]


def rel(x, ci, big=.15, eq=.10):
    """≫ : point >= .15 and lower CI > 0;  ≈ : CI inside [-.10, +.10];  ≪ mirrored; else '?'"""
    if ci[0] is None:
        return "?"
    if x >= big and ci[0] > 0:
        return ">>"
    if x <= -big and ci[1] < 0:
        return "<<"
    if ci[0] >= -eq and ci[1] <= eq:
        return "~"
    return "?"


# ------------------------------------------------------------------ in-language (token-level, unit = item)
def inlang(tok_path, systems):
    T = [json.loads(l) for l in open(tok_path, encoding="utf-8")]
    out = {}
    for role in ("kab_q", "ar_q"):
        for pair in ("q|k", "ħ|χ", "ʕ|ħ", "zˤ|z", "ðˤ|ð"):
            ts = [t for t in T if t["role"] == role and t["pair"] == pair]
            if not ts:
                continue
            units = collections.defaultdict(list)
            for t in ts:
                units[t["item"]].append(t)

            def rate(s, mem):
                return lambda rows: (lambda xs: sum(xs) / len(xs) if xs else None)([t["judged_marked"] for t in rows if t["model"] == s and t["member"] == mem])

            def d(s):
                return lambda rows: (lambda h, f: None if h is None or f is None else h - f)(rate(s, "marked")(rows), rate(s, "plain")(rows))
            cell = {}
            for s in systems:
                allr = [t for t in ts if t["model"] == s]
                if not allr:
                    continue
                cell[s] = {"hit": round(rate(s, "marked")(ts) or 0, 3), "fa": round(rate(s, "plain")(ts) or 0, 3),
                           "n_marked": sum(t["member"] == "marked" for t in allr), "n_plain": sum(t["member"] == "plain" for t in allr)}
                cell[s]["d"] = round(cell[s]["hit"] - cell[s]["fa"], 3)
                if s != "base" and "base" in cell:
                    f = lambda rows, s=s: (lambda x, y: None if x is None or y is None else x - y)(d(s)(rows), d("base")(rows))
                    cell[s]["delta_d_vs_base"] = {"value": round(cell[s]["d"] - cell["base"]["d"], 3), "ci95": boot(units, f)}
                    g = lambda rows, s=s: (lambda x, y: None if x is None or y is None else x - y)(rate(s, "plain")(rows), rate("base", "plain")(rows))
                    cell[s]["delta_fa_vs_base"] = {"value": round(cell[s]["fa"] - cell["base"]["fa"], 3), "ci95": boot(units, g)}
            for x, y in (("b", "a"), ("b", "c"), ("c", "a"), ("b", "d")):
                if x in cell and y in cell:
                    f = lambda rows, x=x, y=y: (lambda p, q: None if p is None or q is None else p - q)(d(x)(rows), d(y)(rows))
                    cell[f"delta_{x}_minus_{y}"] = {"value": round(cell[x]["d"] - cell[y]["d"], 3), "ci95": boot(units, f)}
            out[f"{role}|{pair}"] = cell
    return out


# ------------------------------------------------------------------ panel (H1 protocol, unit = host sentence)
def panel(items_p, scores_p, systems, conds, contrast, roles_filter=None):
    it = json.load(open(items_p, encoding="utf-8"))
    rc = json.load(open("/home/gabriele/fable-upb-staging/regression/reuse_h1/realcal.json", encoding="utf-8"))["cells"]
    R = {}
    for r in json.load(open(scores_p, encoding="utf-8"))["records"]:
        cond = r["condition"].split("~")[1] if "~" in r["condition"] else "host"
        R[(r["system"].replace("+table", ""), cond, r["text_id"])] = r

    def cell(s, c, p):
        e, k = R.get((s, c, p["edited"])), R.get((s, c, p["control"]))
        if e is None or k is None:
            return None
        te, tk = e["targets"].get(str(p["phone_index"]), {}), k["targets"].get(str(p["phone_index"]), {})
        if te.get("status") != "ok" or tk.get("status") != "ok":
            return None
        return (te["scores"][p["contrast"]] > 0, tk["scores"][p["contrast"]] > 0)
    pairs = [p for p in it["pairs"] if p["contrast"] == contrast and rc.get(f"{p['language']}|{contrast}|medial", {}).get("usable")
             and (roles_filter is None or roles_filter(p))]
    rows = []
    for p in pairs:
        cells = {(s, c): cell(s, c, p) for s in systems for c in conds}
        if all(v is not None for v in cells.values()):
            rows.append({"unit": p["unit"], "language": p["language"], "x_source": p["x_source"], "kab_voice": p["kab_voice"], "cells": cells})
    units = collections.defaultdict(list)
    for r in rows:
        units[r["unit"]].append(r)
    d = lambda s, c: (lambda rs: (sum(r["cells"][(s, c)][0] for r in rs) - sum(r["cells"][(s, c)][1] for r in rs)) / len(rs) if rs else None)
    fa = lambda s, c: (lambda rs: sum(r["cells"][(s, c)][1] for r in rs) / len(rs) if rs else None)
    out = {"n_pairs": len(rows), "n_units": len(units), "n_pairs_available": len(pairs), "systems": {}, "contrasts": {}}
    if len(rows) < 15:
        out["status"] = "INCONCLUSIVE: < 15 complete pairs"
        return out, rows
    for s in systems:
        out["systems"][s] = {c: {"d": round(d(s, c)(rows), 3), "ci95": boot(units, d(s, c)),
                                 "hit": round(sum(r["cells"][(s, c)][0] for r in rows) / len(rows), 3), "fa": round(fa(s, c)(rows), 3)} for c in conds}
        if "kab" in conds:
            ve = lambda rs, s=s: d(s, "kab")(rs) - d(s, "host")(rs)
            out["systems"][s]["VE_kab"] = {"value": round(ve(rows), 3), "ci95": boot(units, ve)}
        if "ar" in conds:
            va = lambda rs, s=s: d(s, "ar")(rs) - d(s, "host")(rs)
            out["systems"][s]["VE_ar"] = {"value": round(va(rows), 3), "ci95": boot(units, va)}
    for c in conds:
        for x, y in (("b", "a"), ("b", "c"), ("c", "a"), ("b", "d"), ("a", "base"), ("b", "base"), ("c", "base"), ("d", "base")):
            if x in systems and y in systems:
                f = lambda rs, x=x, y=y, c=c: d(x, c)(rs) - d(y, c)(rs)
                g = lambda rs, x=x, y=y, c=c: fa(x, c)(rs) - fa(y, c)(rs)
                v, ci = round(f(rows), 3), boot(units, f)
                out["contrasts"][f"{c}|{x}-{y}"] = {"delta_d": v, "ci95": ci, "rel": rel(v, ci), "delta_fa": round(g(rows), 3), "delta_fa_ci95": boot(units, g)}
                if c == "host":  # voice-cluster sensitivity: resample Kabyle-voice clusters instead of sentences
                    vc = collections.defaultdict(list)
                    for r in rows:
                        vc[r["kab_voice"]].append(r)
                    out["contrasts"][f"{c}|{x}-{y}"]["ci95_voice_cluster"] = boot(vc, f)
        if "kab" in conds:
            for s in systems:
                if s != "base":
                    did = lambda rs, s=s: (d(s, "kab")(rs) - d(s, "host")(rs)) - (d("base", "kab")(rs) - d("base", "host")(rs))
                    out["contrasts"][f"DID_kab|{s}-base"] = {"value": round(did(rows), 3), "ci95": boot(units, did)}
    return out, rows


# ------------------------------------------------------------------ U7S2 (fresh marked / plain panel; PREREG_U7S2.md)
S2_MARKED, S2_PLAIN = ("kab2_q",), ("kab2_kctx", "kab2_k")


def s2(items_p, tok_p, gen_p, outp):
    """Unit = item = speaker (one item per speaker). Hit = q tokens of marked items; FA (primary) = k tokens of plain-only
    items. Stratified cluster bootstrap: marked and plain units resampled separately, NB resamples, the SAME resample for
    every system (paired). Complete case = scored tokens. All-item sensitivity: expected token set = union over systems of
    scored (item, seed, tok, pair); a system's absent token (no / empty generation, alignment failure) counts as a failure
    (marked -> miss, plain -> false alarm)."""
    its = {i["id"]: i for i in json.load(open(items_p, encoding="utf-8"))["items"]}
    T = [json.loads(l) for l in open(tok_p, encoding="utf-8")]
    systems = [x for x in ["base"] + ARMS + OPT if any(t["model"] == x for t in T)]
    gen = json.load(open(gen_p, encoding="utf-8"))
    gstat = {s: {"records": sum(r["model"] == s for r in gen["records"]), "short_lt_0.2s": sum(r["model"] == s and r["duration_s"] < .2 for r in gen["records"]),
                 "hit_max_frames": sum(r["model"] == s and bool(r["hit_max_frames"]) for r in gen["records"])} for s in systems}
    seeds = gen.get("seeds", [11])
    gstat["expected_per_system"] = len([i for i in its.values() if i["role"] in S2_MARKED + S2_PLAIN]) * len(seeds)

    def cellset(pair, mem_role):  # mem_role: list of (member, roles) admitted
        sc = {}
        for t in T:
            if t["pair"] != pair:
                continue
            role = its[t["item"]]["role"]
            if any(t["member"] == m and role in rs for m, rs in mem_role):
                sc[(t["model"], t["item"], t["seed"], t["tok"], t["member"])] = t["judged_marked"]
        exp = {k[1:] for k in sc}
        return sc, exp

    def build(pair, marked_roles, plain_roles):
        sc, exp = cellset(pair, [("marked", marked_roles), ("plain", plain_roles)])
        U = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0]))  # item -> system -> [hits, n marked scored, FA, n plain scored, hits all-item, FA all-item]
        for (item, seed, tok, mem) in exp:
            for s_ in systems:
                v = sc.get((s_, item, seed, tok, mem))
                c = U[item][s_]
                if mem == "marked":
                    c[1] += v is not None; c[0] += bool(v); c[4] += bool(v)
                else:
                    c[3] += v is not None; c[2] += bool(v); c[5] += (v is None) or bool(v)
        return U, exp

    def metrics(U, mk, pk, s_, allitem):
        hit_n = sum(U[k][s_][4 if allitem else 0] for k in mk)
        hit_d = sum((exp_m[k] if allitem else U[k][s_][1]) for k in mk)
        fa_n = sum(U[k][s_][5 if allitem else 2] for k in pk)
        fa_d = sum((exp_p[k] if allitem else U[k][s_][3]) for k in pk)
        if not hit_d or not fa_d:
            return None
        return hit_n / hit_d, fa_n / fa_d

    out = {"schema": "u7-readout-s2/1", "systems": systems, "generation": gstat, "seeds": seeds}
    rng = random.Random(0)
    U, exp = build("q|k", S2_MARKED, S2_PLAIN)
    mk = sorted(k for k in U if its[k]["role"] in S2_MARKED); pk = sorted(k for k in U if its[k]["role"] in S2_PLAIN)
    exp_m, exp_p = {}, {}
    for (item, seed, tok, mem) in exp:
        if mem == "marked":
            exp_m[item] = exp_m.get(item, 0) + 1
        else:
            exp_p[item] = exp_p.get(item, 0) + 1
    out["units"] = {"marked_items_with_scored_q": len(mk), "plain_items_with_scored_k": len(pk),
                    "marked_tokens_expected": sum(exp_m.values()), "plain_tokens_expected": sum(exp_p.values()),
                    "marked_speakers": len({its[k]["speaker"] for k in mk}), "plain_speakers": len({its[k]["speaker"] for k in pk})}
    res = {}
    for label, allitem in (("complete_case", False), ("all_item", True)):
        pts = {s_: metrics(U, mk, pk, s_, allitem) for s_ in systems}
        bs = []
        for _ in range(NB):
            m_ = [rng.choice(mk) for _ in mk]; p_ = [rng.choice(pk) for _ in pk]
            bs.append({s_: metrics(U, m_, p_, s_, allitem) for s_ in systems})
        r = {"systems": {}, "vs_base": {}, "pairwise": {}}
        for s_ in systems:
            if pts[s_]:
                h_, f_ = pts[s_]
                r["systems"][s_] = {"hit": round(h_, 3), "fa": round(f_, 3), "d": round(h_ - f_, 3)}

        def ci(vals, one_sided=False):
            v = sorted(x for x in vals if x is not None)
            if len(v) < NB // 2:
                return None
            return round(v[int(.95 * len(v)) - 1], 3) if one_sided else [round(v[int(.025 * len(v))], 3), round(v[int(.975 * len(v)) - 1], 3)]

        def dd(x, y, b):
            return None if not b.get(x) or not b.get(y) else (b[x][0] - b[x][1]) - (b[y][0] - b[y][1])

        def dfa(x, y, b):
            return None if not b.get(x) or not b.get(y) else b[x][1] - b[y][1]
        for s_ in systems:
            if s_ == "base" or not pts.get(s_) or not pts.get("base"):
                continue
            r["vs_base"][s_] = {"delta_d": round(dd(s_, "base", pts), 3), "ci95": ci([dd(s_, "base", b) for b in bs]),
                                "delta_fa": round(dfa(s_, "base", pts), 3), "delta_fa_ci95": ci([dfa(s_, "base", b) for b in bs]),
                                "delta_fa_upper95_one_sided": ci([dfa(s_, "base", b) for b in bs], True)}
        for x, y in (("b", "a"), ("c", "a"), ("b", "d"), ("b", "c")):
            if pts.get(x) and pts.get(y):
                r["pairwise"][f"{x}-{y}"] = {"delta_d": round(dd(x, y, pts), 3), "ci95": ci([dd(x, y, b) for b in bs]),
                                             "delta_fa": round(dfa(x, y, pts), 3), "delta_fa_ci95": ci([dfa(x, y, b) for b in bs])}
        res[label] = r
    out["q|k"] = res
    go, why = True, []
    for s_ in ARMS:
        c = res["complete_case"]["vs_base"].get(s_)
        ok = bool(c and c["delta_d"] >= .15 and c["ci95"] and c["ci95"][0] > 0 and c["delta_fa"] <= .15)
        why.append(f"{s_}: delta d {c and c['delta_d']} {c and c['ci95']}  fa rise {c and c['delta_fa']} (one-sided upper95 {c and c['delta_fa_upper95_one_sided']}) -> {'OK' if ok else 'NOT REACHED'}")
        go &= ok
    out["go_rule"] = ("every core arm (a b c), complete case: Kabyle fresh-panel q|k d - base d >= .15 with lower 95% bound > 0, and k "
                      "false-alarm rise (plain-only items) <= .15 (point); one-sided upper bound of the FA rise and the all-item readout reported, not deciding")
    out["go"], out["go_detail"], out["status"] = go, why, ("COMPLETE" if go else "NO_GO")
    # secondary, descriptive (complete case, no intervals): co-occurring k in marked items, plain roles separately, other pairs
    desc = {}
    for pair in ("q|k", "ħ|χ", "ʕ|ħ", "zˤ|z", "ðˤ|ð"):
        for role in S2_MARKED + S2_PLAIN:
            for mem in ("marked", "plain"):
                for s_ in systems:
                    v = [t["judged_marked"] for t in T if t["pair"] == pair and t["model"] == s_ and t["member"] == mem and its[t["item"]]["role"] == role]
                    if v:
                        desc[f"{pair}|{role}|{mem}|{s_}"] = {"rate": round(sum(v) / len(v), 3), "n": len(v)}
    out["descriptive"] = desc
    lines = ["# U7S2 readout (PREREG_U7S2.md; checkpoints = the frozen 1500-step sentinel deltas)",
             f"units: {out['units']}", f"generation: {gstat}"]
    for label in ("complete_case", "all_item"):
        r = res[label]
        lines.append(f"[{label}] " + "  ".join(f"{s_} d {v['d']:+.3f} (hit {v['hit']:.3f} fa {v['fa']:.3f})" for s_, v in r["systems"].items()))
        for s_, v in r["vs_base"].items():
            lines.append(f"   {s_} - base: d {v['delta_d']:+.3f} {v['ci95']}  fa {v['delta_fa']:+.3f} {v['delta_fa_ci95']} upper95(1-sided) {v['delta_fa_upper95_one_sided']}")
        for k, v in r["pairwise"].items():
            lines.append(f"   {k}: d {v['delta_d']:+.3f} {v['ci95']}  fa {v['delta_fa']:+.3f} {v['delta_fa_ci95']}")
    lines += ["GO (COMPLETE)" if go else "NO_GO"] + why
    lines.append("co-occurring k in marked items (original estimand, descriptive): " + json.dumps({s_: desc.get(f"q|k|kab2_q|plain|{s_}") for s_ in systems}))
    lines.append("limits: Kabyle L12 neutral probes (validated on Kabyle speech); one training seed; one core draw; checkpoints at 1500 steps; no listening; "
                 "a GO is reported only and does NOT unlock U7-F-*")
    json.dump(out, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    open(outp + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("U7_READOUT_DONE")


def main():
    if sys.argv[1] == "s2":
        return s2(*sys.argv[2:6])
    mode, items_p, tok_p, h1_p, outp = sys.argv[1:6]
    gates = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--gates"]
    systems = ["base"] + ARMS + OPT
    res = {"schema": "u7-readout/1", "mode": mode, "prereg": "regression/u7_redundancy/PREREG_U7_20261204.md", "readings": []}
    res["inlang"] = inlang(tok_p, systems)
    lines = [f"# U7 {mode} readout"]
    kq = res["inlang"].get("kab_q|q|k", {})
    for role in ("kab_q", "ar_q"):
        c = res["inlang"].get(f"{role}|q|k", {})
        lines.append(f"in-language {role} q|k: " + "  ".join(f"{s} d {c[s]['d']:+.2f} (hit {c[s]['hit']:.2f} fa {c[s]['fa']:.2f})" for s in systems if s in c))
        for s in systems:
            if s in c and "delta_d_vs_base" in c[s]:
                lines.append(f"   {s} - base: d {c[s]['delta_d_vs_base']['value']:+.3f} {c[s]['delta_d_vs_base']['ci95']}  fa {c[s]['delta_fa_vs_base']['value']:+.3f} {c[s]['delta_fa_vs_base']['ci95']}")
    if mode == "sentinel":
        pn, _ = panel(items_p, h1_p, systems, ["host"], "q|k", lambda p: p["x_source"] == "heldout")
        res["panel_host_qk_heldout"] = pn
        go, why = True, []
        for s in ARMS:
            c = kq.get(s, {})
            dd, fa = c.get("delta_d_vs_base"), c.get("delta_fa_vs_base")
            ok = bool(dd and dd["value"] >= .15 and dd["ci95"][0] is not None and dd["ci95"][0] > 0 and fa and fa["value"] <= .15)
            why.append(f"{s}: kab q|k delta d {dd} fa {fa} -> {'OK' if ok else 'NOT REACHED'}")
            go &= ok
        res["go_rule"] = "every core arm (a b c): Kabyle held-out q|k d − base d ≥ .15 with lower 95% bound > 0, and k false-alarm increase ≤ .15"
        res["go"] = go
        res["go_detail"] = why
        res["status"] = "COMPLETE" if go else "NO_GO"
        lines += ["sentinel host-voice q|k panel (held-out units): " + json.dumps(pn.get("systems", {}), ensure_ascii=False),
                  "GO" if go else "NO_GO"] + why
    else:
        pn, rows = panel(items_p, h1_p, systems, ["host", "kab"], "q|k")
        pa, _ = panel(items_p, h1_p, ["base"] + ARMS, ["host", "ar"], "q|k")
        ph, _ = panel(items_p, h1_p, systems, ["host", "kab"], "q|k", lambda p: p["x_source"] == "heldout")
        pz, _ = panel(items_p, h1_p, systems, ["host", "kab"], "zˤ|z")
        res.update({"panel_qk": pn, "panel_qk_arvoice": pa, "panel_qk_heldout_only": ph, "panel_zz_descriptive": pz})
        C = pn.get("contrasts", {})
        ba, bc, ca = C.get("host|b-a"), C.get("host|b-c"), C.get("host|c-a")
        comp = {s: kq.get(s, {}).get("d") for s in ARMS + OPT}
        res["competence_kab_qk_d"] = comp
        low = [s for s in ARMS if comp.get(s) is None or comp[s] < .30]
        g = {}
        for gp in gates:
            gj = json.load(open(gp, encoding="utf-8"))
            for m, r in gj["models"].items():
                g[m] = r["status"]
        res["preserve_gate"] = g
        if low:
            res["readings"].append(f"INCONCLUSIVE for transfer: donor learning insufficient (Kabyle in-donor q|k d < .30) in {low}")
        if ba and bc and ca:
            r_ba, r_bc, r_ca = ba["rel"], bc["rel"], ca["rel"]
            fa_ok = max(ba["delta_fa"], bc["delta_fa"]) <= .05
            donor_ok = (kq.get("b", {}).get("d") or 0) >= max(kq.get("a", {}).get("d") or 0, kq.get("c", {}).get("d") or 0) - .10
            if r_ba == ">>" and r_bc == ">>" and fa_ok and donor_ok:
                res["readings"].append("PRIMARY: b beats the best single-donor arm on unseen (host) voices -> cross-language redundancy makes q|k reusable"
                                       + (" (and c ~ a: speaker count alone does not)" if r_ca == "~" else ""))
            elif r_ca == ">>" and r_bc == "~":
                res["readings"].append("PRIMARY: c ~ b >> a -> speaker diversity suffices")
            elif r_ba == ">>" and r_ca == ">>":
                res["readings"].append("PRIMARY: both b and c beat a; b vs c not separated (" + r_bc + ")")
            elif r_ba == "~" and r_ca == "~":
                res["readings"].append("PRIMARY: all ~ a -> data composition does not unbind the voice gate -> mechanism change (U8 / voice invariance)")
            else:
                res["readings"].append(f"PRIMARY INCONCLUSIVE (b-a {r_ba}, b-c {r_bc}, c-a {r_ca}): more independent items before more training")
            if not fa_ok:
                res["readings"].append("b's host plain false alarm rises > .05 over a / c: a b win is not claimed")
            if not donor_ok:
                res["readings"].append("b's Kabyle in-donor d is > .10 below the best single-donor arm: a lower DID from worse donor d is a loss, not a win")
            if g and g.get("b") == "FAIL" and g.get("a") != "FAIL":
                res["readings"].append("b fails preservation where a does not: b is not allowed to win")
            bd = C.get("host|b-d")
            if bd:
                res["readings"].append(f"secondary b - d (Arabic with vs without q evidence, q dose matched): {bd['delta_d']:+.3f} {bd['ci95']} ({bd['rel']})")
        lines += [f"panel q|k ({pn.get('n_pairs')} pairs / {pn.get('n_units')} units)"]
        for k, v in C.items():
            lines.append(f"  {k}: {json.dumps(v, ensure_ascii=False)}")
        for s, v in pn.get("systems", {}).items():
            lines.append(f"  {s}: {json.dumps(v, ensure_ascii=False)}")
        lines.append("arabic-voice panel: " + json.dumps(pa.get("contrasts", {}), ensure_ascii=False))
        lines.append("held-out-only sensitivity: " + json.dumps({k: v.get("delta_d") for k, v in ph.get("contrasts", {}).items() if k.startswith("host|")}, ensure_ascii=False))
        lines.append(f"preserve gate: {g}")
        res["status"] = "COMPLETE"
    lines += ["", "readings:"] + ["  " + x for x in res["readings"]]
    lines.append("limits: probes validated on Kabyle (all pairs) and native Arabic (q|k ħ|χ ʕ|ħ ʕ|ʁ ðˤ|ð, U6); European host cells calibrated for false alarm on real host speech only; one training seed; one core draw; no listening")
    json.dump(res, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    open(outp + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("U7_READOUT_DONE")


if __name__ == "__main__":
    main()

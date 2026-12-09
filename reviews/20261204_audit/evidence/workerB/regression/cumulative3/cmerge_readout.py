#!/usr/bin/env python3
"""C-MERGE decision readout (CPU). Rule frozen in regression/cumulative3/PREREG_CMERGE.md before any generation.
Deciding cells (prior-contrast retention of the merged model vs the ORIGINAL single acquisition on that language's items):
  Tamil  ɻ|r ɖ|d ʈ|t ɭ|l   ta_acq/ssl_probe_v2 (judged retroflex = p > .5), probe usable only if held-out AUC >= .90;
         cmerge vs ta_orig on ta3_x Tamil items (seen / novel / twin)
  Kabyle q|k ħ|h zˤ|z ðˤ|ð  kab_acq/probe_L12_neutral (judged marked = score > 0), only (pair, position) cells VALIDATED in
         kab_calibration_summary.json; cmerge vs kab_orig on kab1c_x Kabyle items (seen / novel / twin)
  d = hit (marked member judged marked) - FA (plain member judged marked). Unit = item (filename; both seeds in one unit);
  paired cluster bootstrap (2000, seed 0, the SAME resample for both systems). Pass: delta d (cmerge - single) lower 95 %
  >= -.10 AND FA rise (cmerge - single) upper 95 % <= .10. Evaluable: >= 10 units with marked and >= 10 with plain tokens.
  Status: NO_GO if any evaluable deciding cell fails; COMPLETE if all 8 cells are evaluable and pass; INCONCLUSIVE otherwise
  or if the generation parity check failed (comparators not reproduced). Joint non-inferiority over all cells
  (intersection-union) needs no multiplicity adjustment.
Reported, not deciding: missing-as-failure bounds (expected token set = union over cmerge / single / base of located
tokens; absent or unlocated -> marked miss, plain false alarm), speaker-cluster intervals, cmerge - base per cell,
the frozen preservation gate (kab1c_x eval_replay), the frozen adapt_gate run (information only).
Owner follow-up (2026-12-04, before generation; reported, not deciding):
  EOS: per language (Tamil / Kabyle / replay) and system: empty rate (< .2 s or empty transcript), max-frame cap rate,
       mean frames, last-phone match (recogniser's last phone == reference last phone, length marks ignored), paired
       item bootstrap of cmerge - single and cmerge - base;
  confusion: per pair and system the 2x2 table (marked / plain member x judged marked / plain), incl. the ħ|h twins;
  cross-voice access: U7 host-voice held-out q|k panel (unseen host voices; base / kab_orig / cmerge), H1 protocol
       (u7_readout.panel), d per system and paired unit bootstrap of cmerge - kab_orig and cmerge - base;
  per-layer delta diagnostics from the merge audit (norms, cosine, sign conflict).
Outcome wording: a NO_GO is "naive addition fails" (no deciding cell passes) or "naive addition partial" (some pass, some
fail); it is never reported as "merging fails". It triggers the pre-registered fallback ladder (PREREG_CMERGE.md), which
is not queued automatically.
usage: cmerge_readout.py ITEMS.json TA_TOKENS.jsonl KAB_TOKENS.jsonl PROBES_TA.json PARITY.json OUT_PREFIX [--preserve G.json]
       [--adapt A.json] [--audit X.json] [--gen COMBINED_GEN_DIR] [--h1 H1_SCORES.json]"""
import collections, json, random, sys
from pathlib import Path

K = Path.home() / "fable-upb-staging/regression/kab_acq"
NB = 2000
TA_PAIRS = ["ɻ|r", "ɖ|d", "ʈ|t", "ɭ|l"]
KAB_PAIRS = ["q|k", "ħ|h", "zˤ|z", "ðˤ|ð"]
ROLES = {"eval_seen_word", "eval_novel_word", "eval_twin"}


def opt(flag):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else None


def cell(toks, systems, unit_of):
    """toks: dicts with model, filename, seed, tok, member, judged (True/False/None). Returns metrics for systems."""
    sc = {}
    for t in toks:
        if t["model"] in systems:
            sc[(t["model"], t["filename"], t["seed"], t["tok"], t["member"])] = t["judged"]
    exp = {k[1:] for k, v in sc.items() if v is not None}
    U = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0]))
    # per unit per system: hits, n marked scored, FA, n plain scored, hits_all, n marked expected, FA_all, n plain expected
    for (fn, seed, tok, mem) in exp:
        u = unit_of(fn)
        for s in systems:
            v = sc.get((s, fn, seed, tok, mem))
            c = U[u][s]
            if mem == "marked":
                c[0] += bool(v); c[1] += v is not None; c[4] += bool(v); c[5] += 1
            else:
                c[2] += bool(v); c[3] += v is not None; c[6] += (v is None) or bool(v); c[7] += 1
    return U


def rates(U, keys, s, allitem):
    hn = sum(U[k][s][4 if allitem else 0] for k in keys); hd = sum(U[k][s][5 if allitem else 1] for k in keys)
    fn = sum(U[k][s][6 if allitem else 2] for k in keys); fd = sum(U[k][s][7 if allitem else 3] for k in keys)
    return None if not hd or not fd else (hn / hd, fn / fd)


def compare(U, a, b, allitem, seed=0):
    keys = sorted(U)
    pa, pb = rates(U, keys, a, allitem), rates(U, keys, b, allitem)
    if not pa or not pb:
        return None
    rng = random.Random(seed); dd, df = [], []
    for _ in range(NB):
        k = [rng.choice(keys) for _ in keys]
        x, y = rates(U, k, a, allitem), rates(U, k, b, allitem)
        if x and y:
            dd.append((x[0] - x[1]) - (y[0] - y[1])); df.append(x[1] - y[1])
    if len(dd) < NB // 2:
        return None
    dd.sort(); df.sort()
    q = lambda v, p: round(v[min(len(v) - 1, int(p * len(v)))], 3)
    return {"a": a, "b": b, "hit_a": round(pa[0], 3), "fa_a": round(pa[1], 3), "hit_b": round(pb[0], 3), "fa_b": round(pb[1], 3),
            "delta_d": round((pa[0] - pa[1]) - (pb[0] - pb[1]), 3), "delta_d_ci95": [q(dd, .025), q(dd, .975)],
            "delta_fa": round(pa[1] - pb[1], 3), "delta_fa_ci95": [q(df, .025), q(df, .975)]}


def eos_block(gen_dir, singles):
    res = json.load(open(Path(gen_dir) / "results.json")); per = json.load(open(Path(gen_dir) / "per.json"))
    P = {(x["condition"], x["filename"], x["seed"]): x for x in per["items"]}
    rows = collections.defaultdict(dict)  # (group, filename) -> system -> [empty, cap, frames, last_ok] lists
    for r in res["records"]:
        g = "replay" if r["role"] == "eval_replay" else r["language"]
        h = P.get((r["condition"], r["filename"], r["seed"]))
        hyp = (h or {}).get("hyp") or []; ref = (h or {}).get("ref") or []
        strip = lambda x: x.replace("ː", "")
        empty = r["duration_s"] < .2 or not hyp
        last = bool(hyp and ref and strip(hyp[-1]) == strip(ref[-1]))
        rows[(g, r["filename"])].setdefault(r["model"], []).append((empty, bool(r["hit_max_frames"]), r["frames"], last))
    out = {}
    for g, single in (("ta", "ta_orig"), ("kab", "kab_orig"), ("replay", "kab_orig")):
        U = {k[1]: v for k, v in rows.items() if k[0] == g}
        if not U:
            continue
        def m(keys, s_, j):
            v = [x[j] for k in keys for x in U[k].get(s_, [])]
            return sum(v) / len(v) if v else None
        cell = {}
        for s_ in ("base", single, "cmerge"):
            cell[s_] = {"n": sum(len(U[k].get(s_, [])) for k in U), "empty": m(list(U), s_, 0), "cap": m(list(U), s_, 1),
                        "mean_frames": m(list(U), s_, 2), "last_phone_ok": m(list(U), s_, 3)}
            cell[s_] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cell[s_].items()}
        keys = [k for k in U if all(s_ in U[k] for s_ in ("base", single, "cmerge"))]
        rng = random.Random(0)
        for other in (single, "base"):
            for j, nm in ((0, "empty"), (1, "cap"), (3, "last_phone_ok"), (2, "mean_frames")):
                pt = (m(keys, "cmerge", j) or 0) - (m(keys, other, j) or 0)
                bs = []
                for _ in range(1000):
                    kk = [rng.choice(keys) for _ in keys]
                    a_, b_ = m(kk, "cmerge", j), m(kk, other, j)
                    if a_ is not None and b_ is not None:
                        bs.append(a_ - b_)
                bs.sort()
                cell[f"cmerge-{other}|{nm}"] = {"delta": round(pt, 4), "ci95": [round(bs[25], 4), round(bs[974], 4)] if len(bs) > 500 else None}
        out[g] = cell
    return out


def confusion(T, pairs, systems):
    out = {}
    for pair in pairs:
        for s_ in systems:
            c = collections.Counter((t["member"], bool(t["judged"])) for t in T if t["pair"] == pair and t["model"] == s_ and t["judged"] is not None)
            if c:
                out[f"{pair}|{s_}"] = {"marked->marked": c[("marked", True)], "marked->plain": c[("marked", False)],
                                       "plain->marked": c[("plain", True)], "plain->plain": c[("plain", False)]}
    return out


def host_panel(h1_p):
    sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/u7_redundancy"))
    import u7_readout as UR
    items_u7 = str(Path.home() / "fable-upb-staging/regression/u7_redundancy/items_u7.json")
    systems = ["base", "kab_orig", "cmerge"]
    pn, rows = UR.panel(items_u7, h1_p, systems, ["host"], "q|k", lambda p: p["x_source"] == "heldout")
    out = {"n_pairs": pn.get("n_pairs"), "n_units": pn.get("n_units"), "status": pn.get("status", "OK"), "systems": pn.get("systems")}
    if pn.get("status"):
        return out
    units = collections.defaultdict(list)
    for r in rows:
        units[r["unit"]].append(r)
    d = lambda s_: (lambda rs: (sum(r["cells"][(s_, "host")][0] for r in rs) - sum(r["cells"][(s_, "host")][1] for r in rs)) / len(rs) if rs else None)
    for other in ("kab_orig", "base"):
        f = lambda rs, o=other: d("cmerge")(rs) - d(o)(rs)
        out[f"cmerge-{other}"] = {"delta_d": round(f(rows), 3), "ci95": UR.boot(units, f)}
    f = lambda rs: d("kab_orig")(rs) - d("base")(rs)
    out["kab_orig-base"] = {"delta_d": round(f(rows), 3), "ci95": UR.boot(units, f)}
    return out


def main():
    items_p, ta_p, kab_p, pta_p, par_p, outp = sys.argv[1:7]
    items = json.load(open(items_p, encoding="utf-8"))["items"]
    spk = {i["filename"]: i.get("speaker", "") for i in items}
    parity = json.load(open(par_p)) if Path(par_p).exists() else {"status": "MISSING"}
    pta = json.load(open(pta_p))
    usable_ta = {k for k, v in pta.get("probes", {}).items() if v.get("status") == "USABLE"}
    summ = json.load(open(K / "kab_calibration_summary.json", encoding="utf-8"))
    val_pos = {k: {p for p, c in v["cells"].items() if c.get("status") == "validated"} for k, v in summ["pairs"].items()}
    T_ta = [{**t, "judged": None if t["p"] is None else t["p"] > .5} for t in map(json.loads, open(ta_p, encoding="utf-8"))
            if t["role"] in ROLES]
    T_kab = [{**t, "judged": t["judged_marked"]} for t in map(json.loads, open(kab_p, encoding="utf-8")) if t["role"] in ROLES]
    out = {"schema": "cmerge-readout/1", "label": "RESEARCH_ONLY_EOS_LIMITED", "prereg": "regression/cumulative3/PREREG_CMERGE.md",
           "parity": parity.get("status"), "cells": {}, "rule": __doc__.split("Reported")[0].strip()}
    lines = ["# C-MERGE readout (RESEARCH_ONLY_EOS_LIMITED; additive B11 lora4000 + KC t4000 deltas on Mixed23)",
             f"generation parity (u7_gen vs PX wavs): {parity.get('status')} {parity.get('summary', '')}"]
    verdicts = []
    for lang, pairs, T, single in (("ta", TA_PAIRS, T_ta, "ta_orig"), ("kab", KAB_PAIRS, T_kab, "kab_orig")):
        for pair in pairs:
            name = f"{lang}|{pair}"
            if lang == "ta":
                ok_cal = pair in usable_ta
                ts = [t for t in T if t["pair"] == pair]
                cal = "USABLE" if ok_cal else "probe not usable (AUC < .90 or absent)"
            else:
                vp = val_pos.get(pair, set())
                ok_cal = bool(vp)
                ts = [t for t in T if t["pair"] == pair and t.get("position") in vp]
                cal = f"validated positions {sorted(vp)}" if vp else "no validated position"
            systems = ["cmerge", single, "base"]
            U = cell(ts, systems, lambda fn: fn)
            nm = sum(1 for u in U.values() if u["cmerge"][5]); npl = sum(1 for u in U.values() if u["cmerge"][7])
            r = {"calibration": cal, "units": len(U), "units_marked": nm, "units_plain": npl}
            if ok_cal and nm >= 10 and npl >= 10:
                r["vs_single"] = compare(U, "cmerge", single, False)
                r["vs_single_all_item"] = compare(U, "cmerge", single, True)
                r["vs_base"] = compare(U, "cmerge", "base", False)
                r["single_vs_base"] = compare(U, single, "base", False)
                Us = cell(ts, systems, lambda fn: spk.get(fn, fn))
                r["vs_single_speaker_cluster"] = compare(Us, "cmerge", single, False)
                c = r["vs_single"]
                if c is None:
                    r["verdict"] = "INCONCLUSIVE"
                else:
                    r["verdict"] = "PASS" if c["delta_d_ci95"][0] >= -.10 and c["delta_fa_ci95"][1] <= .10 else "FAIL"
            else:
                r["verdict"] = "INCONCLUSIVE"
            verdicts.append(r["verdict"]); out["cells"][name] = r
            c, ca, cb = r.get("vs_single"), r.get("vs_single_all_item"), r.get("vs_base")
            lines.append(f"{name:<9} {r['verdict']:<12} units {r['units']} (marked {nm} plain {npl}) {cal}")
            if c:
                lines.append(f"   cmerge - {single}: d {c['delta_d']:+.3f} {c['delta_d_ci95']}  fa {c['delta_fa']:+.3f} {c['delta_fa_ci95']}"
                             f"   (cmerge hit {c['hit_a']} fa {c['fa_a']}; {single} hit {c['hit_b']} fa {c['fa_b']})")
            if ca:
                lines.append(f"   all-item (missing = failure): d {ca['delta_d']:+.3f} {ca['delta_d_ci95']}  fa {ca['delta_fa']:+.3f} {ca['delta_fa_ci95']}")
            if cb:
                lines.append(f"   cmerge - base: d {cb['delta_d']:+.3f} {cb['delta_d_ci95']}")
    if parity.get("status") != "PASS":
        status = "INCONCLUSIVE"; why = "generation parity not PASS: comparators not reproduced"
    elif "FAIL" in verdicts:
        status = "NO_GO"
        if "PASS" in verdicts:
            out["outcome"] = "NAIVE_ADDITION_PARTIAL"; why = "naive addition partial: some prior contrasts retained, others not (-.10 / +.10 bounds)"
        else:
            out["outcome"] = "NAIVE_ADDITION_FAILS"; why = "naive addition fails: no evaluable prior contrast retained within the -.10 / +.10 bounds"
        why += "; fallback ladder (a)-(d) of PREREG_CMERGE.md applies (not queued automatically)"
    elif all(v == "PASS" for v in verdicts):
        status = "COMPLETE"; out["outcome"] = "NAIVE_ADDITION_PASS"; why = "every prior contrast retained (delta d lower 95 >= -.10, FA rise upper 95 <= .10)"
    else:
        status = "INCONCLUSIVE"; why = "some deciding cells not evaluable"
    out.setdefault("outcome", "NAIVE_ADDITION_" + status)
    out.update(status=status, reason=why)
    for flag, key in (("--preserve", "preserve_gate"), ("--adapt", "adapt_gate_information_only"), ("--audit", "merge_audit")):
        p = opt(flag)
        if p and Path(p).exists():
            j = json.load(open(p))
            out[key] = j if key != "adapt_gate_information_only" else {"status": j.get("status"), "flags": j.get("flags"), "file": p}
    out["confusion"] = {**confusion(T_ta, TA_PAIRS + ["ɳ|n"], ["base", "ta_orig", "cmerge"]),
                        **confusion(T_kab, KAB_PAIRS + ["ħ|χ", "ʕ|ħ", "ʕ|ʁ", "tˤ|t", "sˤ|s"], ["base", "kab_orig", "cmerge"])}
    lines.append("confusion (marked->marked / marked->plain / plain->marked / plain->plain):")
    for k, v in out["confusion"].items():
        if k.split("|")[0] + "|" + k.split("|")[1] in TA_PAIRS + KAB_PAIRS or k.startswith("ħ|"):
            lines.append(f"   {k:<16} {v['marked->marked']:>5} {v['marked->plain']:>5} {v['plain->marked']:>5} {v['plain->plain']:>5}")
    if opt("--gen") and Path(opt("--gen")).exists():
        out["eos"] = eos_block(opt("--gen"), None)
        lines.append("EOS (empty < .2 s or empty transcript; cap; mean frames; last phone == reference last phone):")
        for g, c in out["eos"].items():
            lines.append(f"   [{g}] " + "  ".join(f"{s_}: empty {c[s_]['empty']} cap {c[s_]['cap']} frames {c[s_]['mean_frames']} last {c[s_]['last_phone_ok']} (n {c[s_]['n']})"
                                               for s_ in c if "|" not in s_))
            lines.append("      " + "  ".join(f"{k} {v['delta']:+.4f} {v['ci95']}" for k, v in c.items() if "|" in k and k.split("|")[1] != "mean_frames"))
    if opt("--h1") and Path(opt("--h1")).exists():
        try:
            out["host_voice_qk_panel"] = host_panel(opt("--h1"))
        except Exception as e:  # noqa: BLE001
            out["host_voice_qk_panel"] = {"status": f"FAILED {type(e).__name__}: {e}"}
        lines.append("cross-voice host q|k panel (held-out units, unseen host voices): " + json.dumps(out["host_voice_qk_panel"], ensure_ascii=False))
    else:
        out["host_voice_qk_panel"] = {"status": "NOT_MEASURED"}
    au = out.get("merge_audit", {})
    if au.get("per_layer"):
        lines.append("per-layer delta diagnostics (norm ta / norm kab / cos / sign-conflict): " + "  ".join(
            f"{L}:{v['norm_ta']:.2f}/{v['norm_kab']:.2f}/{v['cos']}/{v['sign_conflict_frac']}" for L, v in au["per_layer"].items()))
    pg = out.get("preserve_gate", {})
    lines += [f"preservation gate (kab1c_x eval_replay, frozen rule; reported): {pg.get('status')} "
              + json.dumps({m: {k: v.get(k) for k in ('status', 'pooled_paired_delta', 'ci95')} for m, v in pg.get('models', {}).items()}),
              f"adapt_gate (information only, never a selector input): {out.get('adapt_gate_information_only', {}).get('status')}",
              f"STATUS {status} ({out.get('outcome')}): {why}",
              "limits: RESEARCH_ONLY_EOS_LIMITED lineage (stock EOS head, known early-stop / duration issues of both parents); probes validated on "
              "Tamil / Kabyle speech only; one merge rule (additive); no listening; never a CUM3 / production input"]
    json.dump(out, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    open(outp + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("CMERGE_READOUT_DONE")


if __name__ == "__main__":
    main()

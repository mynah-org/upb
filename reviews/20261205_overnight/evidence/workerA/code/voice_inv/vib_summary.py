"""VI-B readout (CPU). Pre-registered: regression/voice_inv/PREREG_VI_B_20261204.md.
Inputs: OUT_ROOT/<label>/{h1kv_scores.json, access_probes.json, preserve_results.json} for labels base (floor, Mixed23
table), K1 (existing Kabyle adapter, no retraining), and the arms VD, XS, FZ (whatever exists).
Host-reuse metric: H1KV-x cells on the table path (pair usability, cell judgement and unit bootstrap copied from
regression/reuse_h1kv/h1kv_summary.py); pairs complete in both conditions for EVERY label reported.
In-language: KR4 access hit rate per validated contrast (cell position rule of kab_access_an.py).
Preserve: kab_preserve_an.py (unchanged) on <arm>+table renamed kab+table against base+table -> verdict
"secondary: kab+table vs base+table" (DEGRADED = FAIL).
usage: vib_summary.py OUT_ROOT ITEMS.json REALCAL.json OUT_PREFIX"""
import collections, json, os, random, subprocess, sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"
NOT_USABLE_ANYWHERE = {"ħ|h"}
MIN_PAIRS = 15
HOLD = .15
KV = "hosttag_kabvoice"
ARMS = ["VD", "FZ", "RS", "CC", "XS", "N15"]
REF = {"VD": "K1", "FZ": "K1", "XS": "K1", "RS": "K1", "CC": "RS", "N15": "K1"}  # matched comparator for PARTIAL (CC vs its 1500-step control)
# replication hooks (PREREG_VI_B_CC_REP_20261204.md; unset = unchanged): VIB_REF="CC=K1,..." overrides REF entries;
# VIB_PATH names the evaluation path in the report. A label directory may be a link to another evaluation: the probe
# model name is then read from its source.json ("<label>+table", or "<label>+enc" when it records an encoder).
REF.update(dict(kv.split("=", 1) for kv in os.environ.get("VIB_REF", "").split(",") if kv))
PATH_NOTE = os.environ.get("VIB_PATH", "table path")


def model_name(root, l):
    sp = root / l / "source.json"
    src = json.load(open(sp)) if sp.is_file() else {}
    return f"{src.get('label', l)}+{'enc' if src.get('encoder') else 'table'}"
INLANG = ["ħ|h", "ħ|χ", "ʕ|ħ", "ʕ|ʁ", "q|k", "ðˤ|ð", "zˤ|z"]
REUSED = ["q|k", "zˤ|z"]
MIN_N = 20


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
    root, items, realcal, outp = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    for ext in (".txt", ".json"):
        if Path(outp + ext).exists():
            sys.exit(f"{outp}{ext} exists: refusing to overwrite")
    labels = [l for l in ["base", "K1"] + ARMS if (root / l / "h1kv_scores.json").is_file()]
    it = json.load(open(items, encoding="utf-8"))
    rc = json.load(open(realcal, encoding="utf-8"))["cells"]
    R = {}
    for l in labels:
        for r in json.load(open(root / l / "h1kv_scores.json", encoding="utf-8"))["records"]:
            R[(l, r["condition"], r["text_id"])] = r

    def usable(p):
        if p["contrast"] in NOT_USABLE_ANYWHERE:
            return False
        c = rc.get(f"{p['language']}|{p['contrast']}|medial")
        return bool(c and c.get("usable"))

    def cell(l, cond, p):
        e, c = R.get((l, cond, p["edited"])), R.get((l, cond, p["control"]))
        if e is None or c is None:
            return None
        te, tc = e["targets"].get(str(p["phone_index"]), {}), c["targets"].get(str(p["phone_index"]), {})
        if te.get("status") != "ok" or tc.get("status") != "ok":
            return None
        return (te["scores"][p["contrast"]] > 0, tc["scores"][p["contrast"]] > 0)

    out = {"schema": "vi-b/1", "prereg": "regression/voice_inv/PREREG_VI_B_20261204.md", "labels": labels, "h1kv": {}, "inlang": {}, "preserve": {},
           "arms": {}, "readings": []}
    L = [f"# VI-B voice-invariance training arms ({PATH_NOTE}), labels {labels}"
         + ("" if all(model_name(root, l) == f"{l}+table" for l in labels) else f" -> models {[model_name(root, l) for l in labels]}")]
    if not {"base", "K1"} <= set(labels):
        out["readings"].append("INCONCLUSIVE: baseline labels base / K1 missing")
    rows = []
    for p in it["pairs"]:
        if not (p.get("sub2x2") and usable(p)):
            continue
        cells = {(l, c): cell(l, c, p) for l in labels for c in ("host", KV)}
        if all(v is not None for v in cells.values()):
            rows.append({"unit": p["unit"], "contrast": p["contrast"], "cells": cells})
    units = collections.defaultdict(list)
    for r in rows:
        units[r["unit"]].append(r)
    out["n_pairs"], out["n_units"] = len(rows), len(units)
    L.append(f"H1KV-x host-reuse cells: {len(rows)} complete pairs, {len(units)} units, {dict(collections.Counter(r['contrast'] for r in rows))}")

    def d(l, c):
        return lambda rs: (sum(r["cells"][(l, c)][0] for r in rs) - sum(r["cells"][(l, c)][1] for r in rs)) / len(rs) if rs else None

    def ve(l):
        return lambda rs: d(l, KV)(rs) - d(l, "host")(rs) if rs else None

    def dd(a, b, c="host"):
        return lambda rs: d(a, c)(rs) - d(b, c)(rs) if rs else None

    def dve(a, b):
        return lambda rs: ve(a)(rs) - ve(b)(rs) if rs else None

    st = lambda fn: {"value": round(fn(rows), 3), "ci95": boot(units, fn)}
    holds = lambda v: v["ci95"][0] is not None and v["ci95"][0] > 0
    if len(rows) >= MIN_PAIRS:
        for l in labels:
            s = {c: {"d": round(d(l, c)(rows), 3), "ci95": boot(units, d(l, c)),
                     "hit": round(sum(r["cells"][(l, c)][0] for r in rows) / len(rows), 3),
                     "fa": round(sum(r["cells"][(l, c)][1] for r in rows) / len(rows), 3)} for c in ("host", KV)}
            s["VE"] = st(ve(l))
            if l != "base":
                s["host_minus_floor"] = st(dd(l, "base"))
            if l in ARMS and REF[l] in labels:
                s["host_minus_K1"] = st(dd(l, REF[l]))
                s["VE_minus_K1"] = st(dve(l, REF[l]))
                s["comparator"] = REF[l]
            out["h1kv"][l] = s
            L.append(f"  {l:5s} host d {s['host']['d']:+.3f} {s['host']['ci95']} (hit {s['host']['hit']:.2f} fa {s['host']['fa']:.2f})  "
                     f"kabvoice d {s[KV]['d']:+.3f} (hit {s[KV]['hit']:.2f} fa {s[KV]['fa']:.2f})  VE {s['VE']['value']:+.3f} {s['VE']['ci95']}"
                     + (f"  host-floor {s['host_minus_floor']['value']:+.3f} {s['host_minus_floor']['ci95']}" if "host_minus_floor" in s else "")
                     + (f"  host-{s['comparator']} {s['host_minus_K1']['value']:+.3f} {s['host_minus_K1']['ci95']}  VE-{s['comparator']} {s['VE_minus_K1']['value']:+.3f} {s['VE_minus_K1']['ci95']}" if "host_minus_K1" in s else ""))
    else:
        out["readings"].append(f"INCONCLUSIVE host reuse: {len(rows)} complete pairs < {MIN_PAIRS}")

    # in-language access
    summ = json.load(open(S / "regression/kab_acq/kab_calibration_summary.json"))
    pos_of = {pr: next((q for q in ("*", "medial", "final", "initial") if summ["pairs"].get(pr, {}).get("cells", {}).get(q, {}).get("status") == "validated"), None)
              for pr in INLANG}
    L.append(f"\n## in-language Kabyle access (KR4 items, {PATH_NOTE}): hit (n) / fa per validated contrast")
    for l in labels:
        f = root / l / "access_probes.json"
        if not f.is_file():
            continue
        cells = json.load(open(f))["cells"]
        row = {}
        for pr in INLANG:
            q = pos_of[pr]
            if q is None:
                continue
            want, avoid = pr.split("|")
            mn = model_name(root, l)
            h = cells.get(f"{mn}|{pr}|{want}|{q}|all"); fa = cells.get(f"{mn}|{pr}|{avoid}|{q}|all")
            if h and h.get("n_tokens", 0) >= MIN_N and "rate_judged_marked" in h:
                row[pr] = {"hit": h["rate_judged_marked"], "n": h["n_tokens"], "fa": fa.get("rate_judged_marked") if fa else None}
        out["inlang"][l] = row
        L.append(f"  {l:5s} " + "  ".join(f"{pr} {v['hit']:.2f}({v['n']})/{v['fa'] if v['fa'] is None else round(v['fa'], 2)}" for pr, v in row.items()))

    # preserve
    bp = root / "base" / "preserve_results.json"
    for l in labels:
        if l == "base" or not bp.is_file() or not (root / l / "preserve_results.json").is_file():
            continue
        base = json.load(open(bp)); arm = json.load(open(root / l / "preserve_results.json"))
        recs = [{**r, "model": "base+table"} for r in base["records"]] + [{**r, "model": "kab+table"} for r in arm["records"]]
        mp = root / l / "preserve_merged.json"
        if not mp.exists():
            json.dump({**arm, "pairings": ["base+table", "kab+table"], "records": recs}, open(mp, "w"), ensure_ascii=False)
        pre = str(root / l / "preserve_an")
        if not Path(pre + ".json").exists():
            subprocess.run([sys.executable, str(S / "regression/kab_realign/kab_preserve_an.py"), str(mp), pre], capture_output=True, text=True)
        try:
            v = json.load(open(pre + ".json"))["verdicts"]["secondary: kab+table vs base+table"]
        except Exception as e:  # noqa: BLE001
            v = {"status": "NOT_MEASURED", "error": str(e)[:200]}
        out["preserve"][l] = v
    L.append("\n## preserve (calibrated languages, paired PER vs base+table; rule of KR5): " + json.dumps({k: v.get("status") for k, v in out["preserve"].items()}))

    # arm verdicts (pre-registered)
    k1in = out["inlang"].get("K1", {})
    for a in ARMS:
        if a not in out["h1kv"]:
            continue
        h = out["h1kv"][a]
        k1in = out["inlang"].get(REF[a], {})  # retention reference: K1 for 4000-step arms, RS for CC
        kd = h[KV]["d"]
        ratio_ok = kd > 0 and h["host"]["d"] >= .5 * kd
        floor_ok = holds(h["host_minus_floor"])
        inl = out["inlang"].get(a, {})
        rets = {pr: (inl[pr]["hit"] / k1in[pr]["hit"]) if pr in inl and pr in k1in and k1in[pr]["hit"] > 0 else None for pr in INLANG}
        vals = [v for v in rets.values() if v is not None]
        mean_ret = sum(inl[pr]["hit"] for pr in INLANG if pr in inl and pr in k1in) / max(1e-9, sum(k1in[pr]["hit"] for pr in INLANG if pr in inl and pr in k1in)) if vals else None
        inl_ok = mean_ret is not None and mean_ret >= .8 and all(rets.get(pr) is not None and rets[pr] >= .8 for pr in REUSED)
        pv = out["preserve"].get(a, {}).get("status", "NOT_MEASURED")
        pres_ok = pv in ("PRESERVED", "INCONCLUSIVE")
        better = holds(h["host_minus_K1"]) if "host_minus_K1" in h else False
        gate_less = "VE_minus_K1" in h and h["VE_minus_K1"]["ci95"][1] is not None and h["VE_minus_K1"]["ci95"][1] < 0
        if ratio_ok and floor_ok and inl_ok and pres_ok:
            verdict = "SUCCESS: voice-invariant reuse (host d >= .5 x Kabyle-voice d, > floor, in-language retained, preserve not FAIL)"
        elif mean_ret is None or pv == "NOT_MEASURED":
            verdict = "INCONCLUSIVE: a gate input is missing"
        elif not inl_ok or pv == "DEGRADED":
            verdict = "FAIL (cost): " + ("in-language access not retained " if not inl_ok else "") + ("preserve DEGRADED" if pv == "DEGRADED" else "")
        elif better or gate_less:
            verdict = f"PARTIAL: host reuse improved vs {REF[a]} / gate reduced, success criterion not met"
        else:
            verdict = f"NOT SUPPORTED: no host-reuse gain vs {REF[a]}"
        out["arms"][a] = {"ratio_ok": ratio_ok, "floor_ok": floor_ok, "inlang_ret_mean": None if mean_ret is None else round(mean_ret, 3),
                          "inlang_ret": {k: None if v is None else round(v, 3) for k, v in rets.items()}, "inlang_ok": inl_ok, "preserve": pv,
                          "host_gain_vs_K1_holds": better, "gate_reduced_vs_K1": gate_less, "verdict": verdict}
        out["readings"].append(f"{a}: {verdict}")
        L.append(f"\n{a}: ratio host/kab {h['host']['d']:+.3f}/{kd:+.3f} ok={ratio_ok}; host-floor ok={floor_ok}; in-language retention "
                 f"{out['arms'][a]['inlang_ret_mean']} (q|k {out['arms'][a]['inlang_ret'].get('q|k')}, zˤ|z {out['arms'][a]['inlang_ret'].get('zˤ|z')}) ok={inl_ok}; "
                 f"preserve {pv}; host gain vs K1 {better}; gate reduced vs K1 {gate_less}\n   -> {verdict}")
    # absolute endpoints / donor-competence floor / decomposition (PREREG_VI_B_CC_REP_20261204.md A1; reported, not deciding)
    xrefs = [r for r in os.environ.get("VIB_EXTRA_REFS", "").split(",") if r]
    if xrefs and len(rows) >= MIN_PAIRS:
        out["endpoints"] = {}
        L.append("\n## absolute endpoints vs references (paired same pairs, unit bootstrap; reported, not deciding)")
        ind = lambda l, pr: (None if pr not in out["inlang"].get(l, {}) or out["inlang"][l][pr]["fa"] is None
                             else round(out["inlang"][l][pr]["hit"] - out["inlang"][l][pr]["fa"], 3))
        for a in [x for x in ARMS if x in out["h1kv"]]:
            ea = {"host_d": out["h1kv"][a]["host"]["d"], "kabvoice_d": out["h1kv"][a][KV]["d"], "inlang_d": {pr: ind(a, pr) for pr in REUSED}, "vs": {}}
            for r in [x for x in xrefs if x in out["h1kv"] and x != a]:
                v = {"d_host": st(dd(a, r, "host")), "d_kabvoice": st(dd(a, r, KV)), "d_VE": st(dve(a, r)),
                     "inlang_d_diff": {pr: (None if None in (ind(a, pr), ind(r, pr)) else round(ind(a, pr) - ind(r, pr), 3)) for pr in REUSED}}
                ea["vs"][r] = v
                L.append(f"  {a} - {r}: host d {v['d_host']['value']:+.3f} {v['d_host']['ci95']}  Kabyle-voice d {v['d_kabvoice']['value']:+.3f} {v['d_kabvoice']['ci95']}  "
                         f"VE {v['d_VE']['value']:+.3f} {v['d_VE']['ci95']}  in-language d diff {v['inlang_d_diff']}")
            if "K1" in out["h1kv"] and a != "K1":
                k = out["h1kv"]["K1"]; vk = ea["vs"].get("K1")
                floor = {"kabvoice_d_ratio_vs_K1": None if k[KV]["d"] <= 0 else round(ea["kabvoice_d"] / k[KV]["d"], 3),
                         "inlang_d_ratio_vs_K1": {pr: (None if not ind("K1", pr) or ind(a, pr) is None else round(ind(a, pr) / ind("K1", pr), 3)) for pr in REUSED}}
                floor["met"] = (floor["kabvoice_d_ratio_vs_K1"] is not None and floor["kabvoice_d_ratio_vs_K1"] >= .8
                                and all(x is not None and x >= .8 for x in floor["inlang_d_ratio_vs_K1"].values()))
                gain = vk is not None and vk["d_host"]["ci95"][0] is not None and vk["d_host"]["ci95"][0] > 0
                loss = vk is not None and vk["d_kabvoice"]["ci95"][1] is not None and vk["d_kabvoice"]["ci95"][1] < 0
                dec = ("host gain with donor-voice competence kept (smaller gap from the host side)" if gain and not loss else
                       "gap closed by LOSING donor-voice competence (no host gain vs K1)" if loss and not gain else
                       "mixed: host gain AND donor-voice loss vs K1" if gain and loss else "no host gain and no donor-voice loss shown vs K1")
                ea["donor_floor"] = floor; ea["decomposition_vs_K1"] = dec
                L.append(f"  {a}: donor-competence floor (>= .8 x K1 on Kabyle-voice d and in-language q|k / zˤ|z d) "
                         f"{'MET' if floor['met'] else 'NOT MET'} {floor}; decomposition vs K1: {dec}")
            out["endpoints"][a] = ea
    L += ["", "readings:"] + ["  " + x for x in out["readings"]]
    L.append("limits: Kabyle probes validated on Kabyle speech only (host-language readings exploratory); one seed per arm; table path only "
             "(the realigned-encoder path needs a realignment per arm); no listening" if PATH_NOTE == "table path" else
             f"limits: Kabyle probes validated on Kabyle speech only (host-language readings exploratory); {PATH_NOTE}; REF {REF}; no listening")
    json.dump(out, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    open(outp + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("VIB_SUMMARY_DONE")


if __name__ == "__main__":
    main()

"""U2 readout (CPU, stdlib). Pre-registered: regression/reuse_u2/PREREG_U2_20261204.md. Bootstrap / pair logic copied from
reuse_h1kv/h1kv_summary.py (usable host cell from realcal, ħ|h never usable, pairs complete in every cell, 2000 resamples
over units, seed 0). Prompt kinds per pair (all host language tag):
  host  = host voice intact        (H1_scores, condition host)
  KV    = Kabyle voice intact      (H1KV_scores + H1KVX_scores, condition hosttag_kabvoice)
  sH/sK = host / Kabyle voice, 40-80 ms segment scramble (U2_scores, scr_hostvoice / scr_kabvoice)
  fH/fK = the same at 15-25 ms (fine_hostvoice / fine_kabvoice; secondary, descriptive)
Primary systems: candidate c = kab+realign, floor f = base+upb, on pairs complete in all 8 cells {c,f} x {host,KV,sH,sK}.
  VE_int(s) = d(s,KV) - d(s,host);   VE_scr(s) = d(s,sK) - d(s,sH)
  P0  (effect to decompose):   VE_int(c) >= .15 with lower 95 % > 0
  SPK (speaker without phonetic sequence, beyond floor) = VE_scr(c) - VE_scr(f)
  CNT (what the intact Kabyle content adds; within candidate, both cells Kabyle-voiced) = d(c,KV) - d(c,sK)
  HPR (host-prompt content suppresses the phone; within candidate, both cells host-voiced) = d(c,sH) - d(c,host)
  (AMENDED before generation, see PREREG: the floor-controlled 4-cell versions CNT_did / HPR_did are reported as
   descriptive; with ~85 pairs their 95 % half-width is ~.2, so an 'absent' criterion could never be met.)
Readings ('holds' = point >= .15 and lower 95 % > 0):
  gate: < 15 complete pairs, or M1 / M2 (prompt checks, u2_manip) FAIL for the coarse level, or M3 FAIL -> INCONCLUSIVE.
  P0 fails -> "INCONCLUSIVE: no voice effect to decompose on this set" (all terms still printed).
  BOTH: SPK and CNT hold.  SPEAKER: SPK holds, CNT does not (CNT interval printed: not excluded).
  CONTENT/ACCENT: CNT holds and lower 95 % of SPK <= 0.  otherwise INCONCLUSIVE (intervals named).
  HOST-PRIOR: HPR holds (reported in addition to any of the above).
  M3 (the generated voice follows the scrambled prompt's speaker): share of candidate AND floor texts where
     voice_cos(sK output, host real recording) < voice_cos(sH output, host real recording) >= .70.
  Floor drift (descriptive flag): any |d(f,k) - d(f,host)| with a 95 % interval excluding 0 and point >= .15.
  Secondary, descriptive only (host fine-level M2 FAILED before generation): SPK_fine = VE_fine(c) - VE_fine(f) on pairs
  complete in {c,f} x {host,KV,fH,fK}; table (kab+table) and replay (kab+realign_replay) VE_scr on their own complete sets.
usage: u2_summary.py ITEMS_X.json REALCAL.json MANIP.json OUT_PREFIX SCORES.json [SCORES.json ...]"""
import collections
import json
import random
import sys

NOT_USABLE_ANYWHERE = {"ħ|h"}
MIN_PAIRS = 15
C, F = "kab+realign", "base+upb"
KIND = {"host": "host", "KV": "hosttag_kabvoice", "sH": "scr_hostvoice", "sK": "scr_kabvoice", "fH": "fine_hostvoice", "fK": "fine_kabvoice"}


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
    items, realcal, manip, outp = sys.argv[1:5]
    it = json.load(open(items, encoding="utf-8"))
    rc = json.load(open(realcal, encoding="utf-8"))["cells"]
    mp = json.load(open(manip, encoding="utf-8"))
    R = {}
    for f in sys.argv[5:]:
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

    def rows_for(systems, kinds):
        rows = []
        for p in sub:
            cells = {(s, k): cell(s, KIND[k], p) for s in systems for k in kinds}
            if all(v is not None for v in cells.values()):
                rows.append({"unit": p["unit"], "contrast": p["contrast"], "p": p, "cells": cells})
        units = collections.defaultdict(list)
        for r in rows:
            units[r["unit"]].append(r)
        return rows, units

    def d(s, k):
        return lambda rs: (sum(r["cells"][(s, k)][0] for r in rs) - sum(r["cells"][(s, k)][1] for r in rs)) / len(rs) if rs else None

    def ve(s, a, b):
        return lambda rs: d(s, a)(rs) - d(s, b)(rs) if rs else None

    def dd(f1, f2):
        return lambda rs: f1(rs) - f2(rs) if rs else None

    def stat(fn, units, rows):
        return {"value": round(fn(rows), 3), "ci95": boot(units, fn)}

    holds = lambda x: x["value"] >= .15 and x["ci95"][0] is not None and x["ci95"][0] > 0
    absent = lambda x: x["ci95"][1] is not None and x["ci95"][1] < .15
    out = {"schema": "u2/1", "prereg": "regression/reuse_u2/PREREG_U2_20261204.md", "readings": [], "manip": {}, "cells": {}, "terms": {}}
    L = []
    # manipulation checks M1 / M2 (prompt level, before generation)
    g = mp["groups"]
    m12 = all(g[x]["scr"]["M1_content_destroyed"] and g[x]["scr"]["M2_timbre_proxy_kept"] for x in ("kab", "host"))
    out["manip"]["M1M2_coarse"] = m12
    rows, units = rows_for([C, F], ["host", "KV", "sH", "sK"])
    out["n_pairs"], out["n_units"] = len(rows), len(units)
    out["by_contrast"] = dict(collections.Counter(r["contrast"] for r in rows))
    L.append(f"# U2 prompt decomposition ({len(rows)} complete pairs, {len(units)} units, {out['by_contrast']}); host tag throughout")
    gate = []
    if len(rows) < MIN_PAIRS:
        gate.append(f"{len(rows)} complete pairs < {MIN_PAIRS}")
    if not m12:
        gate.append("prompt manipulation check M1/M2 failed at the coarse level")
    # M3: the generated voice follows the scrambled prompt
    m3 = {}
    for s in (C, F):
        tids = sorted({t for r in rows for t in (r["p"]["edited"], r["p"]["control"])})
        ok = [R[(s, KIND["sK"], t)].get("voice_cos") < R[(s, KIND["sH"], t)].get("voice_cos") for t in tids
              if R.get((s, KIND["sK"], t), {}).get("voice_cos") is not None and R.get((s, KIND["sH"], t), {}).get("voice_cos") is not None]
        ok_i = [R[(s, KIND["KV"], t)].get("voice_cos") < R[(s, KIND["host"], t)].get("voice_cos") for t in tids
                if R.get((s, KIND["KV"], t), {}).get("voice_cos") is not None and R.get((s, KIND["host"], t), {}).get("voice_cos") is not None]
        m3[s] = {"scrambled_rate": round(sum(ok) / len(ok), 3) if ok else None, "n": len(ok),
                 "intact_rate_reference": round(sum(ok_i) / len(ok_i), 3) if ok_i else None}
    out["manip"]["M3"] = m3
    m3ok = all(v["scrambled_rate"] is not None and v["scrambled_rate"] >= .70 for v in m3.values())
    out["manip"]["M3_pass"] = m3ok
    if not m3ok:
        gate.append("M3 failed: the generated voice does not follow the scrambled Kabyle prompt")
    L.append(f"  manipulation: M1/M2 coarse {'PASS' if m12 else 'FAIL'}; M3 {'PASS' if m3ok else 'FAIL'} {json.dumps(m3)}")
    if len(rows) >= 2:
        for s in (C, F):
            for k in ("host", "KV", "sH", "sK"):
                x = stat(d(s, k), units, rows)
                x["hit"] = round(sum(r["cells"][(s, k)][0] for r in rows) / len(rows), 3)
                x["fa"] = round(sum(r["cells"][(s, k)][1] for r in rows) / len(rows), 3)
                out["cells"][f"{s}|{k}"] = x
                L.append(f"  {s:12s} {k:4s} d {x['value']:+.3f} {x['ci95']}  hit {x['hit']:.2f} fa {x['fa']:.2f}")
        T = out["terms"]
        T["VE_int_c"] = stat(ve(C, "KV", "host"), units, rows)
        T["VE_int_f"] = stat(ve(F, "KV", "host"), units, rows)
        T["DID_int"] = stat(dd(ve(C, "KV", "host"), ve(F, "KV", "host")), units, rows)
        T["VE_scr_c"] = stat(ve(C, "sK", "sH"), units, rows)
        T["VE_scr_f"] = stat(ve(F, "sK", "sH"), units, rows)
        T["SPK"] = stat(dd(ve(C, "sK", "sH"), ve(F, "sK", "sH")), units, rows)
        T["CNT"] = stat(ve(C, "KV", "sK"), units, rows)
        T["HPR"] = stat(ve(C, "sH", "host"), units, rows)
        T["CNT_did_descriptive"] = stat(dd(ve(C, "KV", "sK"), ve(F, "KV", "sK")), units, rows)
        T["HPR_did_descriptive"] = stat(dd(ve(C, "sH", "host"), ve(F, "sH", "host")), units, rows)
        for k in ("KV", "sH", "sK"):
            T[f"floor_drift_{k}"] = stat(ve(F, k, "host"), units, rows)
        for k, v in T.items():
            L.append(f"  {k:16s} {v['value']:+.3f} {v['ci95']}")
        drift = [k for k in ("KV", "sH", "sK") if abs(T[f"floor_drift_{k}"]["value"]) >= .15 and
                 (T[f"floor_drift_{k}"]["ci95"][0] > 0 or T[f"floor_drift_{k}"]["ci95"][1] < 0)]
        out["floor_drift"] = drift
        if gate:
            out["readings"].append("INCONCLUSIVE: " + "; ".join(gate))
        elif not holds(T["VE_int_c"]):
            out["readings"].append(f"INCONCLUSIVE: no voice effect to decompose on this set (VE_int candidate {T['VE_int_c']})")
        else:
            spk, cnt = T["SPK"], T["CNT"]
            if holds(spk) and holds(cnt):
                out["readings"].append("BOTH: speaker (without phonetic sequence) and intact Kabyle content each add to the gate")
            elif holds(spk):
                out["readings"].append(f"SPEAKER: the gate survives destroying the prompt's phonetic sequence (speaker / voice quality / segment-level cues); content contribution not detected, not excluded: CNT {cnt}")
            elif holds(cnt) and spk["ci95"][0] is not None and spk["ci95"][0] <= 0:
                out["readings"].append("CONTENT/ACCENT: the gate needs the intact Kabyle prompt content (phonetic priming / accent); no speaker effect detected without it")
            else:
                out["readings"].append(f"INCONCLUSIVE: SPK {spk}, CNT {cnt}")
        if not gate and holds(T["HPR"]):
            out["readings"].append("HOST-PRIOR: scrambling the host prompt raises the candidate's d (host prompt content suppresses the phone); floor-controlled version in HPR_did_descriptive")
        if drift:
            out["readings"].append(f"FLAG floor drift in {drift}: probe / voice bias moves the floor; readings rely on the difference-in-differences")
        # secondary, descriptive
        sec = {}
        rf, uf = rows_for([C, F], ["host", "KV", "fH", "fK"])
        if len(rf) >= MIN_PAIRS:
            sec["SPK_fine"] = dict(stat(dd(ve(C, "fK", "fH"), ve(F, "fK", "fH")), uf, rf), n_pairs=len(rf))
            sec["VE_fine_c"] = stat(ve(C, "fK", "fH"), uf, rf)
        for s in ("kab+table", "kab+realign_replay"):
            rs, us = rows_for([s], ["host", "KV", "sH", "sK"])
            if len(rs) >= MIN_PAIRS:
                sec[f"{s}|VE_int"] = dict(stat(ve(s, "KV", "host"), us, rs), n_pairs=len(rs))
                sec[f"{s}|VE_scr"] = stat(ve(s, "sK", "sH"), us, rs)
        out["secondary_descriptive"] = sec
        for k, v in sec.items():
            L.append(f"  [descriptive] {k:28s} {v['value']:+.3f} {v['ci95']}" + (f" n={v['n_pairs']}" if "n_pairs" in v else ""))
    else:
        out["readings"].append("INCONCLUSIVE: " + "; ".join(gate or ["no complete pairs"]))
    L += ["", "readings:"] + ["  " + x for x in out["readings"]]
    L.append("limits: Kabyle probes validated on Kabyle speech only (cross-language exploratory); timbre check is a log-mel proxy "
             "(no speaker-verification model); 40-80 ms segments keep segment-level accent cues; one seed; no listening")
    json.dump(out, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    open(outp + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("U2_SUMMARY_DONE")


if __name__ == "__main__":
    main()

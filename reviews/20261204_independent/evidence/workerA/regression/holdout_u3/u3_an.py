"""U3 (= Q5) readout (CPU, seconds; stdlib). Pre-registered: regression/holdout_u3/PREREG_U3_20261204.md (rule copied below,
fixed before any U3 generation). Inputs: KR1 probe cells (floor kab+upb = released encoder on the adapted backbone), KR4 probe cells (ceiling
kab+realign = KR2, kab+realign_replay) and U3 probe cells (kab+ho, kab+sh, kab+ne); same 300 Kabyle items, prompts, seed 11, scorer.
Held-out phone: ðˤ (ðˤ|ð, first validated cell among *, medial, final, initial -> medial). Seen-emphatic sanity: zˤ|z.
d = hit (ðˤ judged ðˤ) - fa (plain ð judged ðˤ). The hit and fa cells come from different tokens, so
se(d) = sqrt(se_hit^2 + se_fa^2) with se from each cell's item-bootstrap 95 % interval (width / 3.92); 95 % = d +- 1.96 se.
Rule:
  preconditions (else INCONCLUSIVE): validated cell; >= 20 tokens in each hit and fa cell used; ceiling d_C >= .5;
    held-out arm learned the TRAINED emphatics: d_HO(zˤ|z) >= .5 x d_C(zˤ|z).
  COMPOSITIONAL: d_HO >= .5 x d_C, lower 95 % of (d_HO - d_F) > 0, and upper 95 % of d_SH < .5 x d_C.
  PARTIAL:       lower 95 % of (d_HO - d_F) > 0, d_HO < .5 x d_C, upper 95 % of d_SH < .5 x d_C.
  MEMORISATION:  upper 95 % of d_HO < .5 x d_C and upper 95 % of (d_HO - d_F) < .15.
  CONTROL_FAILED (-> INCONCLUSIVE): d_SH >= .5 x d_C (the shuffled mapping reaches the phone: access not via features).
  otherwise INCONCLUSIVE (interval named).
  secondary (no-emphatic arm ne, only if present): d_NE >= .5 x d_C with lower (d_NE - d_F) > 0 -> "access does not need
    the pharyngealized column trained by other emphatics"; upper d_NE < .5 x d_C -> "column-specific"; else not decided.
usage: u3_an.py OUT_PREFIX DATA_AUDIT.json PROBES.json [PROBES.json ...]   (KR1, KR4, U3; later files win on equal keys)"""
import json, math, sys
from pathlib import Path

K = Path.home() / "fable-upb-staging/regression/kab_acq"
MIN_N = 20
ARMS = {"C": "kab+realign", "F": "kab+upb", "R": "kab+realign_replay", "HO": "kab+ho", "SH": "kab+sh", "NE": "kab+ne"}


def main():
    pre, aud, probe_files = sys.argv[1], sys.argv[2], sys.argv[3:]
    audit = json.load(open(aud)) if Path(aud).exists() else None
    for ext in (".txt", ".json"):
        if Path(pre + ext).exists():
            sys.exit(f"{pre}{ext} exists: refusing to overwrite")
    cells = {}
    for p in probe_files:
        cells.update(json.load(open(p, encoding="utf-8"))["cells"])
    summ = json.load(open(K / "kab_calibration_summary.json", encoding="utf-8"))

    def pos(pr):
        cc = summ["pairs"].get(pr, {}).get("cells", {})
        return next((q for q in ("*", "medial", "final", "initial") if cc.get(q, {}).get("status") == "validated"), None)

    def rate(m, pr, member, nov="all"):
        q = pos(pr)
        if q is None:
            return None
        want, avoid = pr.split("|")
        c = cells.get("|".join((m, pr, want if member == "marked" else avoid, q, nov)))
        if not c or "rate_judged_marked" not in c:
            return None
        lo, hi = c["ci95"]
        return {"rate": c["rate_judged_marked"], "se": max((hi - lo) / 3.92, 1e-6), "n": c["n_tokens"]}

    def d(arm, pr, nov="all"):
        h, f = rate(ARMS[arm], pr, "marked", nov), rate(ARMS[arm], pr, "plain", nov)
        if not h or not f:
            return None
        v, se = h["rate"] - f["rate"], math.hypot(h["se"], f["se"])
        return {"d": round(v, 3), "se": round(se, 4), "ci95": [round(v - 1.96 * se, 3), round(v + 1.96 * se, 3)], "hit": h["rate"], "fa": f["rate"],
                "n_hit": h["n"], "n_fa": f["n"]}

    def diff(a, b):
        if not a or not b:
            return None
        v, se = a["d"] - b["d"], math.hypot(a["se"], b["se"])
        return {"d": round(v, 3), "ci95": [round(v - 1.96 * se, 3), round(v + 1.96 * se, 3)]}

    PR, SEEN = "ðˤ|ð", "zˤ|z"
    T = {a: d(a, PR) for a in ARMS}
    Tz = {a: d(a, SEEN) for a in ARMS}
    Tn = {a: d(a, PR, "novel_word") for a in ARMS}
    out = {"schema": "u3-holdout/1", "prereg": "regression/holdout_u3/PREREG_U3_20261204.md", "pair": PR, "cell": pos(PR), "seen_pair": SEEN,
           "table": T, "table_seen": Tz, "table_novel_word": Tn, "data_audit": audit, "verdict": None, "reasons": [], "secondary": None}
    C, F, HO, SH, NE = (T[a] for a in ("C", "F", "HO", "SH", "NE"))
    reasons = []
    if pos(PR) is None:
        reasons.append("no validated cell for ðˤ|ð")
    for a in ("C", "F", "HO", "SH"):
        x = T[a]
        if x is None or x["n_hit"] < MIN_N or x["n_fa"] < MIN_N:
            reasons.append(f"{ARMS[a]}: missing or < {MIN_N} tokens")
    if C and C["d"] < .5:
        reasons.append(f"ceiling d {C['d']} < .5")
    zc, zh = Tz["C"], Tz["HO"]
    if not zc or not zh or zc["n_hit"] < MIN_N or zh["n_hit"] < MIN_N:
        reasons.append("seen-emphatic sanity (zˤ|z) not measurable")
    elif zh["d"] < .5 * zc["d"]:
        reasons.append(f"held-out arm did not learn the trained emphatic zˤ (d {zh['d']} < .5 x {zc['d']})")
    if reasons:
        out["verdict"] = "INCONCLUSIVE"
    else:
        half = .5 * C["d"]
        hf = diff(HO, F)
        out["ho_minus_floor"] = hf
        out["half_ceiling"] = round(half, 3)
        if SH["d"] >= half:
            out["verdict"] = "INCONCLUSIVE"
            reasons.append(f"CONTROL_FAILED: shuffled arm d {SH['d']} >= .5 x ceiling {half:.3f}")
        elif HO["d"] >= half and hf["ci95"][0] > 0 and SH["ci95"][1] < half:
            out["verdict"] = "COMPOSITIONAL"
        elif hf["ci95"][0] > 0 and HO["d"] < half and SH["ci95"][1] < half:
            out["verdict"] = "PARTIAL"
        elif HO["ci95"][1] < half and hf["ci95"][1] < .15:
            out["verdict"] = "MEMORISATION"
        else:
            out["verdict"] = "INCONCLUSIVE"
            reasons.append(f"intervals: d_HO {HO['ci95']}, d_HO-d_F {hf['ci95']}, d_SH {SH['ci95']}, half ceiling {half:.3f}")
        if NE and NE["n_hit"] >= MIN_N and NE["n_fa"] >= MIN_N:
            nf = diff(NE, F)
            if NE["d"] >= half and nf["ci95"][0] > 0:
                out["secondary"] = "no-emphatic arm also reaches ðˤ: access does not need the pharyngealized column trained by other emphatics"
            elif NE["ci95"][1] < half:
                out["secondary"] = "no-emphatic arm stays below half ceiling: access is specific to the column trained by other emphatics"
            else:
                out["secondary"] = "no-emphatic arm not decided (intervals)"
            out["ne_minus_floor"] = nf
        else:
            out["secondary"] = "no-emphatic arm not available"
    out["reasons"] = reasons
    L = [f"# U3 (= Q5) held-out emphatic composition: {PR} (cell {pos(PR)}), calibrated L12 probes, Kabyle held-out speakers",
         "  arm                    d = hit - fa [95 %]           hit   fa   (n hit / n fa)   | zˤ|z d (seen emphatic) | novel-word d"]
    for a in ARMS:
        x, z, nv = T[a], Tz[a], Tn[a]
        fx = "-" if not x else f"{x['d']:+.3f} {x['ci95']}  {x['hit']:.2f} {x['fa']:.2f} ({x['n_hit']}/{x['n_fa']})"
        fz = "-" if not z else f"{z['d']:+.3f}"
        fn = "-" if not nv else f"{nv['d']:+.3f} ({nv['n_hit']})"
        L.append(f"  {ARMS[a]:22s} {fx:48s} | {fz:>8s} | {fn}")
    L += ["", f"VERDICT {out['verdict']}"] + [f"  reason: {r}" for r in reasons]
    if out.get("ho_minus_floor"):
        L.append(f"  d_HO - d_F {out['ho_minus_floor']}, half ceiling {out['half_ceiling']}")
    L.append(f"  secondary: {out['secondary']}")
    L.append("limits: probes validated on Kabyle speech only (used here on Kabyle); one seed per encoder; ceiling and floor from the KR4r run "
             "(same items, seed, scorer; cross-run); no listening; shuffled control is weak by construction (the held-out phone gets another phone's vector).")
    json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
    open(pre + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("U3_AN_DONE")


if __name__ == "__main__":
    main()

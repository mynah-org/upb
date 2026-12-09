"""A20 readout (CPU, stdlib). Rule: regression/weekend_dgx1/a20/PREREG_A20.md (copied from the weekend plan before generation).
Cells from kab_probe_score.py (unchanged), d / se method of u3_an.py (unchanged): d = hit (ðˤ judged ðˤ) - fa (plain ð judged
ðˤ) in the first validated position cell; se(d) = sqrt(se_hit^2 + se_fa^2), se = cell item-bootstrap CI width / 3.92.
Systems: C = ceil+facc (ceiling, full teacher + encoder trained with ðˤ), HO = held+fac (held teacher + factorized encoder, ðˤ
never seen anywhere), SH = held+shuf (matched shuffled-feature control), F = held+upb (released encoder floor on the held
teacher), HT = held+table, CT = ceil+table (descriptive). Seen-emphatic sanity pair zˤ|z.
PASS  : d_C >= .50; d_HO(zˤ|z) >= .30 and >= .5 x d_C(zˤ|z); d_HO >= .5 x d_C; lower95(d_HO - d_SH) > 0;
        upper95(fa_HO - fa_F) <= .05 (plain error increase); held backbone preservation gate PASS; EOS: held+fac max-frame rate
        <= floor + .02.
FAIL  : ceiling and controls work (d_C >= .50, d_SH < .5 x d_C) and upper95(d_HO) < .5 x d_C and upper95(d_HO - d_F) < .15;
        or a confirmed specificity cost: lower95(fa_HO - fa_F) > .05.
INCONCLUSIVE otherwise (broken ceiling, invalid control, < 20 tokens in a cell, wide uncertainty, missing parts).
usage: a20_an.py OUT_PREFIX EVAL_RUNDIR"""
import json
import math
import sys
from pathlib import Path

K = Path.home() / "fable-upb-staging/regression/kab_acq"
MIN_N = 20
ARMS = {"C": "ceil+facc", "HO": "held+fac", "SH": "held+shuf", "F": "held+upb", "HT": "held+table", "CT": "ceil+table"}


def main():
    pre, rd = sys.argv[1], Path(sys.argv[2])
    for ext in (".txt", ".json"):
        if Path(pre + ext).exists():
            sys.exit(f"{pre}{ext} exists: refusing to overwrite")
    cells = json.load(open(rd / "probes.json", encoding="utf-8"))["cells"]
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
                "se_fa": f["se"], "n_hit": h["n"], "n_fa": f["n"]}

    def diff(a, b, key="d", sek="se"):
        if not a or not b:
            return None
        v, se = a[key] - b[key], math.hypot(a[sek], b[sek])
        return {"value": round(v, 3), "ci95": [round(v - 1.96 * se, 3), round(v + 1.96 * se, 3)]}

    PR, SEEN = "ðˤ|ð", "zˤ|z"
    T = {a: d(a, PR) for a in ARMS}
    Tz = {a: d(a, SEEN) for a in ARMS}
    Tn = {a: d(a, PR, "novel_word") for a in ARMS}
    gen = json.load(open(rd / "gen/results.json", encoding="utf-8"))
    eos = {}
    for m in ARMS.values():
        rs = [r for r in gen["records"] if r["model"] == m]
        if rs:
            eos[m] = {"n": len(rs), "max_frame_rate": round(sum(r["hit_max_frames"] for r in rs) / len(rs), 4),
                      "mean_s": round(sum(r["duration_s"] for r in rs) / len(rs), 3)}
    gates = {}
    for a in ("held", "ceil"):
        try:
            gates[a] = json.load(open(rd / f"gate_{a}.json"))["status"]
        except Exception as e:  # noqa: BLE001
            gates[a] = f"NOT_MEASURED ({type(e).__name__})"
    C, HO, SH, F = T["C"], T["HO"], T["SH"], T["F"]
    reasons, verdict = [], None
    if pos(PR) is None:
        reasons.append("no validated cell for ðˤ|ð")
    for a in ("C", "HO", "SH", "F"):
        x = T[a]
        if x is None or x["n_hit"] < MIN_N or x["n_fa"] < MIN_N:
            reasons.append(f"{ARMS[a]}: missing or < {MIN_N} tokens")
    ho_sh, ho_f = diff(HO, SH), diff(HO, F)
    fa_inc = diff(HO, F, "fa", "se_fa") if HO and F else None
    if not reasons:
        half = .5 * C["d"]
        if C["d"] < .5:
            verdict = "INCONCLUSIVE"; reasons.append(f"broken ceiling d_C {C['d']} < .50")
        elif SH["d"] >= half:
            verdict = "INCONCLUSIVE"; reasons.append(f"invalid control: d_SH {SH['d']} >= half ceiling {half:.3f}")
        elif fa_inc and fa_inc["ci95"][0] > .05:
            verdict = "FAIL"; reasons.append(f"confirmed specificity cost: fa_HO - fa_F {fa_inc}")
        else:
            seen_ok = bool(Tz["HO"] and Tz["C"] and Tz["HO"]["d"] >= .30 and Tz["HO"]["d"] >= .5 * Tz["C"]["d"])
            eos_ok = bool(eos.get(ARMS["HO"]) and eos.get(ARMS["F"]) and eos[ARMS["HO"]]["max_frame_rate"] <= eos[ARMS["F"]]["max_frame_rate"] + .02)
            if (HO["d"] >= half and ho_sh["ci95"][0] > 0 and fa_inc and fa_inc["ci95"][1] <= .05 and seen_ok
                    and gates.get("held") == "PASS" and eos_ok):
                verdict = "PASS"; reasons.append("held-out arm composes the unseen phone: >= half ceiling, above the matched control, specificity / preservation / EOS clear")
            elif HO["ci95"][1] < half and ho_f["ci95"][1] < .15:
                verdict = "FAIL"; reasons.append(f"upper d_HO {HO['ci95'][1]} < half ceiling {half:.3f} and upper gain vs floor {ho_f['ci95'][1]} < .15")
            else:
                verdict = "INCONCLUSIVE"
                reasons.append(f"d_HO {HO['d']} {HO['ci95']} vs half ceiling {half:.3f}; HO-SH {ho_sh}; HO-F {ho_f}; fa increase {fa_inc}; "
                               f"seen zˤ ok {seen_ok}; held gate {gates.get('held')}; EOS ok {eos_ok}")
    else:
        verdict = "INCONCLUSIVE"
    out = {"schema": "a20-compose/1", "prereg": "regression/weekend_dgx1/a20/PREREG_A20.md", "pair": PR, "cell": pos(PR), "seen_pair": SEEN,
           "table": T, "table_seen": Tz, "table_novel_word": Tn, "HO_minus_SH": ho_sh, "HO_minus_F": ho_f, "fa_HO_minus_F": fa_inc,
           "eos": eos, "preserve_gates": gates, "verdict": verdict, "reasons": reasons,
           "limits": "Kabyle L12 probes validated on Kabyle speech; one seed per arm; native voices only (no host-voice cell for ðˤ "
                     "is calibrated); shuffled control weak by construction (U3); the same-/ð/ modifier-off control was not run "
                     "(plain-ð false-alarm cell under the same encoder is the no-emphasis reference); no listening."}
    json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
    L = [f"# A20 compositional holdout readout - verdict {verdict}", f"cell {pos(PR)} for {PR}; seen pair {SEEN}"]
    for a, m in ARMS.items():
        x, z, n = T[a], Tz[a], Tn[a]
        L.append(f"{a:3s} {m:12s} ðˤ|ð " + (f"d {x['d']:+.3f} {x['ci95']} hit {x['hit']:.3f} fa {x['fa']:.3f} n {x['n_hit']}/{x['n_fa']}" if x else "n/a")
                 + "  | zˤ|z " + (f"d {z['d']:+.3f} {z['ci95']}" if z else "n/a") + "  | novel " + (f"d {n['d']:+.3f}" if n else "n/a"))
    L += [f"HO-SH {ho_sh}", f"HO-F {ho_f}", f"fa_HO-fa_F {fa_inc}", f"EOS {json.dumps(eos)}", f"preservation gates {gates}"] + reasons + [out["limits"]]
    open(pre + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("A20_AN_DONE")


if __name__ == "__main__":
    main()

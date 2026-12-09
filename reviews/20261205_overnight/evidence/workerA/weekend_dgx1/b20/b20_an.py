"""B20-on-A readout (CPU, stdlib). Rule: regression/weekend_dgx1/b20/PREREG_B20A.md (B20 rule of the weekend plans, copied).
Cells: ssl_probe_score.py (unchanged, Tamil SSL L12 probes regression/ta_acq/ssl_probe_v2) -> "<model>|<phone>|all" with n and
rate_above_half (judged retroflex). d(pair) = rate(marked retroflex phone) - rate(plain twin); se from the binomial of each cell,
se(d) = sqrt(se_m^2 + se_p^2); differences between systems use the same combination (unpaired, conservative).
Systems on the B11 backbone: T = b11+table, S1 = b11+upb (released), R = b11+realign_ta, C = b11+realign_replay (matched control).
Eligible pair: probe status USABLE and n >= 20 in both cells for T, S1 and R. Primary = ɻ|r if eligible (the B20 named target),
else every eligible pair is reported and the rule must hold on all of them.
PASS: on the primary cell(s) lower95(d_R - d_S1) > 0, lower95(d_R - d_T) >= -.10, upper95(fa_R - fa_T) <= +.05; clip / EOS clean
(max-frame rate and <= 3-frame rate of R each <= T + .02); voice check measured and clean (voice_cos drop R vs T <= .02).
FAIL: lower-bound conditions refuted (upper95(d_R - d_S1) <= 0) or a confirmed cost (lower95(fa_R - fa_T) > .05, clip / EOS worse by > .02).
INCONCLUSIVE otherwise, including any unmeasured check (voice not measured -> INCONCLUSIVE at best).
usage: b20_an.py OUT_PREFIX EVAL_RUNDIR"""
import json
import math
import sys
from pathlib import Path

PAIRS = [("ɻ", "r"), ("ʈ", "t"), ("ɖ", "d"), ("ɳ", "n"), ("ɭ", "l")]
SYS = {"T": "b11+table", "S1": "b11+upb", "R": "b11+realign_ta", "C": "b11+realign_replay"}
MIN_N = 20


def main():
    pre, rd = sys.argv[1], Path(sys.argv[2])
    for ext in (".txt", ".json"):
        if Path(pre + ext).exists():
            sys.exit(f"{pre}{ext} exists: refusing to overwrite")
    P = json.load(open(rd / "probes.json", encoding="utf-8"))
    cells, probes = P["cells"], P.get("probes", {})

    def cell(m, ph):
        c = cells.get(f"{m}|{ph}|all")
        if not c or not c.get("n"):
            return None
        p = c["rate_above_half"]
        return {"rate": p, "n": c["n"], "se": max(math.sqrt(p * (1 - p) / c["n"]), 1e-6)}

    def d(sk, mk, pl):
        a, b = cell(SYS[sk], mk), cell(SYS[sk], pl)
        if not a or not b:
            return None
        return {"d": round(a["rate"] - b["rate"], 3), "se": math.hypot(a["se"], b["se"]), "hit": a["rate"], "fa": b["rate"], "fa_se": b["se"], "n": [a["n"], b["n"]]}

    def diff(x, y, key="d", sek="se"):
        if not x or not y:
            return None
        v, se = x[key] - y[key], math.hypot(x[sek], y[sek])
        return {"value": round(v, 3), "ci95": [round(v - 1.96 * se, 3), round(v + 1.96 * se, 3)]}

    table, elig = {}, []
    for mk, pl in PAIRS:
        st = (probes.get(f"{mk}|{pl}") or {}).get("status")
        row = {s: d(s, mk, pl) for s in SYS}
        ok = st == "USABLE" and all(row[s] and min(row[s]["n"]) >= MIN_N for s in ("T", "S1", "R"))
        table[f"{mk}|{pl}"] = {"probe_status": st, "eligible": ok, **row,
                               "R-S1": diff(row["R"], row["S1"]), "R-T": diff(row["R"], row["T"]), "R-C": diff(row["R"], row["C"]),
                               "faR-faT": diff(row["R"], row["T"], "fa", "fa_se")}
        if ok:
            elig.append(f"{mk}|{pl}")
    primary = ["ɻ|r"] if "ɻ|r" in elig else elig
    gen = json.load(open(rd / "gen/results.json", encoding="utf-8"))
    eos = {}
    for k, m in SYS.items():
        rs = [r for r in gen["records"] if r["model"] == m]
        if rs:
            eos[k] = {"n": len(rs), "max_frame_rate": round(sum(bool(r["hit_max_frames"]) for r in rs) / len(rs), 4),
                      "le3_frames_rate": round(sum(r["frames"] <= 3 for r in rs) / len(rs), 4), "mean_s": round(sum(r["duration_s"] for r in rs) / len(rs), 3)}
    voice = None
    pp = rd / "gen/preservation.json"
    if pp.exists():
        try:
            pc = json.load(open(pp))["cells"]
            vc = {k: [v["voice_cos"] for kk, v in pc.items() if kk.startswith(m + "@") and "voice_cos" in v] for k, m in SYS.items()}
            voice = {k: round(sum(v) / len(v), 4) for k, v in vc.items() if v}
        except Exception as e:  # noqa: BLE001
            voice = {"error": repr(e)[:200]}
    clip_ok = bool(eos.get("R") and eos.get("T") and eos["R"]["max_frame_rate"] <= eos["T"]["max_frame_rate"] + .02 and eos["R"]["le3_frames_rate"] <= eos["T"]["le3_frames_rate"] + .02)
    clip_bad = bool(eos.get("R") and eos.get("T") and (eos["R"]["max_frame_rate"] > eos["T"]["max_frame_rate"] + .02 or eos["R"]["le3_frames_rate"] > eos["T"]["le3_frames_rate"] + .02))
    voice_ok = bool(voice and "R" in voice and "T" in voice and voice["R"] >= voice["T"] - .02)
    why = []
    if not primary:
        verdict = "INCONCLUSIVE"; why.append("no eligible Tamil cell")
    else:
        t = [table[c] for c in primary]
        pass_cells = all(x["R-S1"]["ci95"][0] > 0 and x["R-T"]["ci95"][0] >= -.10 and x["faR-faT"]["ci95"][1] <= .05 for x in t)
        refuted = any(x["R-S1"]["ci95"][1] <= 0 for x in t)
        cost = any(x["faR-faT"]["ci95"][0] > .05 for x in t) or clip_bad
        if pass_cells and clip_ok and voice_ok:
            verdict = "PASS"; why.append(f"scoped restored access on {primary}: R > S1, R within .10 of table, FA / clip / EOS / voice clean")
        elif refuted or cost:
            verdict = "FAIL"; why.append(f"refuted (R-S1 upper <= 0) {refuted} or confirmed cost {cost}")
        else:
            verdict = "INCONCLUSIVE"
            why.append(f"access cells pass: {pass_cells}; clip/EOS ok {clip_ok}; voice ok {voice_ok} (voice {'NOT MEASURED' if not voice else voice})")
    out = {"schema": "b20a/1", "prereg": "regression/weekend_dgx1/b20/PREREG_B20A.md", "eligible": elig, "primary": primary, "cells": table,
           "eos": eos, "voice_cos": voice, "verdict": verdict, "why": why,
           "limits": "Tamil SSL L12 probes (calibrated on Tamil real speech; ɻ|r status as recorded by the scorer); binomial se, unpaired; "
                     "one training seed per arm; replay-only control frames +11 % over the Tamil arm (equal rows; +-5 % not attainable "
                     "from the replay pools on worker A); no listening; no Polish / F-divergent stress cases (they run on worker B)."}
    json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
    L = [f"# B20-on-A readout - verdict {verdict}", f"eligible {elig}; primary {primary}"]
    for k, x in table.items():
        L.append(f"{k} [{x['probe_status']}{' eligible' if x['eligible'] else ''}] " + "  ".join(
            f"{s} d {x[s]['d']:+.3f} (hit {x[s]['hit']:.2f} fa {x[s]['fa']:.2f} n {x[s]['n']})" for s in SYS if x[s]))
        L.append(f"     R-S1 {x['R-S1']}  R-T {x['R-T']}  R-C {x['R-C']}  faR-faT {x['faR-faT']}")
    L += [f"EOS/clip {json.dumps(eos)}", f"voice_cos {voice}"] + why + [out["limits"]]
    open(pre + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("B20A_AN_DONE")


if __name__ == "__main__":
    main()

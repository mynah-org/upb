#!/usr/bin/env python3
"""Weekend DGX2 B25 / B30 dev decision (PREREG_B25.md, PREREG_B30.md). CPU, stdlib.
Inputs: per-candidate frozen cmerge_readout outputs (CAND_DIR/<arm>/CMERGE.json, arm renamed "cmerge"), the dev and
stress triage JSON (wk_triage.py), the parity JSON. Rule per arm:
  cells     every evaluable deciding cell (8 C-MERGE cells; Tamil usable probes, Kabyle validated positions) PASS
            (delta d vs single lower 95 >= -.10 and FA rise upper 95 <= .10); a cell whose complete-case and all-item
            (missing = miss / FA) conclusions differ -> INCONCLUSIVE; no evaluable cell -> INCONCLUSIVE
  gains     point delta d vs Mixed23 > 0 on kab q|k and ta ɻ|r (ɻ|r not evaluable -> gain unmeasured -> INCONCLUSIVE)
  clips     dev triage net harm (candidate-only minus reference-only severe flags) upper 95 <= +.05 in every group
            (ta vs B11, kab vs KC, replay vs Mixed23) and no candidate-only cap / empty / <=3-frame / repeat flag on
            the named stress keys where Mixed23 is clean; anything else unresolved -> INCONCLUSIVE (needs listening)
  parity    PASS required, else every arm INCONCLUSIVE
Arm status PASS / PASS_PENDING_LISTEN (only an unconfirmed stress severe signature open) / FAIL (a failing evaluable
cell or net-harm lower 95 > +.05) / INCONCLUSIVE. Dev mode (default): net-harm upper 95 > +.05 is reported, not blocking
("no known severe harm"); confirm mode (WK_MODE=confirm, B40): upper 95 must be <= +.05 (supported endpoint). Selection among PASS arms:
best worst-cell lower 95 delta d vs single; ties -> larger coefficient sum. Frozen before held-out.
usage: wk_decide.py CAND_DIR TRIAGE_DEV.json TRIAGE_STRESS.json PARITY.json OUT_PREFIX ARM1,ARM2,..."""
import json, os, sys
from pathlib import Path
cd, tdev, tst, par, outp, arms = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6].split(",")
COEF = {"sum11": 2.0, "conflict": 1.75, "c1_75": 1.75, "c75_75": 1.5, "uniform": 0, "targeted": 0}
TD = json.load(open(tdev)); TS = json.load(open(tst)) if Path(tst).exists() else {"arms": {}, "stress": {}}
P = json.load(open(par)) if Path(par).exists() else {"status": "MISSING"}
out = {"schema": "wk-decide/1", "rule": __doc__.split("usage")[0].strip(), "parity": P.get("status"), "arms": {}}
lines = [f"parity {P.get('status')} {P.get('summary', '')}"]
for a in arms:
    f = cd / a / "CMERGE.json"
    if not f.exists():
        out["arms"][a] = {"status": "INCONCLUSIVE", "why": ["no readout"]}; continue
    R = json.load(open(f)); why = []; cells = {}; lows = []
    fail = False; inc = False
    for name, c in R["cells"].items():
        v = c["verdict"]; s, al = c.get("vs_single"), c.get("vs_single_all_item")
        if v in ("PASS", "FAIL") and al:
            alt = "PASS" if al["delta_d_ci95"][0] >= -.10 and al["delta_fa_ci95"][1] <= .10 else "FAIL"
            if alt != v:
                v = "INCONCLUSIVE"; why.append(f"{name}: complete-case {c['verdict']} vs all-item {alt}")
        cells[name] = {"verdict": v, "vs_single": s and {k: s[k] for k in ("delta_d", "delta_d_ci95", "delta_fa", "delta_fa_ci95")},
                       "vs_base_d": c.get("vs_base") and c["vs_base"]["delta_d"], "units": [c["units_marked"], c["units_plain"]]}
        if v == "FAIL":
            fail = True; why.append(f"{name} FAIL")
        if v == "PASS" and s:
            lows.append(s["delta_d_ci95"][0])
    if not lows:
        inc = True; why.append("no evaluable passing cell")
    if any(v["verdict"] == "INCONCLUSIVE" for v in cells.values()):
        why.append("some cells not evaluable / inconclusive: " + ",".join(k for k, v in cells.items() if v["verdict"] == "INCONCLUSIVE"))
    gains = {}
    strict = os.environ.get("WK_GAIN_LOWER") == "1"  # B40: lower 95 of candidate - Mixed23 delta d > 0
    for cname in ("kab|q|k", "ta|ɻ|r") + (("kab|ðˤ|ð",) if strict else ()):
        cb = R["cells"].get(cname, {}).get("vs_base")
        g = (cb["delta_d_ci95"][0] if strict else cb["delta_d"]) if cb else None; gains[cname] = g
        if g is None:
            if cname == "kab|ðˤ|ð":
                why.append(f"{cname} vs Mixed23 not evaluable (reported)"); continue
            inc = True; why.append(f"gain over Mixed23 on {cname} unmeasured")
        elif g <= 0:
            inc = True; why.append(f"no {'lower-95' if strict else 'point'} gain over Mixed23 on {cname} ({g:+.3f})")
    nh = TD["arms"].get(a, {}).get("net_harm", {})
    clip = "PASS"
    for g, v in nh.items():
        if g == "all" or not v:
            continue
        if v["ci95"][0] > .05:
            clip = "FAIL"; why.append(f"clip net harm {g} lower 95 {v['ci95'][0]} > .05")
        elif v["ci95"][1] > .05 and clip == "PASS":
            if os.environ.get("WK_MODE") == "confirm":   # B40: supported endpoint needs upper 95 <= +.05
                clip = "INCONCLUSIVE"; why.append(f"clip net harm {g} upper 95 {v['ci95'][1]} > .05")
            else:                                        # dev screen: "no known severe harm" (lower 95 <= .05) suffices
                why.append(f"(dev) clip net harm {g} upper 95 {v['ci95'][1]} > .05: not excluded, reported")
    sev = []
    for key, d in TS.get("stress", {}).items():
        if a in d and "base" in d:
            x, b = d[a], d["base"]
            lp = lambda y: (y.get("vowel_run_excess") or 0) >= 4 or ((y.get("stationary_share") or 0) >= .30 and (y.get("loop_score") or 0) >= .75)
            ratio = (x.get("act_s") or 0) / b["act_s"] if b.get("act_s") else 0
            item1 = lp(x) and not lp(b) and ratio > 1.30                                   # UNCALIBRATED cue
            cont = x["per"] is not None and b["per"] is not None and x["per"] - b["per"] >= .20 and ratio > 1.30   # UNCALIBRATED cue
            if (x["cap"] and not b["cap"]) or x["frames"] <= 3 or x["extra_repeats_vs_ref_text"] - max(0, b["extra_repeats_vs_ref_text"]) >= 3 or item1 or cont:
                sev.append(key + (" item1_type" if item1 else "") + (" continuation" if cont else ""))
    if sev:
        clip = "PENDING_LISTEN" if clip == "PASS" else clip; why.append(f"stress candidate-only severe signature (unconfirmed, needs blind listening): {sev}")
    if P.get("status") != "PASS":
        st = "INCONCLUSIVE"; why.append("parity not PASS")
    elif fail or clip == "FAIL":
        st = "FAIL"
    elif inc or clip not in ("PASS", "PENDING_LISTEN") or any(v["verdict"] == "INCONCLUSIVE" for v in cells.values()):
        st = "INCONCLUSIVE"
    else:
        st = "PASS" if clip == "PASS" else "PASS_PENDING_LISTEN"
    out["arms"][a] = {"status": st, "why": why, "worst_lower_delta_d": min(lows) if lows else None, "gains_vs_base": gains,
                      "clip": clip, "net_harm": nh, "stress_severe": sev, "cells": cells, "coef_sum": COEF.get(a)}
    lines.append(f"{a:<9} {st:<12} worst lower dd {min(lows) if lows else None} gains {gains} clip {clip} | " + "; ".join(why))
ok = [a for a in arms if out["arms"][a]["status"] in ("PASS", "PASS_PENDING_LISTEN")]
if os.environ.get("WK_SELECT") == "b30":   # B30: lowest paired severe-case rate, then best worst native lower bound
    key = lambda a: (out["arms"][a]["status"] != "PASS", (out["arms"][a]["net_harm"].get("all") or {}).get("net_harm", 9), -out["arms"][a]["worst_lower_delta_d"])
else:                                      # B25: best worst-cell lower bound, ties -> larger coefficient sum
    key = lambda a: (out["arms"][a]["status"] != "PASS", -out["arms"][a]["worst_lower_delta_d"], -(COEF.get(a) or 0))
sel = sorted(ok, key=key)[0] if ok else None
out["selected"] = sel; out["selected_status"] = out["arms"][sel]["status"] if sel else None
out["status"] = out["arms"][sel]["status"] if sel else ("FAIL" if all(out["arms"][a]["status"] == "FAIL" for a in arms) else "INCONCLUSIVE")
lines.append(f"STATUS {out['status']} selected {sel}")
json.dump(out, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
open(outp + ".txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print("DECIDE_DONE")

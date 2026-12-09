#!/usr/bin/env python3
"""B-LAYER-MERGE decision (PREREG_BLAYER.md; prospective gate rule v2). usage: blayer_decide.py OUT_DIR

Reads OUT_DIR/{dev,devx}_<cand>_vs_<comp>/CMERGE.json (frozen cmerge_readout; 'vs_single' = complete case,
'vs_single_all_item' = all expected tokens) and the triage pair files; writes OUT_DIR/DECISION.json + DECISION.md.
Per cell (both denominators): NI if lower dd >= -.10 and upper dFA <= .10 in both; MATERIAL_LOSS if upper dd < -.10 in
both or lower dFA > .10 in both; DROP (reported separately) if upper dd < 0 in both; else INCONCLUSIVE.
H-layer SUPPORTED iff some lost cell (dev ta|ɻ|r, ta|ɭ|l; DEVX kab|zˤ|z, kab|q|k, kab|ðˤ|ð) has LS - sum11 point >= .10 with
lower > 0 in both denominators AND LS - NMS lower > 0 in both denominators on that cell, AND no MATERIAL_LOSS of LS vs
sum11 on any deciding cell, AND triage net harm (LS vs sum11) lower <= .05 on dev and stress. FAIL if no lost cell meets
the gain rule. INCONCLUSIVE otherwise (e.g. a gain vs sum11 that NMS matches, or a gain with a material loss).
Missing / non-finite required inputs -> exit 1 (TECHNICAL_FAILURE), never a verdict.
"""
import json, math, sys
from pathlib import Path

DECIDING = {"dev": ["ta|ɻ|r", "ta|ɖ|d", "ta|ʈ|t", "ta|ɭ|l", "kab|q|k", "kab|ðˤ|ð", "kab|zˤ|z", "kab|ħ|h"],
            "devx": ["kab|q|k", "kab|ðˤ|ð", "kab|zˤ|z", "kab|ħ|h"]}
LOST = {"dev": ["ta|ɻ|r", "ta|ɭ|l"], "devx": ["kab|zˤ|z", "kab|q|k", "kab|ðˤ|ð"]}
REQUIRED = {"dev": ["ta|ɻ|r", "ta|ɭ|l", "kab|q|k", "kab|ðˤ|ð"], "devx": ["kab|q|k", "kab|ðˤ|ð", "kab|zˤ|z"]}


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def cell(o, panel, cand, comp, k):
    f = o / f"{panel}_{cand}_vs_{comp}" / "CMERGE.json"
    c = json.loads(f.read_text())["cells"].get(k)
    if not c or not c.get("vs_single"):
        return None
    cc, ai = c["vs_single"], c.get("vs_single_all_item") or {}
    return {"units": [c.get("units_marked"), c.get("units_plain")], "calibration": c.get("calibration"),
            "cc": {"d": cc.get("delta_d"), "ci": cc.get("delta_d_ci95"), "fa": cc.get("delta_fa"), "fa_ci": cc.get("delta_fa_ci95")},
            "ai": {"d": ai.get("delta_d"), "ci": ai.get("delta_d_ci95"), "fa": ai.get("delta_fa"), "fa_ci": ai.get("delta_fa_ci95")}}


def v2(c):
    den = [c["cc"], c["ai"]]
    if not all(fin(x["ci"][0]) and fin(x["ci"][1]) for x in den if x.get("ci")) or not all(x.get("ci") for x in den):
        return "NOT_EVALUABLE"
    fa_ok = lambda x: x.get("fa_ci") and fin(x["fa_ci"][1])  # noqa: E731
    if all(x["ci"][0] >= -0.10 for x in den) and all(fa_ok(x) and x["fa_ci"][1] <= 0.10 for x in den):
        return "NI"
    if all(x["ci"][1] < -0.10 for x in den) or all(fa_ok(x) and x["fa_ci"][0] > 0.10 for x in den):
        return "MATERIAL_LOSS"
    if all(x["ci"][1] < 0 for x in den):
        return "DROP"
    return "INCONCLUSIVE"


def gain(c, point_min):
    den = [c["cc"], c["ai"]]
    return all(x.get("ci") and fin(x["ci"][0]) and x["ci"][0] > 0 for x in den) and fin(c["cc"]["d"]) and c["cc"]["d"] >= point_min


def main():
    o = Path(sys.argv[1]); bad = []
    res = {"prereg": "PREREG_BLAYER.md", "rule": __doc__.split("usage")[0].strip(), "cells": {}, "triage": {}}
    for panel in ("dev", "devx"):
        for cand, comp in (("ls", "sum11"), ("ls", "nms"), ("nms", "sum11")):
            for k in DECIDING[panel]:
                try:
                    c = cell(o, panel, cand, comp, k)
                except FileNotFoundError:
                    bad.append(f"missing {panel}_{cand}_vs_{comp}/CMERGE.json"); break
                if c is None:
                    if k in REQUIRED[panel]:
                        bad.append(f"{panel} {cand}-{comp} required cell {k} absent")
                    continue
                c["v2"] = v2(c)
                if k in REQUIRED[panel] and c["v2"] == "NOT_EVALUABLE":
                    bad.append(f"{panel} {cand}-{comp} required cell {k} not finite")
                res["cells"][f"{panel}|{cand}-{comp}|{k}"] = c
    for sp in ("dev", "stress"):
        f = o / f"triage_{sp}_ls_vs_sum11.json"
        if not f.exists():
            bad.append(f"missing {f.name}"); continue
        nh = json.loads(f.read_text())["arms"].get("ls", {}).get("net_harm")
        res["triage"][sp] = nh
    if bad:
        res["status"] = "TECHNICAL_FAILURE"; res["refused"] = bad
        (o / "DECISION.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print("REFUSED", bad); return 1
    gains = []
    for panel in ("dev", "devx"):
        for k in LOST[panel]:
            a = res["cells"].get(f"{panel}|ls-sum11|{k}"); b = res["cells"].get(f"{panel}|ls-nms|{k}")
            if a and gain(a, 0.10):
                gains.append({"cell": f"{panel}|{k}", "vs_nms_lower_gt0": bool(b and gain(b, -1e9))})
    loss = [k for k, c in res["cells"].items() if "|ls-sum11|" in k and c["v2"] == "MATERIAL_LOSS"]
    def nh_low(x):
        if isinstance(x, dict):
            ci = x.get("ci95") or x.get("ci")
            return ci[0] if ci else None
        return None
    tri_ok = all((nh_low(res["triage"].get(sp)) is not None and nh_low(res["triage"][sp]) <= 0.05) for sp in ("dev", "stress"))
    if not gains:
        h = "FAIL"
    elif any(g["vs_nms_lower_gt0"] for g in gains) and not loss and tri_ok:
        h = "SUPPORTED"
    else:
        h = "INCONCLUSIVE"
    res.update({"lost_cell_gains_vs_sum11": gains, "material_losses_vs_sum11": loss, "triage_ok": tri_ok, "h_layer": h,
                "status": "COMPLETE", "scope": "development panels (dev reused, DEVX reused); exploratory; PASS only qualifies LS for the training comparison / fresh panel"})
    (o / "DECISION.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    L = [f"# B-LAYER-MERGE decision: H-layer {h}", "", "cell | v2 | dd cc [95] | dd all-item [95] | dFA cc [95]", "---|---|---|---|---"]
    for k, c in res["cells"].items():
        L.append(f"{k} | {c['v2']} | {c['cc']['d']} {c['cc']['ci']} | {c['ai']['d']} {c['ai']['ci']} | {c['cc']['fa']} {c['cc']['fa_ci']}")
    L += ["", f"gains on lost cells vs sum11: {gains}", f"material losses vs sum11: {loss}", f"triage net harm LS vs sum11: {res['triage']}"]
    (o / "DECISION.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())

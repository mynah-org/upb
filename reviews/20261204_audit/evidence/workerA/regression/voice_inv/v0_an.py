"""V0 readout (CPU). Pre-registered: regression/voice_inv/PREREG_V0_20261204.md. Reads kab_probe_score.py cells for
ðˤ|ð (cell position: first validated of *, medial, final, initial) per model.
usage: v0_an.py PROBES.json OUT_PREFIX"""
import json, sys
from pathlib import Path
K = Path.home() / "fable-upb-staging/regression/kab_acq"
probes, pre = sys.argv[1], sys.argv[2]
for ext in (".txt", ".json"):
    if Path(pre + ext).exists():
        sys.exit(f"{pre}{ext} exists: refusing to overwrite")
cells = json.load(open(probes))["cells"]
summ = json.load(open(K / "kab_calibration_summary.json"))
PR = "ðˤ|ð"
q = next((p for p in ("*", "medial", "final", "initial") if summ["pairs"][PR]["cells"].get(p, {}).get("status") == "validated"), None)
M = ["kab+HO", "kab+HOtogon", "kab+HOtogoff", "kab+HOshuf"]
out = {"schema": "vi-v0/1", "position": q, "models": {}, "readings": []}
L = [f"# V0 pharyngealized-column toggle on the held-out (U3-ho) encoder, adapted backbone, ðˤ|ð cell position {q}"]
for m in M:
    h = cells.get(f"{m}|{PR}|ðˤ|{q}|all"); f = cells.get(f"{m}|{PR}|ð|{q}|all")
    g = lambda c: None if not c or "rate_judged_marked" not in c else {"rate": c["rate_judged_marked"], "ci95": c["ci95"], "n": c["n_tokens"]}
    out["models"][m] = {"marked_hit": g(h), "plain_judged_marked": g(f)}
    L.append(f"  {m:14s} ðˤ judged ðˤ {g(h)}   ð judged ðˤ {g(f)}")
mo = out["models"]
ok = lambda *xs: all(x is not None and x["n"] >= 20 for x in xs)
a, b, s = mo["kab+HO"]["plain_judged_marked"], mo["kab+HOtogon"]["plain_judged_marked"], mo["kab+HOshuf"]["plain_judged_marked"]
if ok(a, b, s):
    if b["rate"] - a["rate"] >= .15 and b["ci95"][0] > a["ci95"][1] and b["rate"] - a["rate"] > s["rate"] - a["rate"] + .10:
        out["readings"].append(f"COLUMN-SUFFICIENT: setting only `pharyngealized` on plain ð makes it judged ðˤ ({a['rate']:.2f} -> {b['rate']:.2f}; shuffle {s['rate']:.2f})")
    else:
        out["readings"].append(f"COLUMN-SUFFICIENT not shown ({a['rate']:.2f} -> {b['rate']:.2f}; shuffle {s['rate']:.2f})")
else:
    out["readings"].append("COLUMN-SUFFICIENT INCONCLUSIVE: < 20 plain ð tokens in a cell")
a, b = mo["kab+HO"]["marked_hit"], mo["kab+HOtogoff"]["marked_hit"]
if ok(a, b):
    if a["rate"] - b["rate"] >= .15 and b["ci95"][1] < a["ci95"][0]:
        out["readings"].append(f"COLUMN-NECESSARY: clearing `pharyngealized` on ðˤ removes it ({a['rate']:.2f} -> {b['rate']:.2f})")
    else:
        out["readings"].append(f"COLUMN-NECESSARY not shown ({a['rate']:.2f} -> {b['rate']:.2f})" + (" (HO itself does not produce ðˤ: nothing to remove)" if a["rate"] < .3 else ""))
else:
    out["readings"].append("COLUMN-NECESSARY INCONCLUSIVE: < 20 ðˤ tokens in a cell")
L += ["", "readings:"] + ["  " + x for x in out["readings"]]
L.append("limits: calibrated Kabyle probes (validated on Kabyle speech), cell CIs are per-cell (not paired); one seed; no listening")
json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
open(pre + ".txt", "w").write("\n".join(L) + "\n")
print("\n".join(L)); print("V0_AN_DONE")

"""KR4 readout (CPU, seconds): Kabyle access through the text side, from the calibrated layer-12 probe scores
(kab_probe_score.py) of KR1 (table, UPB-23 on Mixed23 and on the Kabyle-adapted backbone) and KR4 (realigned and
replay-only-realigned encoders on both backbones); same items, prompts and seed. Real speech of the same items = ceiling.
Cell used per pair (fixed before any result): the first VALIDATED calibration cell among positions *, medial, final,
initial (kab_calibration_summary.json); a pair with none is INCONCLUSIVE. Rate = share of the marked member judged
marked (hit); the plain member judged marked (false alarm) is shown next to it. Cells with < 20 tokens are INCONCLUSIVE.
Rule (fixed before any result, from the task): gain = (kab+realign) - (kab+upb) on the hit rate.
  ACCESS_RESTORED: gain > +0.30 for ħ|h AND for at least one more validated contrast with another marked phone
                   (ʕ|ħ, ʕ|ʁ, q|k, ðˤ|ð, sˤ|s, zˤ|z), AND the replay-only control (kab+realign_replay - kab+upb) does not
                   meet that same criterion.
  PARTIAL: at least one validated contrast with gain > +0.30, the full criterion not met.
  NOT_RESTORED: no validated contrast with gain > +0.30 (INCONCLUSIVE if ħ|h itself is not measurable).
Probes only, no listening. usage: kab_access_an.py KR1_PROBES.json KR4_PROBES.json OUT_PREFIX [KR1_RESULTS.json KR4_RESULTS.json]"""
import json, sys
from pathlib import Path
K = Path.home() / "fable-upb-staging/regression/kab_acq"
p1, p4, pre = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
for ext in (".txt", ".json"):
    if Path(pre + ext).exists():
        sys.exit(f"{pre}{ext} exists: refusing to overwrite")
cells = {}
src = {}
for p in (p1, p4):
    if p.exists():
        d = json.load(open(p)); src[str(p)] = d.get("stats")
        for k, v in d["cells"].items():
            if v["model"] == "real_reference" and k in cells: continue
            cells[k] = v
summ = json.load(open(K / "kab_calibration_summary.json"))
PAIRS = ["ħ|h", "ħ|χ", "ʕ|ħ", "ʕ|ʁ", "q|k", "ðˤ|ð", "sˤ|s", "zˤ|z", "tˤ|t"]
OTHER = ["ʕ|ħ", "ʕ|ʁ", "q|k", "ðˤ|ð", "sˤ|s", "zˤ|z"]
MODELS = ["real_reference", "base+table", "base+upb", "base+realign", "base+realign_replay", "kab+table", "kab+upb", "kab+realign", "kab+realign_replay"]
MIN_N = 20
pos_of = {}
for pr in PAIRS:
    cc = summ["pairs"].get(pr, {}).get("cells", {})
    pos_of[pr] = next((q for q in ("*", "medial", "final", "initial") if cc.get(q, {}).get("status") == "validated"), None)


def cell(m, pr, member, nov="all"):
    q = pos_of[pr]
    if q is None: return None
    want, avoid = pr.split("|")
    c = cells.get("|".join((m, pr, want if member == "marked" else avoid, q, nov)))
    if not c or "rate_judged_marked" not in c: return None
    return {"rate": c["rate_judged_marked"], "ci95": c["ci95"], "n": c["n_tokens"]}


out = {"schema": "kab-access-an/1", "inputs": src, "cell_position": pos_of, "table": {}, "gains": {}, "min_tokens": MIN_N}
L = ["# KR4 Kabyle access through the text side (calibrated L12 probes; hit = marked member judged marked, fa = plain member judged marked)",
     f"inputs: {list(src)}", "cell position per pair (first validated of *, medial, final, initial): " + json.dumps(pos_of, ensure_ascii=False), ""]
hdr = "  " + "model".ljust(22) + "".join(pr.rjust(19) for pr in PAIRS)
L.append("## hit rate (n tokens) / false alarm; '-' = no validated cell or n < %d" % MIN_N); L.append(hdr)
for m in MODELS:
    row = []
    for pr in PAIRS:
        h, f = cell(m, pr, "marked"), cell(m, pr, "plain")
        out["table"][f"{m}|{pr}"] = {"hit": h, "fa": f}
        row.append(("-" if not h or h["n"] < MIN_N else f"{h['rate']:.2f}({h['n']})") + "/" + ("-" if not f or f["n"] < MIN_N else f"{f['rate']:.2f}"))
    L.append("  " + m.ljust(22) + "".join(x.rjust(19) for x in row))
L.append("\n## novel-word items only (hit rate, n)")
L.append(hdr)
for m in MODELS:
    row = []
    for pr in PAIRS:
        h = cell(m, pr, "marked", "novel_word"); out["table"][f"{m}|{pr}|novel_word"] = h
        row.append("-" if not h or h["n"] < 10 else f"{h['rate']:.2f}({h['n']})")
    L.append("  " + m.ljust(22) + "".join(x.rjust(19) for x in row))


def gain(m, ref, pr):
    a, b = cell(m, pr, "marked"), cell(ref, pr, "marked")
    if not a or not b or a["n"] < MIN_N or b["n"] < MIN_N: return None
    return round(a["rate"] - b["rate"], 3)


def crit(m):
    g = {pr: gain(m, "kab+upb", pr) for pr in PAIRS}
    full = (g["ħ|h"] is not None and g["ħ|h"] > 0.30) and any(g[pr] is not None and g[pr] > 0.30 for pr in OTHER)
    anyg = any(v is not None and v > 0.30 for v in g.values())
    return g, full, anyg


g_re, full_re, any_re = crit("kab+realign")
g_ct, full_ct, any_ct = crit("kab+realign_replay")
out["gains"] = {"realign_minus_upb_on_adapted": g_re, "replayonly_minus_upb_on_adapted": g_ct,
                "upb_on_adapted_minus_table_on_adapted": {pr: gain("kab+upb", "kab+table", pr) for pr in PAIRS},
                "realign_on_mixed23_minus_upb_on_mixed23": {pr: (lambda a, b: None if not a or not b or a["n"] < MIN_N or b["n"] < MIN_N else round(a["rate"] - b["rate"], 3))(cell("base+realign", pr, "marked"), cell("base+upb", pr, "marked")) for pr in PAIRS}}
if "kab+realign" not in {k.split("|")[0] for k in cells} or "kab+upb" not in {k.split("|")[0] for k in cells}:
    verdict = "INCONCLUSIVE"; why = "kab+realign or kab+upb not scored"
elif full_re and not full_ct:
    verdict = "ACCESS_RESTORED"; why = "criterion met by the realigned encoder, not by the replay-only control"
elif any_re:
    verdict = "PARTIAL"; why = "criterion met by the control too" if full_re else "some validated contrast gains > +0.30, full criterion not met"
elif g_re["ħ|h"] is None:
    verdict = "INCONCLUSIVE"; why = "ħ|h not measurable (no validated cell with >= 20 tokens in kab+realign and kab+upb)"
else:
    verdict = "NOT_RESTORED"; why = "no validated contrast gains > +0.30"
out["verdict"] = verdict; out["why"] = why
L.append("\n## gains on the adapted backbone (hit rate)")
for k, v in out["gains"].items(): L.append(f"  {k:<44} " + json.dumps(v, ensure_ascii=False))
L.append(f"\nVERDICT {verdict}: {why}")
L.append("Rule: " + __doc__.split("Rule (fixed before any result, from the task): ")[1].split("Probes only")[0].strip())
L.append("Evidence: calibrated hidden-state probes only (recogniser phone error is INVALID for Kabyle); no listening. tˤ|t has no validated cell (INCONCLUSIVE).")
Path(pre + ".txt").write_text("\n".join(L) + "\n"); json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False); print("\n".join(L))

#!/usr/bin/env python3
"""Re-summarise ar_probe_score tokens.jsonl per true source (from the item name; ar_probe_score lumped every non-CV
row as fleurs_ar_eg) and apply the PREREG reading rule. usage: ar_u6_cells.py TOKENS.jsonl [...] OUT.json"""
import collections, json, random, sys
VALID_POS = {"ħ|h": ["*"], "ħ|χ": ["*"], "ʕ|ħ": ["*"], "ʕ|ʁ": ["initial", "medial"], "ðˤ|ð": ["medial", "final"],
             "sˤ|s": ["*"], "zˤ|z": ["*"], "q|k": ["*"], "tˤ|t": []}
def src(t):
    i = t["item"]
    if i.startswith("common_voice_ar"): return "cv17_heldout"
    if i.startswith("masc_test_c"): return "masc_test_clean"
    for s in ("dev", "test", "train"):
        if i.startswith(f"fleurs_ar_eg_{s}"): return f"fleurs_ar_eg_{s}"
    return "other"
rng = random.Random(0)
def boot(rs, unit):
    by = collections.defaultdict(list)
    for t in rs: by[t[unit]].append(t["judged_marked"])
    ks = list(by)
    if len(ks) < 2: return None
    v = sorted(sum(sum(by[k]) for k in s) / sum(len(by[k]) for k in s) for s in ([rng.choice(ks) for _ in ks] for _ in range(1000)))
    return [round(v[25], 3), round(v[974], 3)]
toks = [json.loads(l) for f in sys.argv[1:-1] for l in open(f, encoding="utf-8")]
g = collections.defaultdict(list)
for t in toks:
    vp = VALID_POS[t["pair"]]
    if "*" in vp or t["position"] in vp:
        g[(src(t), t["pair"], t["member"])].append(t)
out = {}
for (s, p, m), rs in sorted(g.items()):
    out[f"{s}|{p}|{m}"] = {"n": len(rs), "items": len({t["item"] for t in rs}), "speakers": len({t["speaker"] for t in rs}),
        "rate": round(sum(t["judged_marked"] for t in rs) / len(rs), 3), "ci_item": boot(rs, "item"),
        "ci_speaker": boot(rs, "speaker") if s == "cv17_heldout" else None,
        "rec": collections.Counter(t["recognised"] for t in rs).most_common(5)}
verd = {}
for s in sorted({k.split("|")[0] for k in out}):
    for p in VALID_POS:
        mk, pl = out.get(f"{s}|{p}|marked"), out.get(f"{s}|{p}|plain")
        if not VALID_POS[p]: verd[f"{s}|{p}"] = "INCONCLUSIVE (Kabyle probe unusable)"; continue
        if mk is None or pl is None: verd[f"{s}|{p}"] = "NOT APPLICABLE / no tokens"; continue
        spk_ok = s == "cv17_heldout"
        enough = mk["n"] >= 20 and pl["n"] >= 20 and (not spk_ok or (mk["speakers"] >= 5 and pl["speakers"] >= 5))
        if not enough: v = "INCONCLUSIVE (too few tokens / speakers)"
        elif pl["rate"] > .15: v = "UNSUPPORTED (FA > .15)"
        elif mk["rate"] >= .80: v = "USABLE" + ("" if spk_ok else ", speakers NOT VERIFIED")
        else: v = "hit < .80, FA ok: realisation-vs-probe check needed (recogniser)"
        verd[f"{s}|{p}"] = f"{v}: hit {mk["rate"]} (n {mk["n"]}), FA {pl["rate"]} (n {pl["n"]})"
json.dump({"cells": out, "verdicts": verd}, open(sys.argv[-1], "w"), ensure_ascii=False, indent=1)
for k, v in verd.items(): print(k, "->", v)

"""K2-clean readout (CPU, stdlib). Pre-registered: regression/shared_symbol_u5/PREREG_K2C_20261204.md.
Compares the requested-phone realised rate ('want') and the reversion rate ('avoid' = the original phone) on the edited
sentences (role heldout), per model (teacher = Mixed23 table, upb23_s1), between the original K2 run (self-window prompts)
and the clean run (independent same-speaker prompts), on the languages present in both runs and valid (recogniser
real-speech floor) in both. Same sentences and per-language cap by construction (k2c_build keeps whole languages; ITEMS
chosen to give the original cap). Pooled rate = item-weighted mean over those languages; 95 % CI of the difference by a
two-proportion normal approximation treating runs as independent (conservative: the items are the same).
Rule (per model; the reading is taken on upb23_s1, teacher is reported alongside):
  PROMPT_LEAK (K2 under-stated controllability): delta_want >= +.15 with lower 95 % > 0, or delta_avoid <= -.15 with upper < 0.
  K2_HOLDS (the reversion is not a prompt artefact): the 95 % CI of delta_want lies inside (-.20, +.20) and so does delta_avoid
  (margin amended .15 -> .20 before generation: at delta 0 the half-width is ~.15 with ~74 item-seeds; see PREREG).
  otherwise INCONCLUSIVE. Fewer than 30 pooled edited items in either run -> INCONCLUSIVE.
usage: k2c_compare.py ORIG_RECOGNITION.json CLEAN_RECOGNITION.json AUDIT.json SUB OUT_PREFIX"""
import json, math, sys
from pathlib import Path

orig, clean, audit, sub, pre = sys.argv[1:6]
for ext in (".txt", ".json"):
    if Path(pre + ext).exists():
        sys.exit(f"{pre}{ext} exists: refusing to overwrite")
A = json.load(open(orig, encoding="utf-8"))["cells"]
B = json.load(open(clean, encoding="utf-8"))["cells"]
kept = set(json.load(open(audit, encoding="utf-8"))[sub]["kept_by_language"])


def cells(c, model):
    return {k.split("|")[1]: v for k, v in c.items() if k.startswith(model + "@heldout|") and v.get("target_items")}


out = {"schema": "k2c/1", "sub": sub, "prereg": "regression/shared_symbol_u5/PREREG_K2C_20261204.md", "models": {}, "readings": []}
L = [f"# K2-clean {sub}: requested phone realised / original phone instead, edited sentences, self-window (K2) vs independent same-speaker prompts"]
for model in ("teacher", "upb23_s1"):
    a, b = cells(A, model), cells(B, model)
    langs = sorted(l for l in set(a) & set(b) & kept if a[l].get("language_valid") and b[l].get("language_valid"))
    def pool(c, key):
        n = sum(c[l]["target_items"] for l in langs)
        return (sum(c[l]["target_items"] * c[l][key] for l in langs) / n if n else None), n
    m = {"languages": langs, "per_language": {l: {"orig": [round(a[l]["target_realised_rate"], 3), round(a[l]["target_avoid_rate"], 3), a[l]["target_items"]],
                                                  "clean": [round(b[l]["target_realised_rate"], 3), round(b[l]["target_avoid_rate"], 3), b[l]["target_items"]]} for l in langs}}
    for key, name in (("target_realised_rate", "want"), ("target_avoid_rate", "avoid")):
        (pa, na), (pb, nb) = pool(a, key), pool(b, key)
        if not na or not nb:
            m[name] = None
            continue
        dlt = pb - pa
        se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb) or 1e-6
        m[name] = {"orig": round(pa, 3), "clean": round(pb, 3), "n_orig": na, "n_clean": nb, "delta": round(dlt, 3),
                   "ci95": [round(dlt - 1.96 * se, 3), round(dlt + 1.96 * se, 3)]}
    w, av = m.get("want"), m.get("avoid")
    if not w or not av or min(w["n_orig"], w["n_clean"]) < 30:
        m["reading"] = "INCONCLUSIVE: fewer than 30 pooled edited items"
    elif (w["delta"] >= .15 and w["ci95"][0] > 0) or (av["delta"] <= -.15 and av["ci95"][1] < 0):
        m["reading"] = "PROMPT_LEAK: clean prompts raise the requested phone / cut reversions; K2 under-stated controllability"
    elif -.20 < w["ci95"][0] and w["ci95"][1] < .20 and -.20 < av["ci95"][0] and av["ci95"][1] < .20:
        m["reading"] = "K2_HOLDS: the reversion to the original phone is not a prompt artefact (on these languages)"
    else:
        m["reading"] = "INCONCLUSIVE (intervals)"
    out["models"][model] = m
    L.append(f"  {model:9s} languages {langs}")
    for k in ("want", "avoid"):
        if m.get(k):
            L.append(f"    {k:5s} K2 {m[k]['orig']:.3f} (n {m[k]['n_orig']}) -> clean {m[k]['clean']:.3f} (n {m[k]['n_clean']})  delta {m[k]['delta']:+.3f} {m[k]['ci95']}")
    for l, v in m["per_language"].items():
        L.append(f"    {l}: K2 want/avoid {v['orig'][0]:.2f}/{v['orig'][1]:.2f} ({v['orig'][2]})  clean {v['clean'][0]:.2f}/{v['clean'][1]:.2f} ({v['clean'][2]})")
    L.append(f"    reading: {m['reading']}")
out["readings"] = [f"{k}: {v['reading']}" for k, v in out["models"].items()]
L.append("limits: recogniser only (calibrated cs de en es fr it; other languages exploratory); English / Swahili / Turkish rows have no speaker identity and are NOT in the clean run; two seeds; no listening")
json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
open(pre + ".txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
print("K2C_DONE")

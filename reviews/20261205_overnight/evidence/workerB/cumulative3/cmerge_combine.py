#!/usr/bin/env python3
"""C-MERGE readout assembly (CPU; same method as combine3.py, which stays untouched): ONE evaluation directory
(gen/results.json + gen/per.json in the score_recognition format) from existing generations, no generation, no recognition.
  base      Tamil items from PX-ta-eval (base); Kabyle + replay items from PX-kab-eval (base)
  ta_orig   PX-ta-eval lora4000 (B11 lora4000, stock head), Tamil items
  kab_orig  PX-kab-eval t4000 (KC t4000), Kabyle + replay items
  cmerge    the merged delta (CMERGE-gen run), every item
Item set = cmerge_items.json (Tamil: ta3_x seen / novel / twin; Kabyle: kab1c_x seen / novel / twin / replay).
Pairing validity rests on the generation parity check of CMERGE-gen (u7_gen.py reproduces the PX wavs of base and of each
single delta bit for bit on a fixed subset).
usage: cmerge_combine.py ITEMS.json CMERGE_GEN_DIR PX_TA_EVAL_RUN PX_KAB_EVAL_RUN OUT_DIR"""
import json, sys
from collections import defaultdict
from pathlib import Path
S = Path.home() / "fable-upb-staging"; sys.path[:0] = [str(S / "fable-experiments"), str(S / "fable-experiments/bin")]
from score_recognition import summarise  # noqa: E402
from upb_iface.metrics import paired_bootstrap_delta  # noqa: E402

items_p, mine, pxta, pxkab, OUT = [Path(x) for x in sys.argv[1:6]]
if (OUT / "gen/results.json").exists():
    sys.exit(f"refusing to overwrite {OUT}/gen/results.json")
items = json.load(open(items_p, encoding="utf-8"))["items"]
E_ta = {(i["role"], i["filename"]) for i in items if i["id"].startswith("ta__")}
E_kab = {(i["role"], i["filename"]) for i in items if i["id"].startswith("kab__")}


def load(g):
    return json.load(open(g / "results.json")), json.load(open(g / "per.json")), g


src = {"mine": load(mine), "ta": load(pxta / "gen"), "kab": load(pxkab / "gen")}
take = [("base", "ta", "base", E_ta), ("base", "kab", "base", E_kab), ("ta_orig", "ta", "lora4000", E_ta),
        ("kab_orig", "kab", "t4000", E_kab), ("cmerge", "mine", "cmerge", E_ta | E_kab)]
records, per_items, refs, used, seen = [], [], {}, [], set()
for new, sk, sm, E in take:
    res, per, g = src[sk]
    P = {(x["condition"], x["filename"], x["seed"]): x for x in per["items"]}
    n = miss = 0
    for r in res["records"]:
        if r["model"] != sm or (r["role"], r["filename"]) not in E:
            continue
        key = (new, r["role"], r["filename"], r["seed"])
        if key in seen:
            continue
        h = P.get((r["condition"], r["filename"], r["seed"]))
        if h is None:
            miss += 1
            continue
        seen.add(key); n += 1
        records.append({**r, "model": new, "condition": f"{new}@{r['role']}", "file": str(g / r["file"]), "source_run": str(g.parent)})
        per_items.append({**h, "condition": f"{new}@{r['role']}"})
    for ref in res.get("references", []):
        if any((role, ref["filename"]) in E for role in {e[0] for e in E}):
            refs.setdefault(ref["filename"], ref)
    used.append({"model": new, "source": str(g), "source_model": sm, "records": n, "records_without_transcript": miss, "items_expected": len(E)})
valid = {**src["ta"][1].get("valid_languages", {}), **src["kab"][1].get("valid_languages", {})}
groups = defaultdict(list)
for s in per_items:
    groups[(s["condition"], s["language"])].append(s)
table = {}
for (cond, lang), its in sorted(groups.items()):
    e = summarise([(s["ref"], s["hyp"]) for s in its]); e["hit_max_frames_rate"] = sum(bool(s["hit_max_frames"]) for s in its) / len(its)
    e["valid"] = valid.get(lang, False); table[f"{cond}|{lang}"] = e
index = {(s["condition"], s["filename"], s["seed"]): s["edits"] / max(1, s["ref_len"]) for s in per_items}
deltas = {}
for cond in sorted({s["condition"] for s in per_items}):
    m, role = cond.split("@", 1); ref = f"base@{role}"
    if m == "base":
        continue
    a, b = [], []
    for (c, fn, seed), v in index.items():
        if c == cond and (ref, fn, seed) in index:
            a.append(v); b.append(index[(ref, fn, seed)])
    if a:
        deltas[f"per: {cond} - {ref}"] = paired_bootstrap_delta(a, b)
(OUT / "gen").mkdir(parents=True, exist_ok=True)
r0, p0 = src["kab"][0], src["kab"][1]
json.dump({**{k: r0[k] for k in ("status", "schema", "effective_config", "serving_defaults", "seeds") if k in r0},
           "models": {u["model"]: u for u in used}, "references": list(refs.values()), "records": records, "combined_from": used,
           "label": "RESEARCH_ONLY_EOS_LIMITED"}, open(OUT / "gen/results.json", "w"), ensure_ascii=False, indent=1)
json.dump({"status": p0.get("status"), "recogniser": p0.get("recogniser"), "real_speech_floor": {**(src["ta"][1].get("real_speech_floor") or {}), **(p0.get("real_speech_floor") or {})},
           "real_speech_contrast": p0.get("real_speech_contrast"), "max_real_per": p0.get("max_real_per"), "valid_languages": valid,
           "by_condition_language": table, "paired_per_delta": deltas, "effective_config": p0.get("effective_config"),
           "source": "combined (regression/cumulative3/cmerge_combine.py)", "items": per_items}, open(OUT / "gen/per.json", "w"), ensure_ascii=False, indent=1)
json.dump({"sources": used}, open(OUT / "combine.json", "w"), indent=1)
print(json.dumps({"sources": used}, indent=1))
bad = [u for u in used if u["records"] == 0]
sys.exit(3 if bad else 0)

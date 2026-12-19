#!/usr/bin/env python3
"""SEQTRIM-S47 extras (CPU only, existing recognition files):
- anomaly item de__5283_4428_000564 detail (TRIM47 DE + parent DE)
- Neon Q3 catastrophic-loop counts: non_capped_loop :=
  not hit_max_frames AND (PER>1.0 OR hyp_len>2*ref_len), per arm/panel;
  plus raw counts PER>1 and hyp>2x (caps included) for transparency.
- PV caps split by generation seed (valid-only pooled/per-seed, seed29-form),
  pooled-seed PER validation vs by_condition_language.
usage: trim47_extra.py NC1_ROOT OUT_PREFIX
"""
import collections, csv, json, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUTP = str(Path(sys.argv[2]))
ANOMALY = "de__5283_4428_000564"

ARMS = {
    "TRIM47": {
        "DE": "SEQTRIM-S47DE-EMA/SEQTRIM-S47DE-EMA_preserve/recognition.json",
        "ES": "SEQTRIM-S47ES-EMA/SEQTRIM-S47ES-EMA_preserve/recognition.json",
        "PV": "SEQTRIM-S47PV500-EMA/SEQTRIM-S47PV500-EMA_preserve/recognition.json",
    },
    "PARENT47": {
        "DE": "DEACQ-S47E500-EMA/DEACQ-S47E500-EMA_preserve/recognition.json",
        "PV": "DEACQ-S47PV500-EMA/DEACQ-S47PV500-EMA_preserve/recognition.json",
    },
}

def load(rel):
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

def item_per(it):
    return (it["edits"] / it["ref_len"]) if it.get("ref_len") else None

def q3_rows(doc):
    rows = []
    for it in doc["items"]:
        per = item_per(it)
        hyp_len = len(it.get("hyp") or [])
        ref_len = it.get("ref_len") or 0
        capped = bool(it.get("hit_max_frames"))
        q3 = (not capped) and ((per is not None and per > 1.0) or hyp_len > 2 * ref_len)
        rows.append({
            "filename": it["filename"], "seed": it.get("seed"), "language": it.get("language"),
            "PER": per, "edits": it.get("edits"), "ref_len": ref_len, "hyp_len": hyp_len,
            "hit_max_frames": capped, "q3_non_capped_loop": q3,
            "per_gt_1": bool(per is not None and per > 1.0),
            "hyp_gt_2x": bool(hyp_len > 2 * ref_len),
        })
    return rows

out = {"anomaly": {}, "q3": {}, "pv_per_seed": {}}
all_q3_rows = []
for arm, panels in ARMS.items():
    out["q3"][arm] = {}
    for panel, rel in panels.items():
        doc = load(rel)
        if doc is None:
            out["q3"][arm][panel] = {"missing": rel}
            continue
        rows = q3_rows(doc)
        loops = [r for r in rows if r["q3_non_capped_loop"]]
        out["q3"][arm][panel] = {
            "n_items": len(rows),
            "n_q3_non_capped_loops": len(loops),
            "q3_loop_units": loops,
            "n_per_gt_1": sum(1 for r in rows if r["per_gt_1"]),
            "n_hyp_gt_2x": sum(1 for r in rows if r["hyp_gt_2x"]),
            "n_capped": sum(1 for r in rows if r["hit_max_frames"]),
            "n_capped_and_q3shape": sum(1 for r in rows if r["hit_max_frames"] and (r["per_gt_1"] or r["hyp_gt_2x"])),
        }
        for r in rows:
            all_q3_rows.append({"arm": arm, "panel": panel, **r})
        if ANOMALY in {r["filename"] for r in rows}:
            out["anomaly"][f"{arm}/{panel}"] = [r for r in rows if r["filename"] == ANOMALY]
        # full hyp/ref for anomaly item
        for it in doc["items"]:
            if it["filename"] == ANOMALY:
                out["anomaly"][f"{arm}/{panel}_full"] = {
                    "ref": it.get("ref"), "hyp": it.get("hyp"), "frames": it.get("frames"),
                    "hit_max_frames": it.get("hit_max_frames"), "seed": it.get("seed"),
                }

# PV caps per generation seed
for arm in ARMS:
    doc = load(ARMS[arm]["PV"])
    if doc is None:
        continue
    vl = doc.get("valid_languages") or {}
    items = doc["items"]
    agg = doc.get("by_condition_language") or {}
    per_seed = {}
    for seed in sorted({it.get("seed") for it in items}):
        sub = [it for it in items if it.get("seed") == seed]
        per_seed[str(seed)] = {
            "n_items": len(sub),
            "caps_valid_only": sum(1 for it in sub if it.get("hit_max_frames") and vl.get(str(it["language"]), False)),
            "caps_all_lang": sum(1 for it in sub if it.get("hit_max_frames")),
            "caps_valid_by_lang": {lang: sum(1 for it in sub if it.get("hit_max_frames") and str(it["language"]) == lang and vl.get(lang, False))
                                   for lang in sorted({str(i["language"]) for i in sub}) if vl.get(lang, False)},
            "capped_valid_items": [{"filename": it["filename"], "language": it["language"],
                                    "PER": item_per(it), "hit_max_frames": True} for it in sub
                                   if it.get("hit_max_frames") and vl.get(str(it["language"]), False)],
        }
    pooled_valid = sum(v["caps_valid_only"] for v in per_seed.values())
    # validation: pooled PER recomputed vs doc aggregates
    val = {}
    for key in sorted(agg):
        lang = key.split("|")[-1]
        sub = [it for it in items if str(it["language"]) == lang]
        pooled = (sum(it["edits"] for it in sub) / sum(it["ref_len"] for it in sub)) if sub else None
        val[lang] = {"doc_per": agg[key].get("per"), "recomputed_pooled_per": pooled,
                     "match": pooled is not None and agg[key].get("per") is not None and abs(pooled - agg[key]["per"]) < 1e-9}
    out["pv_per_seed"][arm] = {"per_seed": per_seed, "pooled_caps_valid_only": pooled_valid,
                               "validation": val, "valid_languages": vl}

Path(OUTP + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
with open(OUTP + "_q3_items.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["arm", "panel", "filename", "seed", "language", "PER", "edits", "ref_len", "hyp_len",
              "hit_max_frames", "q3_non_capped_loop", "per_gt_1", "hyp_gt_2x"]
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for r in all_q3_rows:
        if r["q3_non_capped_loop"] or r["per_gt_1"] or r["hyp_gt_2x"] or r["filename"] == ANOMALY:
            w.writerow({k: r.get(k) for k in fields})
with open(OUTP + "_pvseed.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["arm", "gen_seed", "n_items", "caps_valid_only", "caps_all_lang", "pooled_caps_valid_only"]
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for arm, d in out["pv_per_seed"].items():
        for seed, v in d["per_seed"].items():
            w.writerow({"arm": arm, "gen_seed": seed, "n_items": v["n_items"],
                        "caps_valid_only": v["caps_valid_only"], "caps_all_lang": v["caps_all_lang"],
                        "pooled_caps_valid_only": d["pooled_caps_valid_only"]})
print(json.dumps({"anomaly_keys": sorted(out["anomaly"].keys()),
                  "q3": {a: {p: v.get("n_q3_non_capped_loops") for p, v in ps.items()} for a, ps in out["q3"].items()},
                  "pv_pooled_valid_caps": {a: d["pooled_caps_valid_only"] for a, d in out["pv_per_seed"].items()}}, indent=1))

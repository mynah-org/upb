#!/usr/bin/env python3
"""SEQZ1-S11 + T3SH-S11 paired readouts (pure stdlib; run on dgx via $STAGE/cpu.sh).

usage: analyze_seqz_t3sh.py NC1_ROOT COPIED_ROOT OUTDIR
  NC1_ROOT    = ~/upb-runtime/exp/nc1  (arms trained/scored on dgx)
  COPIED_ROOT = scratch mirror holding dgx2-copied SEQZ1 artifacts at nc1-relative paths
    (hash-verified copies; see REPORT.md). SEQZ1 arms are read from
    COPIED_ROOT first, falling back to NC1_ROOT.
Primary CIs here: percentile bootstrap over sentence-units (fixed seed). The deployed
STIT paired tool (experiments/nc1/paired_recognition.py) is run separately for the
key pairs and cross-checked (paired_stit.json).
"""
from __future__ import annotations
import collections, csv, json, random, statistics, sys
from pathlib import Path

BOOT = 20000
SEED = 20261217

def P(arm, panel):
    """(root_tag, relative preserve path) ; root_tag in {"nc1","copy"}"""
    m = {
        ("SEQZ1", "DE"): ("copy", "SEQZ1-S11DE-EMA/SEQZ1-S11DE-EMA_preserve/recognition.json"),
        ("SEQZ1", "ES"): ("copy", "SEQZ1-S11ES-EMA/SEQZ1-S11ES-EMA_preserve/recognition.json"),
        ("SEQZ1", "PV"): ("copy", "SEQZ1-S11PV500-EMA/SEQZ1-S11PV500-EMA_preserve/recognition.json"),
        ("SEQDIST_l1", "DE"): ("nc1", "SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json"),
        ("SEQDIST_l1", "ES"): ("nc1", "SEQDIST-S11ES-EMA/SEQDIST-S11ES-EMA_preserve/recognition.json"),
        ("SEQDIST_l1", "PV"): ("nc1", "SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json"),
        ("DEACQ_parent", "DE"): ("nc1", "DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json"),
        ("DEACQ_parent", "PV"): ("nc1", "DEACQ-S11PV500-EMA/DEACQ-S11PV500-EMA_preserve/recognition.json"),
        ("T3SH", "FR"): ("nc1", "T3SH-S11FULL-EMA/T3SH-S11FULL-EMA_preserve/recognition.json"),
        ("T3SH", "PV"): ("nc1", "T3SH-S11PV500-EMA/T3SH-S11PV500-EMA_preserve/recognition.json"),
        ("B3_s11", "FR"): ("nc1", "B3DONOR25-500-EMA/B3DONOR25-500-EMA_preserve/recognition.json"),
        ("B3_s11", "PV"): ("nc1", "B3DONOR25PV500-EMA/B3DONOR25PV500-EMA_preserve/recognition.json"),
        ("T3C2_s11", "FR"): ("nc1", "T3C2-S11FULL-EMA/T3C2-S11FULL-EMA_preserve/recognition.json"),
        ("T3C2_s11", "PV"): ("nc1", "T3C2-S11PV500-EMA/T3C2-S11PV500-EMA_preserve/recognition.json"),
        ("T3C2_s23", "FR"): ("nc1", "T3C2-S23FULL-EMA/T3C2-S23FULL-EMA_preserve/recognition.json"),
        ("T3C2_s23", "PV"): ("nc1", "T3C2-S23PV500-EMA/T3C2-S23PV500-EMA_preserve/recognition.json"),
        ("T3x1_s11", "FR"): ("nc1", "T3FRAGQ-S11FULL-EMA/T3FRAGQ-S11FULL-EMA_preserve/recognition.json"),
        ("T3x1_s11", "PV"): ("nc1", "T3FRAGQ-S11PV500-EMA/T3FRAGQ-S11PV500-EMA_preserve/recognition.json"),
        ("T3C1_s11", "FR"): ("nc1", "T3C1-S11FULL-EMA/T3C1-S11FULL-EMA_preserve/recognition.json"),
        ("T3C1_s11", "PV"): ("nc1", "T3C1-S11PV500-EMA/T3C1-S11PV500-EMA_preserve/recognition.json"),
    }
    return m[(arm, panel)]

ARMS = {}
for a, panels in [("SEQZ1", ["DE", "ES", "PV"]), ("SEQDIST_l1", ["DE", "ES", "PV"]),
                  ("DEACQ_parent", ["DE", "PV"]),
                  ("T3SH", ["FR", "PV"]), ("B3_s11", ["FR", "PV"]),
                  ("T3C2_s11", ["FR", "PV"]), ("T3C2_s23", ["FR", "PV"]),
                  ("T3x1_s11", ["FR", "PV"]), ("T3C1_s11", ["FR", "PV"])]:
    ARMS[a] = panels

def load(roots, arm, panel):
    tag, rel = P(arm, panel)
    p = roots[tag] / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

def items_by_key(doc):
    out = {}
    for i in doc["items"]:
        key = (str(i["language"]), str(i["filename"]), str(i.get("seed")))
        assert key not in out, f"duplicate {key}"
        out[key] = i
    return out

def per_item(i):
    return i["edits"] / i["ref_len"] if i.get("ref_len") else None

def unit_values(by_key):
    units = {}
    for (lang, fn, seed), i in by_key.items():
        v = per_item(i)
        if v is None: continue
        units.setdefault((lang, fn), {})[seed] = v
    return {k: statistics.fmean(v.values()) for k, v in units.items()}

def boot_ci(diffs, rng, boot=BOOT):
    n = len(diffs)
    if n == 0: return (None, None)
    means = []
    for _ in range(boot):
        s = 0.0
        for _ in range(n): s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return (means[int(0.025*(boot-1))], means[int(0.975*(boot-1))])

def paired(cand_doc, base_doc, lang=None, valid_only=False, rng=None):
    cand, base = items_by_key(cand_doc), items_by_key(base_doc)
    vl = base_doc.get("valid_languages") or {}
    keys = sorted(set(cand) & set(base))
    if lang: keys = [k for k in keys if k[0] == lang]
    if valid_only: keys = [k for k in keys if vl.get(k[0], False)]
    cand_u, base_u = unit_values(cand), unit_values(base)
    units = sorted({(k[0], k[1]) for k in keys})
    diffs = [cand_u[u]-base_u[u] for u in units if u in cand_u and u in base_u]
    caps_c = caps_b = 0; both = collections.Counter()
    for k in keys:
        caps_c += bool(cand[k]["hit_max_frames"]); caps_b += bool(base[k]["hit_max_frames"])
        both[(bool(cand[k]["hit_max_frames"]), bool(base[k]["hit_max_frames"]))] += 1
    lo, hi = boot_ci(diffs, rng) if rng else (None, None)
    neg = sum(1 for d in diffs if d < 0); pos = sum(1 for d in diffs if d > 0)
    return {
        "n_paired_items": len(keys), "n_units": len(diffs),
        "only_candidate_items": len(set(cand)-set(base)), "only_baseline_items": len(set(base)-set(cand)),
        "mean_candidate": statistics.fmean([cand_u[u] for u in units if u in cand_u]) if units else None,
        "mean_baseline": statistics.fmean([base_u[u] for u in units if u in base_u]) if units else None,
        "delta_mean": statistics.fmean(diffs) if diffs else None,
        "ci95": [lo, hi], "units_better": neg, "units_worse": pos, "units_tied": len(diffs)-neg-pos,
        "caps_candidate_items": caps_c, "caps_baseline_items": caps_b,
        "caps_both": both.get((True, True), 0), "caps_cand_only": both.get((True, False), 0),
        "caps_base_only": both.get((False, True), 0),
    }

def macro_paired(cand_doc, base_doc, rng):
    cand_u, base_u = unit_values(items_by_key(cand_doc)), unit_values(items_by_key(base_doc))
    vl = base_doc.get("valid_languages") or {}
    langs = sorted({k[0] for k in set(cand_u) & set(base_u) if vl.get(k[0], False)})
    per = {lang: [cand_u[u]-base_u[u] for u in sorted(set(cand_u) & set(base_u)) if u[0] == lang] for lang in langs}
    point = statistics.fmean([statistics.fmean(v) for v in per.values()])
    boots = []
    for _ in range(BOOT):
        boots.append(statistics.fmean(
            [sum(ds[rng.randrange(len(ds))] for _ in range(len(ds)))/len(ds) for ds in per.values()]))
    boots.sort()
    return {"languages": langs, "per_lang_n": {k: len(v) for k, v in per.items()},
            "per_lang_delta": {k: statistics.fmean(v) for k, v in per.items()},
            "macro_delta": point, "macro_ci95": [boots[int(0.025*(BOOT-1))], boots[int(0.975*(BOOT-1))]]}

def unpaired_row(arm, panel, doc):
    agg = doc.get("by_condition_language") or {}
    rows = []
    for key in sorted(agg):
        lang = key.split("|")[-1]; a = agg[key]
        items = [i for i in doc["items"] if str(i["language"]) == lang]
        rows.append({"arm": arm, "panel": panel, "language": lang, "valid": bool(a.get("valid")),
                     "status_doc": doc.get("status"), "n_items": len(items),
                     "pooled_per": a.get("per"), "mean_utt_per": a.get("mean_utterance_per"),
                     "agg_caps_rate": a.get("hit_max_frames_rate"),
                     "caps": sum(1 for i in items if i.get("hit_max_frames")),
                     "caps_valid_only_def": sum(1 for i in items if i.get("hit_max_frames")) if a.get("valid") else 0})
    return rows

def telemetry_summary(path, w_z):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    allkeys = sorted({k for r in rows for k in r})
    def stats(vals):
        vals = [v for v in vals if v is not None]
        if not vals: return None
        s = sorted(vals)
        return {"n": len(vals), "first": vals[0], "median": statistics.median(vals),
                "mean": statistics.fmean(vals), "min": s[0], "max": s[-1], "last": vals[-1]}
    keys = ["flow", "total", "eos", "anchor_z", "anchor_vel", "anchor_vel_ratio",
            "anchor_vel_weighted_ratio", "anchor_vel_rel", "anchor_eos",
            "anchor_eos_ratio", "anchor_eos_weighted_ratio"]
    derived = {}
    for r in rows:
        if r.get("flow"):
            derived.setdefault("anchor_z_over_flow", []).append(
                (r["step"], (r.get("anchor_z") or 0.0)/r["flow"]))
            derived.setdefault("anchor_z_weighted_over_flow", []).append(
                (r["step"], w_z*(r.get("anchor_z") or 0.0)/r["flow"]))
            derived.setdefault("anchor_z_weighted_over_total", []).append(
                (r["step"], w_z*(r.get("anchor_z") or 0.0)/r["total"] if r.get("total") else None))
    def dstats(pairs):
        vals = [v for _, v in pairs if v is not None]
        late = [v for s_, v in pairs if v is not None and s_ >= 50]
        return {"early_le10_median": statistics.median([v for s_, v in pairs if s_ <= 10]) if any(s_ <= 10 for s_, _ in pairs) else None,
                "late_ge50_median": statistics.median(late) if late else None,
                "late_ge50_n": len(late), "last": vals[-1] if vals else None, "max": max(vals) if vals else None}
    out = {"n_rows": len(rows), "steps": [r.get("step") for r in rows], "keys_union": allkeys,
           "has_anchor_z_ratio_field": "anchor_z_ratio" in allkeys,
           "has_anchor_z_weighted_ratio_field": "anchor_z_weighted_ratio" in allkeys,
           "w_z_used_for_derived": w_z,
           "derived": {k: dstats(v) for k, v in derived.items()}}
    for label, subset in [("all", rows), ("late_ge50", [r for r in rows if (r.get("step") or 0) >= 50]),
                          ("early_le10", [r for r in rows if (r.get("step") or 0) <= 10])]:
        for k in keys:
            out[f"{label}_{k}"] = stats([r.get(k) for r in subset])
    out["rows"] = [{k: r.get(k) for k in ["step", "flow", "total", "eos", "anchor_z", "anchor_vel",
                                          "anchor_vel_ratio", "anchor_vel_weighted_ratio", "anchor_vel_rel",
                                          "anchor_eos", "anchor_eos_ratio", "anchor_eos_weighted_ratio"]}
                   | {"anchor_z_weighted_over_flow_derived": (w_z*(r.get("anchor_z") or 0.0)/r["flow"] if r.get("flow") else None)}
                   for r in rows]
    return out

def config_compare(paths):
    cfgs = {}
    for name, p in paths.items():
        cfgs[name] = json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None
    names = [n for n, c in cfgs.items() if c is not None]
    sel = ["donor_manifest", "donor_share", "replay_manifest", "replay_languages", "replay_rows",
           "replay_rows_by_language", "anchor_z_weight", "anchor_vel_weight", "anchor_vel_null_prob",
           "anchor_eos_weight", "steps", "seed", "batch_size", "lr_backbone", "lr_encoder",
           "eos_weight", "max_replay_rows", "parent", "donor_rows", "donor_seconds"]
    out = {}
    for k in sel:
        out[k] = {n: cfgs[n].get(k) for n in names}
    return out

def main(argv):
    nc1, copied, outdir = Path(argv[1]), Path(argv[2]), Path(argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    roots = {"nc1": nc1, "copy": copied}
    rng = random.Random(SEED)
    docs, missing = {}, []
    for arm, panels in ARMS.items():
        docs[arm] = {}
        for panel in panels:
            d = load(roots, arm, panel)
            if d is None: missing.append(f"{arm}/{panel}")
            docs[arm][panel] = d
    summary = {"missing": missing, "bootstrap_n": BOOT, "bootstrap_seed": SEED, "unpaired": [], "paired": {}}
    for arm in ARMS:
        for panel in ARMS[arm]:
            if docs[arm][panel] is not None:
                summary["unpaired"] += unpaired_row(arm, panel, docs[arm][panel])
    def have(arm, panel): return docs[arm][panel] is not None
    # --- A: DE / ES
    if have("SEQZ1", "DE"):
        for base in ["DEACQ_parent", "SEQDIST_l1"]:
            if have(base, "DE"):
                summary["paired"][f"DE_SEQZ1_vs_{base}"] = paired(docs["SEQZ1"]["DE"], docs[base]["DE"], lang="de", rng=rng)
    if have("SEQDIST_l1", "DE") and have("DEACQ_parent", "DE"):
        summary["paired"]["DE_SEQDIST_l1_vs_DEACQ_parent_RECHECK"] = paired(
            docs["SEQDIST_l1"]["DE"], docs["DEACQ_parent"]["DE"], lang="de", rng=rng)
    if have("SEQZ1", "ES") and have("SEQDIST_l1", "ES"):
        summary["paired"]["ES_SEQZ1_vs_SEQDIST_l1"] = paired(docs["SEQZ1"]["ES"], docs["SEQDIST_l1"]["ES"], lang="es", rng=rng)
    # --- A: PV
    if have("SEQZ1", "PV"):
        for base in ["DEACQ_parent", "SEQDIST_l1"]:
            if not have(base, "PV"): continue
            e = {"per_language": {}, "pooled_valid": paired(docs["SEQZ1"]["PV"], docs[base]["PV"], valid_only=True, rng=rng),
                 "pooled_all": paired(docs["SEQZ1"]["PV"], docs[base]["PV"], rng=rng)}
            vl = docs[base]["PV"].get("valid_languages") or {}
            for lang in sorted({str(i["language"]) for i in docs["SEQZ1"]["PV"]["items"]}):
                e["per_language"][lang] = {**paired(docs["SEQZ1"]["PV"], docs[base]["PV"], lang=lang, rng=rng),
                                           "valid": bool(vl.get(lang, False))}
            e["macro_valid"] = macro_paired(docs["SEQZ1"]["PV"], docs[base]["PV"], rng)
            summary["paired"][f"PV_SEQZ1_vs_{base}"] = e
    # --- B: FR paired
    if have("T3SH", "FR"):
        for base in ["B3_s11", "T3C2_s11", "T3x1_s11", "T3C1_s11"]:
            if have(base, "FR"):
                summary["paired"][f"FR_T3SH_vs_{base}"] = paired(docs["T3SH"]["FR"], docs[base]["FR"], lang="fr", rng=rng)
    if have("T3SH", "PV") and have("B3_s11", "PV"):
        summary["paired"]["PV_T3SH_vs_B3_s11_pooled_valid_only"] = paired(
            docs["T3SH"]["PV"], docs["B3_s11"]["PV"], valid_only=True, rng=rng)
        summary["paired"]["PV_T3SH_vs_B3_s11_macro"] = macro_paired(docs["T3SH"]["PV"], docs["B3_s11"]["PV"], rng)
    # --- telemetry
    summary["telemetry"] = {}
    tz = copied / "SEQZ1-S11/train/train_telemetry.jsonl"
    summary["telemetry"]["SEQZ1"] = telemetry_summary(tz, 0.5) if tz.exists() else {"missing": str(tz)}
    tl = nc1 / "SEQDIST-S11/train/train_telemetry.jsonl"
    summary["telemetry"]["SEQDIST_l1"] = telemetry_summary(tl, 0.0) if tl.exists() else {"missing": str(tl)}
    # --- config compare (SEQZ1 copied vs SEQDIST l1 vs T3SH/B3 handled in REPORT text)
    summary["config_compare_SEQZ1_vs_l1"] = config_compare({
        "SEQZ1": copied / "SEQZ1-S11/train/config.json",
        "SEQDIST_l1": nc1 / "SEQDIST-S11/train/config.json"})
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # CSVs
    with open(outdir / "unpaired.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary["unpaired"][0].keys())); w.writeheader(); w.writerows(summary["unpaired"])
    with open(outdir / "paired_cells.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["pair", "n_paired_items", "n_units", "only_candidate_items", "only_baseline_items",
                  "mean_candidate", "mean_baseline", "delta_mean", "ci95_lo", "ci95_hi",
                  "units_better", "units_worse", "units_tied", "caps_candidate_items", "caps_baseline_items",
                  "caps_cand_only", "caps_base_only"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for name, v in summary["paired"].items():
            if "per_language" in v or "macro_delta" in v: continue
            w.writerow({"pair": name, "n_paired_items": v["n_paired_items"], "n_units": v["n_units"],
                        "only_candidate_items": v["only_candidate_items"], "only_baseline_items": v["only_baseline_items"],
                        "mean_candidate": v["mean_candidate"], "mean_baseline": v["mean_baseline"],
                        "delta_mean": v["delta_mean"], "ci95_lo": v["ci95"][0], "ci95_hi": v["ci95"][1],
                        "units_better": v["units_better"], "units_worse": v["units_worse"], "units_tied": v["units_tied"],
                        "caps_candidate_items": v["caps_candidate_items"], "caps_baseline_items": v["caps_baseline_items"],
                        "caps_cand_only": v["caps_cand_only"], "caps_base_only": v["caps_base_only"]})
    with open(outdir / "paired_pv.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["pair", "scope", "language", "valid", "n_paired_items", "n_units", "mean_candidate", "mean_baseline",
                  "delta_mean", "ci95_lo", "ci95_hi", "caps_candidate_items", "caps_baseline_items"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for name, v in summary["paired"].items():
            if "per_language" not in v: continue
            base = name.replace("PV_SEQZ1_vs_", "")
            for lang, pv in v["per_language"].items():
                w.writerow({"pair": base, "scope": "per_language", "language": lang, "valid": pv["valid"],
                            "n_paired_items": pv["n_paired_items"], "n_units": pv["n_units"],
                            "mean_candidate": pv["mean_candidate"], "mean_baseline": pv["mean_baseline"],
                            "delta_mean": pv["delta_mean"], "ci95_lo": pv["ci95"][0], "ci95_hi": pv["ci95"][1],
                            "caps_candidate_items": pv["caps_candidate_items"], "caps_baseline_items": pv["caps_baseline_items"]})
            for scope, pv in [("pooled_valid", v["pooled_valid"]), ("pooled_all", v["pooled_all"])]:
                w.writerow({"pair": base, "scope": scope, "language": "ALL", "valid": scope == "pooled_valid",
                            "n_paired_items": pv["n_paired_items"], "n_units": pv["n_units"],
                            "mean_candidate": pv["mean_candidate"], "mean_baseline": pv["mean_baseline"],
                            "delta_mean": pv["delta_mean"], "ci95_lo": pv["ci95"][0], "ci95_hi": pv["ci95"][1],
                            "caps_candidate_items": pv["caps_candidate_items"], "caps_baseline_items": pv["caps_baseline_items"]})
            mv = v["macro_valid"]
            w.writerow({"pair": base, "scope": "macro_valid_stratified", "language": "MACRO", "valid": True,
                        "n_paired_items": "", "n_units": sum(mv["per_lang_n"].values()), "mean_candidate": "",
                        "mean_baseline": "", "delta_mean": mv["macro_delta"], "ci95_lo": mv["macro_ci95"][0],
                        "ci95_hi": mv["macro_ci95"][1], "caps_candidate_items": "", "caps_baseline_items": ""})
    with open(outdir / "telemetry_rows.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["arm", "step", "flow", "total", "eos", "anchor_z", "anchor_z_weighted_over_flow_derived",
                  "anchor_vel", "anchor_vel_ratio", "anchor_vel_weighted_ratio", "anchor_vel_rel", "anchor_eos",
                  "anchor_eos_ratio", "anchor_eos_weighted_ratio"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for arm, t in summary["telemetry"].items():
            for r in t.get("rows", []): w.writerow({"arm": arm, **r})
    print(json.dumps({"missing": missing, "paired_keys": sorted(summary["paired"].keys()),
                      "telemetry_SEQZ1_keys_has_zratio": [summary["telemetry"]["SEQZ1"].get("has_anchor_z_ratio_field"),
                                                           summary["telemetry"]["SEQZ1"].get("has_anchor_z_weighted_ratio_field")]},
                     ensure_ascii=False, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

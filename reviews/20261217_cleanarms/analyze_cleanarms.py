#!/usr/bin/env python3
"""Clean-arm paired readouts (2026-12-17 night): SEQZ2-S11 (A), SEQDIST-S23C (B),
SEQREP-S23R (C), and the B-C distillation-gain contrast (cross_bc).

Adapted from reviews/20261217_seqdereplay/analyze_seqdereplay.py (same
paired/macro/unpaired/telemetry/config semantics, same bootstrap seed/n).
Primary CIs are cross-checked with the deployed STIT paired tool
(experiments/nc1/paired_recognition.py) run separately per arm.

usage: analyze_cleanarms.py NC1_ROOT OUTDIR PROFILE
  profile a_seqz2  (dgx2 mirror): SEQZ2 vs DEACQ-S11 parent, vs SEQDIST-S11 lambda1
  profile b_s23c   (dgx2 mirror): SEQDIST-S23C vs DEACQ-S23 parent (+ old SEQDIST-S23 config)
  profile c_s23r   (dgx):         SEQREP-S23R vs DEACQ-S23 parent
  profile cross_bc (dgx2 mirror): SEQDIST-S23C vs SEQREP-S23R (s23 distillation gain)
All panels tolerate a missing PV/ES recognition file (recorded in `missing`).
"""
from __future__ import annotations
import collections, csv, json, random, statistics, sys
from pathlib import Path

BOOT = 20000
SEED = 20261217

PROFILES = {
    "a_seqz2": {
        "arms": {
            "SEQZ2": {
                "DE": "SEQZ2-S11DE-EMA/SEQZ2-S11DE-EMA_preserve/recognition.json",
                "ES": "SEQZ2-S11ES-EMA/SEQZ2-S11ES-EMA_preserve/recognition.json",
                "PV": "SEQZ2-S11PV500-EMA/SEQZ2-S11PV500-EMA_preserve/recognition.json",
            },
            "SEQDIST1": {
                "DE": "SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json",
                "ES": "SEQDIST-S11ES-EMA/SEQDIST-S11ES-EMA_preserve/recognition.json",
                "PV": "SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json",
            },
            "DEACQ_parent": {
                "DE": "DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json",
                "PV": "DEACQ-S11PV500-EMA/DEACQ-S11PV500-EMA_preserve/recognition.json",
            },
        },
        "de_pairs": [("SEQZ2", "DEACQ_parent"), ("SEQZ2", "SEQDIST1"), ("SEQDIST1", "DEACQ_parent")],
        "es_pairs": [("SEQZ2", "SEQDIST1")],
        "pv_pairs": [("SEQZ2", "DEACQ_parent"), ("SEQZ2", "SEQDIST1"), ("SEQDIST1", "DEACQ_parent")],
        "telemetry": {"SEQZ2": "SEQZ2-S11/train/train_telemetry.jsonl",
                      "SEQDIST1": "SEQDIST-S11/train/train_telemetry.jsonl"},
        "configs": {"SEQZ2": "SEQZ2-S11/train/config.json",
                    "SEQDIST1": "SEQDIST-S11/train/config.json",
                    "DEACQ_parent": "DEACQ-S11/train/config.json"},
    },
    "b_s23c": {
        "arms": {
            "SEQDIST23C": {
                "DE": "SEQDIST-S23CDE-EMA/SEQDIST-S23CDE-EMA_preserve/recognition.json",
                "ES": "SEQDIST-S23CES-EMA/SEQDIST-S23CES-EMA_preserve/recognition.json",
                "PV": "SEQDIST-S23CPV500-EMA/SEQDIST-S23CPV500-EMA_preserve/recognition.json",
            },
            "SEQDIST23_old": {
                "DE": "SEQDIST-S23DE-EMA/SEQDIST-S23DE-EMA_preserve/recognition.json",
                "ES": "SEQDIST-S23ES-EMA/SEQDIST-S23ES-EMA_preserve/recognition.json",
                "PV": "SEQDIST-S23PV500-EMA/SEQDIST-S23PV500-EMA_preserve/recognition.json",
            },
            "DEACQ23_parent": {
                "DE": "DEACQ-S23E500-EMA/DEACQ-S23E500-EMA_preserve/recognition.json",
                "PV": "DEACQ-S23PV500-EMA/DEACQ-S23PV500-EMA_preserve/recognition.json",
            },
        },
        "de_pairs": [("SEQDIST23C", "DEACQ23_parent"), ("SEQDIST23C", "SEQDIST23_old"), ("SEQDIST23_old", "DEACQ23_parent")],
        "es_pairs": [("SEQDIST23C", "SEQDIST23_old")],
        "pv_pairs": [("SEQDIST23C", "DEACQ23_parent"), ("SEQDIST23C", "SEQDIST23_old")],
        "telemetry": {"SEQDIST23C": "SEQDIST-S23C/train/train_telemetry.jsonl",
                      "SEQDIST23_old": "SEQDIST-S23/train/train_telemetry.jsonl"},
        "configs": {"SEQDIST23C": "SEQDIST-S23C/train/config.json",
                    "SEQDIST23_old": "SEQDIST-S23/train/config.json",
                    "DEACQ23_parent": "DEACQ-S23/train/config.json"},
    },
    "c_s23r": {
        "arms": {
            "SEQREP23R": {
                "DE": "SEQREP-S23RDE-EMA/SEQREP-S23RDE-EMA_preserve/recognition.json",
                "ES": "SEQREP-S23RES-EMA/SEQREP-S23RES-EMA_preserve/recognition.json",
                "PV": "SEQREP-S23RPV500-EMA/SEQREP-S23RPV500-EMA_preserve/recognition.json",
            },
            "DEACQ23_parent": {
                "DE": "DEACQ-S23E500-EMA/DEACQ-S23E500-EMA_preserve/recognition.json",
                "PV": "DEACQ-S23PV500-EMA/DEACQ-S23PV500-EMA_preserve/recognition.json",
            },
        },
        "de_pairs": [("SEQREP23R", "DEACQ23_parent")],
        "es_pairs": [],
        "pv_pairs": [("SEQREP23R", "DEACQ23_parent")],
        "telemetry": {"SEQREP23R": "SEQREP-S23R/train/train_telemetry.jsonl"},
        "configs": {"SEQREP23R": "SEQREP-S23R/train/config.json",
                    "DEACQ23_parent": "DEACQ-S23/train/config.json"},
    },
    "cross_bc": {
        "arms": {
            "SEQDIST23C": {
                "DE": "SEQDIST-S23CDE-EMA/SEQDIST-S23CDE-EMA_preserve/recognition.json",
                "ES": "SEQDIST-S23CES-EMA/SEQDIST-S23CES-EMA_preserve/recognition.json",
                "PV": "SEQDIST-S23CPV500-EMA/SEQDIST-S23CPV500-EMA_preserve/recognition.json",
            },
            "SEQREP23R": {
                "DE": "SEQREP-S23RDE-EMA/SEQREP-S23RDE-EMA_preserve/recognition.json",
                "ES": "SEQREP-S23RES-EMA/SEQREP-S23RES-EMA_preserve/recognition.json",
                "PV": "SEQREP-S23RPV500-EMA/SEQREP-S23RPV500-EMA_preserve/recognition.json",
            },
            "DEACQ23_parent": {
                "DE": "DEACQ-S23E500-EMA/DEACQ-S23E500-EMA_preserve/recognition.json",
                "PV": "DEACQ-S23PV500-EMA/DEACQ-S23PV500-EMA_preserve/recognition.json",
            },
        },
        "de_pairs": [("SEQDIST23C", "SEQREP23R"), ("SEQDIST23C", "DEACQ23_parent"), ("SEQREP23R", "DEACQ23_parent")],
        "es_pairs": [("SEQDIST23C", "SEQREP23R")],
        "pv_pairs": [("SEQDIST23C", "SEQREP23R"), ("SEQDIST23C", "DEACQ23_parent"), ("SEQREP23R", "DEACQ23_parent")],
        "telemetry": {},
        "configs": {},
    },
}

def load(root: Path, rel: str):
    p = root / rel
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
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(0.025 * (boot - 1))], means[int(0.975 * (boot - 1))])

def paired(cand_doc, base_doc, lang=None, valid_only=False, rng=None):
    cand, base = items_by_key(cand_doc), items_by_key(base_doc)
    vl = base_doc.get("valid_languages") or {}
    keys = sorted(set(cand) & set(base))
    if lang: keys = [k for k in keys if k[0] == lang]
    if valid_only: keys = [k for k in keys if vl.get(k[0], False)]
    cand_u, base_u = unit_values(cand), unit_values(base)
    units = sorted({(k[0], k[1]) for k in keys})
    diffs = [cand_u[u] - base_u[u] for u in units if u in cand_u and u in base_u]
    caps_c = sum(1 for k in keys if cand[k]["hit_max_frames"])
    caps_b = sum(1 for k in keys if base[k]["hit_max_frames"])
    both = collections.Counter((bool(cand[k]["hit_max_frames"]), bool(base[k]["hit_max_frames"])) for k in keys)
    lo, hi = boot_ci(diffs, rng) if rng else (None, None)
    neg = sum(1 for d in diffs if d < 0); pos = sum(1 for d in diffs if d > 0)
    def in_scope(d):
        ks = set(d)
        if lang: ks = {k for k in ks if k[0] == lang}
        if valid_only: ks = {k for k in ks if vl.get(k[0], False)}
        return ks
    n_cand_scope, n_base_scope = len(in_scope(cand)), len(in_scope(base))
    return {
        "n_paired_items": len(keys), "n_units": len(diffs),
        "n_candidate_items_scope": n_cand_scope, "n_baseline_items_scope": n_base_scope,
        "coverage_vs_candidate": (len(keys) / n_cand_scope if n_cand_scope else None),
        "coverage_vs_baseline": (len(keys) / n_base_scope if n_base_scope else None),
        "only_candidate_items": len(set(cand) - set(base)), "only_baseline_items": len(set(base) - set(cand)),
        "mean_candidate": statistics.fmean([cand_u[u] for u in units if u in cand_u]) if units else None,
        "mean_baseline": statistics.fmean([base_u[u] for u in units if u in base_u]) if units else None,
        "delta_mean": (statistics.fmean(diffs) if diffs else None),
        "ci95": [lo, hi], "units_better": neg, "units_worse": pos, "units_tied": len(diffs) - neg - pos,
        "caps_candidate_items": caps_c, "caps_baseline_items": caps_b,
        "caps_both": both.get((True, True), 0), "caps_cand_only": both.get((True, False), 0),
        "caps_base_only": both.get((False, True), 0),
    }

def macro_paired(cand_doc, base_doc, rng):
    cand, base = items_by_key(cand_doc), items_by_key(base_doc)
    vl = base_doc.get("valid_languages") or {}
    cand_u, base_u = unit_values(cand), unit_values(base)
    langs = sorted({k[0] for k in set(cand_u) & set(base_u) if vl.get(k[0], False)})
    per_lang = {lang: [cand_u[u] - base_u[u] for u in sorted(set(cand_u) & set(base_u)) if u[0] == lang]
                for lang in langs}
    point = statistics.fmean([statistics.fmean(v) for v in per_lang.values()]) if per_lang else None
    boots = []
    for _ in range(BOOT):
        boots.append(statistics.fmean([
            sum(ds[rng.randrange(len(ds))] for _ in range(len(ds))) / len(ds) for ds in per_lang.values()]))
    boots.sort()
    return {"languages": langs, "per_lang_n": {k: len(v) for k, v in per_lang.items()},
            "per_lang_delta": {k: statistics.fmean(v) for k, v in per_lang.items()},
            "macro_delta": point,
            "macro_ci95": [boots[int(0.025 * (BOOT - 1))], boots[int(0.975 * (BOOT - 1))]] if boots else [None, None]}

def caps_counts(doc):
    vl = doc.get("valid_languages") or {}
    items = doc["items"]
    return {
        "caps_all_lang": sum(1 for i in items if i.get("hit_max_frames")),
        "caps_valid_only": sum(1 for i in items if i.get("hit_max_frames") and vl.get(str(i["language"]), False)),
        "n_items": len(items),
        "valid_languages": vl,
        "caps_by_lang": {lang: sum(1 for i in items if i.get("hit_max_frames") and str(i["language"]) == lang)
                         for lang in sorted({str(i["language"]) for i in items})},
    }

def unpaired_row(arm, panel, doc):
    agg = doc.get("by_condition_language") or {}
    rows = []
    for key in sorted(agg):
        lang = key.split("|")[-1]
        a = agg[key]
        items = [i for i in doc["items"] if str(i["language"]) == lang]
        rows.append({
            "arm": arm, "panel": panel, "language": lang, "valid": bool(a.get("valid")),
            "status_doc": doc.get("status"), "n_items": len(items),
            "pooled_per": a.get("per"), "mean_utt_per": a.get("mean_utterance_per"),
            "agg_caps_rate": a.get("hit_max_frames_rate"),
            "caps": sum(1 for i in items if i.get("hit_max_frames")),
        })
    return rows

def telemetry_summary(path):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    keys = ["flow", "total", "eos", "anchor_vel", "anchor_vel_ratio", "anchor_vel_weighted_ratio",
            "anchor_vel_rel", "anchor_vel_null", "anchor_vel_null_ratio", "anchor_vel_null_weighted_ratio",
            "anchor_vel_null_rel", "anchor_vel_null_frac", "anchor_vel_null_rows",
            "anchor_eos", "anchor_eos_ratio", "anchor_eos_weighted_ratio", "anchor_z"]
    def stats(vals):
        vals = [v for v in vals if v is not None]
        if not vals: return None
        s = sorted(vals)
        return {"n": len(vals), "first": vals[0], "median": statistics.median(vals),
                "mean": statistics.fmean(vals), "min": s[0], "max": s[-1], "last": vals[-1]}
    out = {"n_rows": len(rows), "steps": [r.get("step") for r in rows],
           "keys_present_first_row": sorted(rows[0].keys())}
    late = [r for r in rows if (r.get("step") or 0) >= 50]
    early = [r for r in rows if (r.get("step") or 0) <= 10]
    for k in keys:
        out[f"all_{k}"] = stats([r.get(k) for r in rows])
        out[f"late_ge50_{k}"] = stats([r.get(k) for r in late])
        out[f"early_le10_{k}"] = stats([r.get(k) for r in early])
    out["rows"] = [{k: r.get(k) for k in ["step", "flow", "total", "eos", "anchor_vel", "anchor_vel_ratio",
                                           "anchor_vel_weighted_ratio", "anchor_vel_rel",
                                           "anchor_vel_null", "anchor_vel_null_ratio",
                                           "anchor_vel_null_weighted_ratio", "anchor_vel_null_rel",
                                           "anchor_vel_null_frac", "anchor_vel_null_rows", "anchor_eos",
                                           "anchor_eos_ratio", "anchor_eos_weighted_ratio", "anchor_z"]}
                   for r in rows]
    return out

CONFIG_FIELDS = ["replay_languages", "replay_rows", "replay_rows_by_language",
                 "anchor_vel_weight", "anchor_vel_null_prob", "anchor_eos_weight",
                 "anchor_z_weight", "steps", "seed", "donor_share",
                 "donor_language", "parent", "replay_manifest", "donor_manifest",
                 "manifests_sha256"]

def config_summary(root, rel):
    p = root / rel
    if not p.exists(): return {"missing": str(p)}
    cfg = json.loads(p.read_text(encoding="utf-8"))
    out = {k: cfg.get(k) for k in CONFIG_FIELDS}
    out["options_subset"] = {k: (cfg.get("options") or {}).get(k) for k in
                             ["replay_languages", "anchor_vel_weight", "anchor_vel_null_prob",
                              "anchor_eos_weight", "anchor_z_weight"]}
    return out

def main(argv):
    root, outdir = Path(argv[1]), Path(argv[2])
    profile = argv[3]
    cfg = PROFILES[profile]
    outdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    docs, missing = {}, []
    for arm, panels in cfg["arms"].items():
        docs[arm] = {}
        for panel, rel in panels.items():
            d = load(root, rel)
            if d is None: missing.append(f"{arm}/{panel}: {rel}")
            docs[arm][panel] = d
    summary = {"profile": profile, "missing": missing, "bootstrap_n": BOOT, "bootstrap_seed": SEED,
               "unpaired": [], "paired": {}, "caps": {}, "telemetry": {}, "configs": {}}
    for arm in cfg["arms"]:
        for panel in cfg["arms"][arm]:
            if docs[arm][panel] is not None:
                summary["unpaired"] += unpaired_row(arm, panel, docs[arm][panel])
                summary["caps"][f"{arm}/{panel}"] = caps_counts(docs[arm][panel])
    for cand, base in cfg["de_pairs"]:
        if docs[cand]["DE"] is not None and docs[base]["DE"] is not None:
            summary["paired"][f"DE_{cand}_vs_{base}"] = paired(docs[cand]["DE"], docs[base]["DE"], lang="de", rng=rng)
    for cand, base in cfg["es_pairs"]:
        if docs[cand].get("ES") is not None and docs[base].get("ES") is not None:
            summary["paired"][f"ES_{cand}_vs_{base}"] = paired(docs[cand]["ES"], docs[base]["ES"], lang="es", rng=rng)
    for cand, base in cfg["pv_pairs"]:
        if docs[cand]["PV"] is None or docs[base]["PV"] is None: continue
        entry = {"per_language": {},
                 "pooled_valid": paired(docs[cand]["PV"], docs[base]["PV"], valid_only=True, rng=rng),
                 "pooled_all": paired(docs[cand]["PV"], docs[base]["PV"], rng=rng)}
        vl = docs[base]["PV"].get("valid_languages") or {}
        for lang in sorted({str(i["language"]) for i in docs[cand]["PV"]["items"]}):
            entry["per_language"][lang] = {**paired(docs[cand]["PV"], docs[base]["PV"], lang=lang, rng=rng),
                                           "valid": bool(vl.get(lang, False))}
        entry["macro_valid"] = macro_paired(docs[cand]["PV"], docs[base]["PV"], rng)
        summary["paired"][f"PV_{cand}_vs_{base}"] = entry
    for name, rel in cfg["telemetry"].items():
        p = root / rel
        summary["telemetry"][name] = telemetry_summary(p) if p.exists() else {"missing": str(p)}
    for name, rel in cfg["configs"].items():
        summary["configs"][name] = config_summary(root, rel)
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if summary["unpaired"]:
        with open(outdir / "unpaired.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary["unpaired"][0].keys())); w.writeheader(); w.writerows(summary["unpaired"])
    for prefix, fname in [("DE_", "paired_de.csv"), ("ES_", "paired_es.csv")]:
        rows = [(n, v) for n, v in summary["paired"].items() if n.startswith(prefix)]
        if not rows: continue
        with open(outdir / fname, "w", newline="", encoding="utf-8") as f:
            fields = ["pair", "n_paired_items", "n_units", "n_candidate_items_scope", "n_baseline_items_scope",
                      "coverage_vs_candidate", "coverage_vs_baseline", "mean_candidate", "mean_baseline", "delta_mean", "ci95_lo", "ci95_hi",
                      "units_better", "units_worse", "units_tied", "caps_candidate_items", "caps_baseline_items", "caps_cand_only", "caps_base_only"]
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for n, v in rows:
                w.writerow({"pair": n, "n_paired_items": v["n_paired_items"], "n_units": v["n_units"],
                            "n_candidate_items_scope": v["n_candidate_items_scope"], "n_baseline_items_scope": v["n_baseline_items_scope"],
                            "coverage_vs_candidate": v["coverage_vs_candidate"], "coverage_vs_baseline": v["coverage_vs_baseline"],
                            "mean_candidate": v["mean_candidate"], "mean_baseline": v["mean_baseline"],
                            "delta_mean": v["delta_mean"], "ci95_lo": v["ci95"][0], "ci95_hi": v["ci95"][1],
                            "units_better": v["units_better"], "units_worse": v["units_worse"], "units_tied": v["units_tied"],
                            "caps_candidate_items": v["caps_candidate_items"], "caps_baseline_items": v["caps_baseline_items"],
                            "caps_cand_only": v["caps_cand_only"], "caps_base_only": v["caps_base_only"]})
    pv_keys = [n for n in summary["paired"] if n.startswith("PV_")]
    if pv_keys:
        with open(outdir / "paired_pv.csv", "w", newline="", encoding="utf-8") as f:
            fields = ["pair", "scope", "language", "valid", "n_paired_items", "n_units", "mean_candidate", "mean_baseline",
                      "delta_mean", "ci95_lo", "ci95_hi", "caps_candidate_items", "caps_baseline_items"]
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for n in pv_keys:
                v = summary["paired"][n]
                for lang, pv in v["per_language"].items():
                    w.writerow({"pair": n[3:], "scope": "per_language", "language": lang, "valid": pv["valid"],
                            "n_paired_items": pv["n_paired_items"], "n_units": pv["n_units"],
                            "mean_candidate": pv["mean_candidate"], "mean_baseline": pv["mean_baseline"], "delta_mean": pv["delta_mean"],
                            "ci95_lo": pv["ci95"][0], "ci95_hi": pv["ci95"][1],
                            "caps_candidate_items": pv["caps_candidate_items"], "caps_baseline_items": pv["caps_baseline_items"]})
                for scope, pv in [("pooled_valid", v["pooled_valid"]), ("pooled_all", v["pooled_all"])]:
                    w.writerow({"pair": n[3:], "scope": scope, "language": "ALL", "valid": scope == "pooled_valid",
                            "n_paired_items": pv["n_paired_items"], "n_units": pv["n_units"],
                            "mean_candidate": pv["mean_candidate"], "mean_baseline": pv["mean_baseline"],
                            "delta_mean": pv["delta_mean"], "ci95_lo": pv["ci95"][0], "ci95_hi": pv["ci95"][1],
                            "caps_candidate_items": pv["caps_candidate_items"], "caps_baseline_items": pv["caps_baseline_items"]})
                mv = v["macro_valid"]
                w.writerow({"pair": n[3:], "scope": "macro_valid_stratified", "language": "MACRO", "valid": True,
                        "n_paired_items": "", "n_units": sum(mv["per_lang_n"].values()), "mean_candidate": "",
                        "mean_baseline": "", "delta_mean": mv["macro_delta"],
                        "ci95_lo": mv["macro_ci95"][0], "ci95_hi": mv["macro_ci95"][1],
                        "caps_candidate_items": "", "caps_baseline_items": ""})
    with open(outdir / "telemetry_rows.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["arm", "step", "flow", "total", "eos", "anchor_vel", "anchor_vel_ratio", "anchor_vel_weighted_ratio",
                  "anchor_vel_rel", "anchor_vel_null", "anchor_vel_null_ratio", "anchor_vel_null_weighted_ratio",
                  "anchor_vel_null_rel", "anchor_vel_null_frac", "anchor_vel_null_rows",
                  "anchor_eos", "anchor_eos_ratio", "anchor_eos_weighted_ratio", "anchor_z"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for arm, t in summary["telemetry"].items():
            for r in t.get("rows", []): w.writerow({"arm": arm, **r})
    print(json.dumps({"profile": profile, "missing": missing, "paired_keys": sorted(summary["paired"].keys()),
                      "caps": summary["caps"]}, ensure_ascii=False, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

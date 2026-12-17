#!/usr/bin/env python3
"""SEQDIST-S11 paired readout analysis (pure stdlib; run on dgx via $STAGE/cpu.sh).

Reads recognition.json files + train_telemetry.jsonl under the nc1 exp root and writes
summary.json + CSVs to the output directory. Paired CIs here are percentile bootstraps
over items (units = filename; one seed per item in these panels) with a fixed seed.
The official STIT paired tool (experiments/nc1/paired_recognition.py) is run separately
and cross-checked; this script adds the stratified macro-over-valid-languages bootstrap
that the pooled STIT ALL_CALIBRATED entry does not provide.

usage: analyze_seqdist.py NC1_ROOT OUTDIR
"""
from __future__ import annotations
import collections, csv, json, math, random, statistics, sys
from pathlib import Path

BOOT = 20000
SEED = 20261217

ARMS = {
    "SEQDIST": {
        "DE": "SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json",
        "ES": "SEQDIST-S11ES-EMA/SEQDIST-S11ES-EMA_preserve/recognition.json",
        "PV": "SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json",
    },
    "DEACQ_parent": {
        "DE": "DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json",
        "PV": "DEACQ-S11PV500-EMA/DEACQ-S11PV500-EMA_preserve/recognition.json",
    },
    "SEQREP": {
        "DE": "SEQREP-S11DE-EMA/SEQREP-S11DE-EMA_preserve/recognition.json",
        "PV": "SEQREP-S11PV500-EMA/SEQREP-S11PV500-EMA_preserve/recognition.json",
    },
    "SEQANCH_extra": {
        "DE": "SEQANCH-S11DE-EMA/SEQANCH-S11DE-EMA_preserve/recognition.json",
        "PV": "SEQANCH-S11PV500-EMA/SEQANCH-S11PV500-EMA_preserve/recognition.json",
    },
    "SEQ_control": {
        "DE": "SEQDEESR-S11DE500-EMA/SEQDEESR-S11DE500-EMA_preserve/recognition.json",
        "PV": "SEQDEESR-S11PV500-EMA/SEQDEESR-S11PV500-EMA_preserve/recognition.json",
    },
}
# arms whose recognition file must exist for the primary readout (SEQANCH/SEQ are extras)
PRIMARY = ["SEQDIST", "DEACQ_parent", "SEQREP"]

def load(root: Path, rel: str):
    p = root / rel
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))

def items_by_key(doc):
    """Keyed by (language, filename, seed): the PV panel carries two generation seeds
    (11 and 29) per sentence; DE/ES carry seed 11 only. Paired statistics use the
    sentence as the unit (STIT semantics: per-unit value = mean over its seeds)."""
    out = {}
    for i in doc["items"]:
        key = (str(i["language"]), str(i["filename"]), str(i.get("seed")))
        assert key not in out, f"duplicate {key}"
        out[key] = i
    return out

def unit_values(by_key):
    """(lang, filename) -> mean item PER over seeds, plus per-seed dict."""
    units = {}
    for (lang, fn, seed), i in by_key.items():
        v = per_item(i)
        if v is None: continue
        units.setdefault((lang, fn), {})[seed] = v
    return {k: statistics.fmean(v.values()) for k, v in units.items()}

def per_item(i):
    return i["edits"] / i["ref_len"] if i.get("ref_len") else None

def boot_ci(diffs, rng, boot=BOOT):
    n = len(diffs)
    if n == 0:
        return (None, None)
    means = []
    idx = list(range(n))
    for _ in range(boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * (boot - 1))]
    hi = means[int(0.975 * (boot - 1))]
    return (lo, hi)

def paired(cand_doc, base_doc, lang=None, valid_only=False, rng=None):
    cand, base = items_by_key(cand_doc), items_by_key(base_doc)
    vl = base_doc.get("valid_languages") or {}
    keys = sorted(set(cand) & set(base))          # seed-matched items
    if lang:
        keys = [k for k in keys if k[0] == lang]
    if valid_only:
        keys = [k for k in keys if vl.get(k[0], False)]
    cand_u, base_u = unit_values(cand), unit_values(base)
    units = sorted({(k[0], k[1]) for k in keys})
    diffs, caps_c, caps_b = [], 0, 0
    both_caps = collections.Counter()
    for u in units:
        if u in cand_u and u in base_u:
            diffs.append(cand_u[u] - base_u[u])
    for k in keys:
        caps_c += bool(cand[k]["hit_max_frames"]); caps_b += bool(base[k]["hit_max_frames"])
        both_caps[(bool(cand[k]["hit_max_frames"]), bool(base[k]["hit_max_frames"]))] += 1
    lo, hi = boot_ci(diffs, rng) if rng else (None, None)
    neg = sum(1 for d in diffs if d < 0); pos = sum(1 for d in diffs if d > 0); zero = len(diffs) - neg - pos
    return {
        "n_paired_items": len(keys), "n_units": len(diffs),
        "only_candidate_items": len(set(cand) - set(base)), "only_baseline_items": len(set(base) - set(cand)),
        "mean_candidate": statistics.fmean([cand_u[u] for u in units if u in cand_u]) if units else None,
        "mean_baseline": statistics.fmean([base_u[u] for u in units if u in base_u]) if units else None,
        "delta_mean": (statistics.fmean(diffs) if diffs else None),
        "ci95": [lo, hi], "units_better": neg, "units_worse": pos, "units_tied": zero,
        "caps_candidate_items": caps_c, "caps_baseline_items": caps_b,
        "caps_both": both_caps.get((True, True), 0), "caps_cand_only": both_caps.get((True, False), 0),
        "caps_base_only": both_caps.get((False, True), 0),
    }

def macro_paired(cand_doc, base_doc, rng):
    """Unweighted mean over valid languages of per-language paired mean delta.
    Stratified bootstrap: resample items within each valid language, recompute macro."""
    cand, base = items_by_key(cand_doc), items_by_key(base_doc)
    vl = base_doc.get("valid_languages") or {}
    cand_u, base_u = unit_values(cand), unit_values(base)
    langs = sorted({k[0] for k in set(cand_u) & set(base_u) if vl.get(k[0], False)})
    per_lang_diffs = {}
    for lang in langs:
        ds = [cand_u[u] - base_u[u] for u in sorted(set(cand_u) & set(base_u)) if u[0] == lang]
        per_lang_diffs[lang] = ds
    point = statistics.fmean([statistics.fmean(v) for v in per_lang_diffs.values()])
    boots = []
    for _ in range(BOOT):
        vals = []
        for lang, ds in per_lang_diffs.items():
            n = len(ds)
            vals.append(sum(ds[rng.randrange(n)] for _ in range(n)) / n)
        boots.append(statistics.fmean(vals))
    boots.sort()
    return {"languages": langs, "per_lang_n": {k: len(v) for k, v in per_lang_diffs.items()},
            "per_lang_delta": {k: statistics.fmean(v) for k, v in per_lang_diffs.items()},
            "macro_delta": point, "macro_ci95": [boots[int(0.025 * (BOOT - 1))], boots[int(0.975 * (BOOT - 1))]]}

def unpaired_row(arm, panel, doc):
    vl = doc.get("valid_languages") or {}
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
            "caps_valid_only_def": sum(1 for i in items if i.get("hit_max_frames")) if a.get("valid") else 0,
        })
    return rows

def telemetry_summary(path):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    keys = ["flow", "total", "eos", "anchor_vel", "anchor_vel_ratio", "anchor_vel_weighted_ratio",
            "anchor_vel_rel", "anchor_eos", "anchor_eos_ratio", "anchor_eos_weighted_ratio", "anchor_z"]
    def stats(vals):
        vals = [v for v in vals if v is not None]
        if not vals: return None
        s = sorted(vals)
        return {"n": len(vals), "first": vals[0], "median": statistics.median(vals),
                "mean": statistics.fmean(vals), "min": s[0], "max": s[-1], "last": vals[-1]}
    out = {"n_rows": len(rows), "steps": [r.get("step") for r in rows], "keys_present_first_row": sorted(rows[0].keys())}
    late = [r for r in rows if (r.get("step") or 0) >= 50]
    early = [r for r in rows if (r.get("step") or 0) <= 10]
    for k in keys:
        out[f"all_{k}"] = stats([r.get(k) for r in rows])
        out[f"late_ge50_{k}"] = stats([r.get(k) for r in late])
        out[f"early_le10_{k}"] = stats([r.get(k) for r in early])
    # loss-share reconstruction at each row: total = flow + eos_weight*eos + eos_anchor_w*anchor_eos + vel_w*anchor_vel (+ z term if any)
    # use reported fields only; shares vs total/flow reported descriptively
    share_rows = []
    for r in rows:
        if r.get("anchor_vel") is not None and r.get("flow"):
            share_rows.append({"step": r["step"], "vel_over_flow": r["anchor_vel"] / r["flow"],
                               "vel_over_total": r["anchor_vel"] / r["total"] if r.get("total") else None})
    out["vel_share"] = share_rows
    out["rows"] = [{k: r.get(k) for k in ["step", "flow", "total", "eos", "anchor_vel", "anchor_vel_weighted_ratio",
                                          "anchor_vel_rel", "anchor_eos", "anchor_eos_ratio", "anchor_eos_weighted_ratio"]}
                   for r in rows]
    return out

def main(argv):
    root, outdir = Path(argv[1]), Path(argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    docs, missing = {}, []
    for arm, panels in ARMS.items():
        docs[arm] = {}
        for panel, rel in panels.items():
            d = load(root, rel)
            if d is None:
                missing.append(f"{arm}/{panel}: {rel}")
            docs[arm][panel] = d
    summary = {"missing": missing, "bootstrap_n": BOOT, "bootstrap_seed": SEED, "unpaired": [], "paired": {}}
    # unpaired
    for arm in ARMS:
        for panel in ARMS[arm]:
            if docs[arm][panel] is not None:
                summary["unpaired"] += unpaired_row(arm, panel, docs[arm][panel])
    # paired DE: SEQDIST vs each baseline
    if docs["SEQDIST"]["DE"] is not None:
        for base_arm in ["DEACQ_parent", "SEQREP", "SEQANCH_extra", "SEQ_control"]:
            if docs[base_arm]["DE"] is None: continue
            summary["paired"][f"DE_SEQDIST_vs_{base_arm}"] = paired(docs["SEQDIST"]["DE"], docs[base_arm]["DE"], lang="de", rng=rng)
        # also SEQREP vs parent and SEQ vs parent for context (same instrument)
        for cand_arm, base_arm in [("SEQREP", "DEACQ_parent"), ("SEQ_control", "DEACQ_parent"), ("SEQANCH_extra", "DEACQ_parent")]:
            if docs[cand_arm]["DE"] is not None and docs[base_arm]["DE"] is not None:
                summary["paired"][f"DE_{cand_arm}_vs_{base_arm}"] = paired(docs[cand_arm]["DE"], docs[base_arm]["DE"], lang="de", rng=rng)
    # paired PV per-language + macro
    if docs["SEQDIST"]["PV"] is not None:
        for base_arm in ["DEACQ_parent", "SEQREP", "SEQANCH_extra", "SEQ_control"]:
            if docs[base_arm]["PV"] is None: continue
            entry = {"per_language": {}, "pooled_valid": paired(docs["SEQDIST"]["PV"], docs[base_arm]["PV"], valid_only=True, rng=rng),
                     "pooled_all": paired(docs["SEQDIST"]["PV"], docs[base_arm]["PV"], rng=rng)}
            vl = docs[base_arm]["PV"].get("valid_languages") or {}
            for lang in sorted({str(i["language"]) for i in docs["SEQDIST"]["PV"]["items"]}):
                entry["per_language"][lang] = {**paired(docs["SEQDIST"]["PV"], docs[base_arm]["PV"], lang=lang, rng=rng),
                                               "valid": bool(vl.get(lang, False))}
            entry["macro_valid"] = macro_paired(docs["SEQDIST"]["PV"], docs[base_arm]["PV"], rng)
            summary["paired"][f"PV_SEQDIST_vs_{base_arm}"] = entry
    # telemetry
    summary["telemetry"] = {}
    for name, rel in [("SEQDIST", "SEQDIST-S11/train/train_telemetry.jsonl"),
                      ("SEQREP", "SEQREP-S11/train/train_telemetry.jsonl")]:
        p = root / rel
        summary["telemetry"][name] = telemetry_summary(p) if p.exists() else {"missing": str(p)}
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # CSVs
    with open(outdir / "unpaired.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary["unpaired"][0].keys())); w.writeheader(); w.writerows(summary["unpaired"])
    with open(outdir / "paired_de.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["pair", "n_paired_items", "n_units", "mean_candidate", "mean_baseline", "delta_mean", "ci95_lo", "ci95_hi",
                  "units_better", "units_worse", "units_tied", "caps_candidate_items", "caps_baseline_items", "caps_cand_only", "caps_base_only"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for name, v in summary["paired"].items():
            if not name.startswith("DE_"): continue
            w.writerow({"pair": name, "n_paired_items": v["n_paired_items"], "n_units": v["n_units"], "mean_candidate": v["mean_candidate"], "mean_baseline": v["mean_baseline"],
                        "delta_mean": v["delta_mean"], "ci95_lo": v["ci95"][0], "ci95_hi": v["ci95"][1],
                        "units_better": v["units_better"], "units_worse": v["units_worse"], "units_tied": v["units_tied"],
                        "caps_candidate_items": v["caps_candidate_items"], "caps_baseline_items": v["caps_baseline_items"],
                        "caps_cand_only": v["caps_cand_only"], "caps_base_only": v["caps_base_only"]})
    with open(outdir / "paired_pv.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["pair", "scope", "language", "valid", "n_paired_items", "n_units", "mean_candidate", "mean_baseline", "delta_mean", "ci95_lo", "ci95_hi",
                  "caps_candidate_items", "caps_baseline_items"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for name, v in summary["paired"].items():
            if not name.startswith("PV_"): continue
            base = name[len("PV_SEQDIST_vs_"):]
            for lang, pv in v["per_language"].items():
                w.writerow({"pair": base, "scope": "per_language", "language": lang, "valid": pv["valid"], "n_paired_items": pv["n_paired_items"], "n_units": pv["n_units"],
                            "mean_candidate": pv["mean_candidate"], "mean_baseline": pv["mean_baseline"], "delta_mean": pv["delta_mean"],
                            "ci95_lo": pv["ci95"][0], "ci95_hi": pv["ci95"][1], "caps_candidate_items": pv["caps_candidate_items"], "caps_baseline_items": pv["caps_baseline_items"]})
            for scope, pv in [("pooled_valid", v["pooled_valid"]), ("pooled_all", v["pooled_all"])]:
                w.writerow({"pair": base, "scope": scope, "language": "ALL", "valid": scope == "pooled_valid", "n_paired_items": pv["n_paired_items"], "n_units": pv["n_units"],
                            "mean_candidate": pv["mean_candidate"], "mean_baseline": pv["mean_baseline"], "delta_mean": pv["delta_mean"],
                            "ci95_lo": pv["ci95"][0], "ci95_hi": pv["ci95"][1], "caps_candidate_items": pv["caps_candidate_items"], "caps_baseline_items": pv["caps_baseline_items"]})
            mv = v["macro_valid"]
            w.writerow({"pair": base, "scope": "macro_valid_stratified", "language": "MACRO", "valid": True,
                        "n_paired_items": "", "n_units": sum(mv["per_lang_n"].values()), "mean_candidate": "", "mean_baseline": "", "delta_mean": mv["macro_delta"],
                        "ci95_lo": mv["macro_ci95"][0], "ci95_hi": mv["macro_ci95"][1], "caps_candidate_items": "", "caps_baseline_items": ""})
    with open(outdir / "telemetry_rows.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["arm", "step", "flow", "total", "eos", "anchor_vel", "anchor_vel_weighted_ratio", "anchor_vel_rel",
                  "anchor_eos", "anchor_eos_ratio", "anchor_eos_weighted_ratio"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for arm, t in summary["telemetry"].items():
            for r in t.get("rows", []):
                w.writerow({"arm": arm, **r})
    print(json.dumps({"missing": missing,
                      "DE_SEDIST_vs_parent": summary["paired"].get("DE_SEQDIST_vs_DEACQ_parent"),
                      "paired_keys": sorted(summary["paired"].keys())}, ensure_ascii=False, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

#!/usr/bin/env python3
"""EXP274 recognition sanity + paired PER for the TRIM25P lineage (dgx2):
parent EXPTRIM-S23R-EMA (SEQTRIM-S23 ckpt) vs arm EXPTRIM25P-S23R-EMA
(SEQSTEP3TRIM25P-S23 ckpt). Adapted from
reviews/20261218_trimprop/exp23_sanity.py (itself from
reviews/20261218_step3readout/exp_sanity.py; same paired
semantics/bootstrap: 20000 reps, seed 20261217). Tolerates a missing arm.

usage: exptrim_sanity.py NC1_ROOT OUTDIR
"""
from __future__ import annotations
import collections, json, random, statistics, sys
from pathlib import Path

BOOT = 20000
SEED = 20261217
ARMS = {
    "EXPTRIM_parent": "EXPTRIM-S23R-EMA/EXPTRIM-S23R-EMA_preserve/recognition.json",
    "EXPTRIM25P_arm": "EXPTRIM25P-S23R-EMA/EXPTRIM25P-S23R-EMA_preserve/recognition.json",
}

def load(root, rel):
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
    means = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot)]
    means.sort()
    return (means[int(0.025 * (boot - 1))], means[int(0.975 * (boot - 1))])

def sanity(arm, doc):
    vl = doc.get("valid_languages") or {}
    items = doc["items"]
    seeds = collections.Counter(str(i.get("seed")) for i in items)
    langs = collections.Counter(str(i["language"]) for i in items)
    return {
        "arm": arm, "status_doc": doc.get("status"),
        "n_items": len(items), "seeds": dict(seeds), "languages": dict(langs),
        "valid_languages": vl,
        "by_condition_language": doc.get("by_condition_language") or {},
        "caps_all": sum(1 for i in items if i.get("hit_max_frames")),
        "caps_by_lang": {lang: sum(1 for i in items if i.get("hit_max_frames") and str(i["language"]) == lang)
                          for lang in sorted({str(i["language"]) for i in items})},
        "mean_utt_per_items": statistics.fmean([per_item(i) for i in items if per_item(i) is not None]),
        "n_items_ref_len_missing": sum(1 for i in items if per_item(i) is None),
    }

def paired(cand_doc, base_doc, rng):
    cand, base = items_by_key(cand_doc), items_by_key(base_doc)
    keys = sorted(set(cand) & set(base))
    cand_u, base_u = unit_values(cand), unit_values(base)
    units = sorted((set(cand_u) & set(base_u)))
    diffs = [cand_u[u] - base_u[u] for u in units]
    lo, hi = boot_ci(diffs, rng)
    neg = sum(1 for d in diffs if d < 0); pos = sum(1 for d in diffs if d > 0)
    both = collections.Counter((bool(cand[k]["hit_max_frames"]), bool(base[k]["hit_max_frames"])) for k in keys)
    return {
        "n_paired_items": len(keys), "n_units": len(diffs),
        "n_candidate_items": len(cand), "n_baseline_items": len(base),
        "coverage_vs_candidate": len(keys) / len(cand) if cand else None,
        "coverage_vs_baseline": len(keys) / len(base) if base else None,
        "only_candidate_items": len(set(cand) - set(base)),
        "only_baseline_items": len(set(base) - set(cand)),
        "mean_candidate": statistics.fmean([cand_u[u] for u in units]) if units else None,
        "mean_baseline": statistics.fmean([base_u[u] for u in units]) if units else None,
        "delta_mean": statistics.fmean(diffs) if diffs else None,
        "ci95": [lo, hi], "units_better": neg, "units_worse": pos,
        "units_tied": len(diffs) - neg - pos,
        "caps_candidate_items": sum(1 for k in keys if cand[k]["hit_max_frames"]),
        "caps_baseline_items": sum(1 for k in keys if base[k]["hit_max_frames"]),
        "caps_both": both.get((True, True), 0),
        "caps_cand_only": both.get((True, False), 0),
        "caps_base_only": both.get((False, True), 0),
    }

def main(argv):
    root, outdir = Path(argv[1]), Path(argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    docs, missing, out = {}, [], {"bootstrap_n": BOOT, "bootstrap_seed": SEED, "arms": {}, "paired_PER": None}
    for arm, rel in ARMS.items():
        d = load(root, rel)
        if d is None: missing.append(f"{arm}: {rel}")
        docs[arm] = d
        if d is not None: out["arms"][arm] = sanity(arm, d)
    out["missing"] = missing
    if docs.get("EXPTRIM25P_arm") is not None and docs.get("EXPTRIM_parent") is not None:
        out["paired_PER"] = paired(docs["EXPTRIM25P_arm"], docs["EXPTRIM_parent"], rng)
    (outdir / "exptrim_sanity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

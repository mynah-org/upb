#!/usr/bin/env python3
"""PV caps split by generation seed for SEQSTEP3TRIM25P-S11/-S23 (dgx, CPU-only).

Adapted from reviews/20261218_trim17ps23/pv_caps_by_seed.py (multiseedread
method), arms extended to both TRIM25P seeds plus TRIM17P cross-seed refs. Preserve PV500 generations carry generation seeds 11 and 29
(items carry `seed`). Prior readouts pooled the two draws into one item
count (e.g. SEQSTEP3TRIM2-S11 valid caps 3 = 0@11 + 3@29, see
reviews/20261218_multiseedread/). This script reports, per arm and per
seed, valid/all caps and the valid corpus-PER macro, the capped item
lists, the item x seed cap matrix, seed-set identity within arm, an
exact McNemar 11-vs-29 test on valid caps, and a pooled-seed PER
validation against each file's by_condition_language (multiseedread
method). Stdlib only. Canonical sources here are the preserve PV500 files (S23 candidate
copied dgx2->dgx hash-verified, see REPORT section 0).

usage: pv_caps_by_seed.py NC1_ROOT OUT_PREFIX
writes OUT_PREFIX.json, OUT_PREFIX_per_seed_arm.csv,
OUT_PREFIX_per_seed_language.csv, OUT_PREFIX_capped_items.csv,
OUT_PREFIX_item_matrix.csv, OUT_PREFIX_validation.csv
"""
import collections, csv, hashlib, json, math, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUTP = Path(sys.argv[2])

ARMS = {
    "S3TRIM25PS11": "SEQSTEP3TRIM25P-S11PV500-EMA",
    "TRIM11": "SEQTRIM-S11PV500-EMA",
    "S3TRIM2S11": "SEQSTEP3TRIM2-S11PV500-EMA",
    "DEACQ11": "DEACQ-S11PV500-EMA",
    "S3TRIM17PS11": "SEQSTEP3TRIM17P-S11PV500-EMA",
    "S3TRIM25PS23": "SEQSTEP3TRIM25P-S23PV500-EMA",
    "TRIM23": "SEQTRIM-S23PV500-EMA",
    "S3TRIM2S23": "SEQSTEP3TRIM2-S23PV500-EMA",
    "DEACQ23": "DEACQ-S23PV500-EMA",
    "S3TRIM17PS23": "SEQSTEP3TRIM17P-S23PV500-EMA",
}
VALID_EXPECTED = {"cs", "en", "it", "sw", "xh"}

def load(arm_dir):
    p = ROOT / arm_dir / f"{arm_dir}_preserve" / "recognition.json"
    raw = p.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest(), str(p)

def wilson(k, n, z=1.959963984540054):
    if n == 0: return (0.0, 0.0, 0.0)
    ph = k / n; den = 1 + z * z / n
    cen = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (ph, max(0.0, cen - half), min(1.0, cen + half))

def mcnemar_exact(b, c):
    m = b + c
    if m == 0: return 1.0
    lo = min(b, c)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(lo + 1)) / (2 ** m))

def macro_per(items):
    by = collections.defaultdict(lambda: [0, 0])
    for it in items:
        by[it["language"]][0] += it["edits"]; by[it["language"]][1] += it["ref_len"]
    pers = {lang: (e / rl if rl else float("nan")) for lang, (e, rl) in sorted(by.items())}
    macro = sum(pers.values()) / len(pers) if pers else float("nan")
    return macro, pers

docs, hashes = {}, {}
for label, d in ARMS.items():
    doc, h, path = load(d)
    docs[label] = doc; hashes[label] = {"sha256": h, "path": "exp/nc1/" + path.split("exp/nc1/")[-1]}

per_seed_rows, per_lang_rows, capped_rows, matrix_rows, val_rows = [], [], [], [], []
summary_arms = {}
for label, doc in docs.items():
    vl = {lang for lang, v in doc.get("valid_languages", {}).items() if v}
    items = doc["items"]
    seeds = sorted({it.get("seed") for it in items})
    # pooled PER validation (all seeds pooled, as in multiseedread)
    byall = collections.defaultdict(lambda: [0, 0])
    for it in items:
        byall[it["language"]][0] += it["edits"]; byall[it["language"]][1] += it["ref_len"]
    maxdiff = 0.0
    for lang, (e, rl) in sorted(byall.items()):
        if f"upb_true_cfg2|{lang}" in (doc.get("by_condition_language") or {}):
            ref = doc["by_condition_language"][f"upb_true_cfg2|{lang}"]["per"]
            rec = e / rl if rl else float("nan")
            val_rows.append({"arm": label, "language": lang, "n_pooled_seeds": sum(1 for it in items if it["language"] == lang),
                             "per_recomputed": rec, "per_by_condition_language": ref, "abs_diff": abs(rec - ref)})
            maxdiff = max(maxdiff, abs(rec - ref))
    # per-seed
    itemset = {}
    for seed in seeds:
        its = [it for it in items if it.get("seed") == seed]
        itemset[seed] = [it["filename"] for it in its]
        vits = [it for it in its if it["language"] in vl]
        iits = [it for it in its if it["language"] not in vl]
        macro, pers = macro_per(vits)
        for lang, per in sorted(pers.items()):
            sub = [it for it in vits if it["language"] == lang]
            per_lang_rows.append({"arm": label, "seed": seed, "language": lang, "n": len(sub),
                                  "caps": sum(1 for it in sub if it["hit_max_frames"]),
                                  "per_corpus": per})
        vcaps = sum(1 for it in vits if it["hit_max_frames"])
        per_seed_rows.append({"arm": label, "seed": seed, "valid_n": len(vits), "valid_caps": vcaps,
                              "valid_rate": vcaps / len(vits) if vits else None,
                              "valid_caps_by_lang": json.dumps({l: sum(1 for it in vits if it["language"] == l and it["hit_max_frames"]) for l in sorted(vl)}),
                              "all_n": len(its), "all_caps": sum(1 for it in its if it["hit_max_frames"]),
                              "invalid_n": len(iits), "invalid_caps": sum(1 for it in iits if it["hit_max_frames"]),
                              "per_macro_valid": macro,
                              "per_lang_valid": json.dumps({l: round(p, 6) for l, p in sorted(pers.items())}),
                              "conditions": json.dumps(sorted({str(it.get("condition")) for it in its}))})
        for it in its:
            if it["hit_max_frames"]:
                capped_rows.append({"arm": label, "seed": seed, "filename": it["filename"], "language": it["language"],
                                    "valid_language": it["language"] in vl,
                                    "per": it["edits"] / it["ref_len"] if it.get("ref_len") else None,
                                    "edits": it.get("edits"), "ref_len": it.get("ref_len"), "frames": it.get("frames")})
    # item matrix over the two seeds present
    two = [s for s in (11, 29) if s in seeds]
    byfn = {}
    for it in items:
        rec = byfn.setdefault(it["filename"], {"language": it["language"], "valid": it["language"] in vl})
        if it.get("seed") in two:
            rec[f"cap{it['seed']}"] = bool(it["hit_max_frames"])
    for fn, rec in sorted(byfn.items()):
        row = {"arm": label, "filename": fn, "language": rec["language"], "valid": rec["valid"]}
        for s in two: row[f"cap{s}"] = rec.get(f"cap{s}")
        if len(two) == 2: row["n_caps_2seeds"] = sum(1 for s in two if rec.get(f"cap{s}"))
        matrix_rows.append(row)
    # McNemar 11 vs 29 (valid items present in both seeds)
    mc = None
    if len(two) == 2:
        s1, s2 = two
        common = [fn for fn, rec in byfn.items() if rec["valid"] and f"cap{s1}" in rec and f"cap{s2}" in rec]
        b = sum(1 for fn in common if byfn[fn][f"cap{s1}"] and not byfn[fn][f"cap{s2}"])
        c = sum(1 for fn in common if byfn[fn][f"cap{s2}"] and not byfn[fn][f"cap{s1}"])
        mc = {"seed_pair": f"{s1}_vs_{s2}", "n_valid_common": len(common), "b_first_only": b, "c_second_only": c,
              "p_exact_two_sided": mcnemar_exact(b, c)}
    pooled_k = sum(r["valid_caps"] for r in per_seed_rows if r["arm"] == label)
    pooled_n = sum(r["valid_n"] for r in per_seed_rows if r["arm"] == label)
    ph, lo, hi = wilson(pooled_k, pooled_n)
    ordered_equal = (itemset[two[0]] == itemset[two[1]]) if len(two) == 2 else None
    summary_arms[label] = {"valid_languages": sorted(vl), "valid_expected_match": vl == VALID_EXPECTED,
                           "seeds_present": seeds, "n_items_total": len(items),
                           "set_equal_across_seeds": (set(itemset[two[0]]) == set(itemset[two[1]])) if len(two) == 2 else None,
                           "ordered_equal_across_seeds": ordered_equal,
                           "pooled_per_max_abs_diff_vs_by_condition_language": maxdiff,
                           "pooled_valid_caps_seeds": f"{pooled_k}/{pooled_n}",
                           "pooled_valid_rate_wilson95": [ph, lo, hi],
                           "mcnemar_valid": mc,
                           "n_capped_ge1_seed_valid": sum(1 for r in matrix_rows if r["arm"] == label and r["valid"] and r.get("n_caps_2seeds", 0) >= 1),
                           "n_capped_both_seeds_valid": sum(1 for r in matrix_rows if r["arm"] == label and r["valid"] and r.get("n_caps_2seeds", 0) == 2),
                           "capped_both_seeds_valid_items": sorted(r["filename"] for r in matrix_rows if r["arm"] == label and r["valid"] and r.get("n_caps_2seeds", 0) == 2)}

out = {"arms": summary_arms, "file_sha256": hashes, "per_seed_arm": per_seed_rows}
Path(str(OUTP) + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

def write_csv(name, rows):
    fields = list(rows[0].keys()) if rows else []
    with open(str(OUTP) + name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

write_csv("_per_seed_arm.csv", per_seed_rows)
write_csv("_per_seed_language.csv", per_lang_rows)
write_csv("_capped_items.csv", capped_rows)
write_csv("_item_matrix.csv", matrix_rows)
write_csv("_validation.csv", val_rows)
print(json.dumps(out, ensure_ascii=False, indent=1))
print("WROTE", str(OUTP) + ".json")

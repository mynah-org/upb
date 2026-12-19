#!/usr/bin/env python3
"""PV47 caps joint-gate baseline for SEQSTEP3TRIM25P-S11/S23 (items-only, CPU, stdlib only).

Canonical cells per arm (one source per (arm, gen-seed), no double counting):
  seed 11 = baseline preserve PV500 (SEQSTEP3TRIM25P-S{11,23}PV500-EMA), seed==11
  seed 29 = baseline preserve PV500, seed==29
  seed 47 = T25PV47-S{11,23}-EMA preserve, filtered seed==47
            (the G47 files also carry seed-11 rows; those are used ONLY as a
            replication check of baseline seed 11, never pooled -- dedupe by
            the item `seed` field).

Gate evaluated (NEON_RAW12_20261219 Q3 joint form; future-gate form measured
here as a baseline, not a retroactive verdict on the historical <=3/120 form):
  Clause 1: pooled valid caps <= 5/180 over seeds {11,29,47}
  Clause 2: each-seed valid caps <= 3/60
  Joint PASS = clause1 AND clause2. The historical {11,29} pooled <=3/120
  subtotal is reported descriptively alongside.

usage: pv47_joint.py SPEC.json OUTDIR
SPEC: {"arms": {"S11": {"label": ..., "baseline": ABS, "g47": ABS}, "S23": {...}}}
Method mirrors reviews/20261218_multiseedread/analysis.py (cap = hit_max_frames,
valid from each source's own valid_languages, PER macro = mean over valid
languages of corpus PER recomputed from items, Wilson pools, item overlap,
seed-11 replication).
"""
import collections, csv, hashlib, json, math, pathlib, sys

VALID_EXPECTED = {"cs", "en", "it", "sw", "xh"}
ARMS = ("S11", "S23")
SEEDS = (11, 29, 47)

spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
OUT = pathlib.Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

def short(p):
    p = str(p)
    i = p.find("exp/nc1/")
    return p[i:] if i >= 0 else pathlib.Path(p).name

def load(path):
    raw = pathlib.Path(path).read_bytes()
    d = json.loads(raw.decode("utf-8"))
    return d, hashlib.sha256(raw).hexdigest()

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0, 0.0)
    ph = k / n
    den = 1 + z * z / n
    cen = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (ph, max(0.0, cen - half), min(1.0, cen + half))

def mcnemar_exact(b, c):
    m = b + c
    if m == 0: return 1.0
    lo = min(b, c)
    p_le = sum(math.comb(m, i) for i in range(lo + 1)) / (2 ** m)
    return min(1.0, 2 * p_le)

def cochran_q(rows):
    k = len(rows[0]); N = len(rows)
    C = [sum(r[j] for r in rows) for j in range(k)]
    R = [sum(r) for r in rows]
    num = (k - 1) * (k * sum(c*c for c in C) - sum(C)**2)
    den = k * sum(R) - sum(r*r for r in R)
    if den == 0: return (float("nan"), float("nan"), C)
    Q = num / den
    p = math.exp(-Q / 2) if k == 3 else float("nan")
    return (Q, p, C)

def macro_per(items):
    by = collections.defaultdict(lambda: [0, 0])
    for it in items:
        by[it["language"]][0] += it["edits"]; by[it["language"]][1] += it["ref_len"]
    pers = {lang: (e / rl if rl else float("nan")) for lang, (e, rl) in sorted(by.items())}
    macro = sum(pers.values()) / len(pers) if pers else float("nan")
    return macro, pers

# ---- load sources -------------------------------------------------------
sources, file_hashes, valid_by_source, dup_checks = {}, {}, {}, {}
for arm in ARMS:
    for kind in ("baseline", "g47"):
        path = spec["arms"][arm][kind]
        d, h = load(path)
        sources[(arm, kind)] = d
        file_hashes[f"{arm}/{kind}"] = {"sha256": h, "path": short(path)}
        vl = {lang for lang, v in d["valid_languages"].items() if v}
        valid_by_source[f"{arm}/{kind}"] = sorted(vl)
        keys = [(it["filename"], it["seed"]) for it in d["items"]]
        dup_checks[f"{arm}/{kind}"] = {"n_items": len(keys), "n_unique_filename_seed": len(set(keys)),
                                       "n_duplicates": len(keys) - len(set(keys)),
                                       "seeds_present": sorted({it["seed"] for it in d["items"]}),
                                       "conditions": sorted({it["condition"] for it in d["items"]}),
                                       "valid_match_expected": vl == VALID_EXPECTED,
                                       "status": d.get("status")}

def items_of(arm, kind, seed=None):
    its = sources[(arm, kind)]["items"]
    if seed is not None:
        its = [it for it in its if it["seed"] == seed]
    return its

def valid_set(arm, kind):
    return {l for l, v in sources[(arm, kind)]["valid_languages"].items() if v}

canonical, canon_src = {}, {}
for arm in ARMS:
    canonical[(arm, 11)] = items_of(arm, "baseline", 11); canon_src[(arm, 11)] = "baseline_seed11"
    canonical[(arm, 29)] = items_of(arm, "baseline", 29); canon_src[(arm, 29)] = "baseline_seed29"
    canonical[(arm, 47)] = items_of(arm, "g47", 47);       canon_src[(arm, 47)] = "g47_seed47_filtered"

# ---- 1. per seed x arm --------------------------------------------------
per_seed_rows, per_lang_rows = [], []
for arm in ARMS:
    for seed in SEEDS:
        its = canonical[(arm, seed)]
        vs = valid_set(arm, "baseline" if seed in (11, 29) else "g47")
        vits = [it for it in its if it["language"] in vs]
        iits = [it for it in its if it["language"] not in vs]
        macro, pers = macro_per(vits)
        for lang, per in sorted(pers.items()):
            sub = [it for it in vits if it["language"] == lang]
            per_lang_rows.append({"arm": arm, "seed": seed, "source": canon_src[(arm, seed)],
                "language": lang, "n": len(sub),
                "caps": sum(1 for it in sub if it["hit_max_frames"]),
                "edits_sum": sum(it["edits"] for it in sub), "ref_len_sum": sum(it["ref_len"] for it in sub),
                "per_corpus": per})
        per_seed_rows.append({
            "arm": arm, "label": spec["arms"][arm].get("label", arm), "seed": seed, "source": canon_src[(arm, seed)],
            "valid_n": len(vits), "valid_caps": sum(1 for it in vits if it["hit_max_frames"]),
            "valid_rate": (sum(1 for it in vits if it["hit_max_frames"]) / len(vits)) if vits else None,
            "valid_caps_by_lang": json.dumps({l: sum(1 for it in vits if it["language"] == l and it["hit_max_frames"]) for l in sorted(vs)}),
            "all_n": len(its), "all_caps": sum(1 for it in its if it["hit_max_frames"]),
            "all_rate": (sum(1 for it in its if it["hit_max_frames"]) / len(its)) if its else None,
            "invalid_n": len(iits), "invalid_caps": sum(1 for it in iits if it["hit_max_frames"]),
            "per_macro_valid": macro,
            "per_lang_valid": json.dumps({l: round(p, 6) for l, p in sorted(pers.items())}),
            "conditions": json.dumps(sorted({it["condition"] for it in its})),
        })

# ---- item-set identity ---------------------------------------------------
itemset_checks = []
for arm in ARMS:
    sets, orders = {}, {}
    for seed in SEEDS:
        fn = [it["filename"] for it in canonical[(arm, seed)]]
        sets[seed] = set(fn); orders[seed] = fn
    for seed in (29, 47):
        itemset_checks.append({"arm": arm, "compare": f"seed{seed}_vs_seed11",
            "n_seed11": len(sets[11]), "n_other": len(sets[seed]),
            "set_equal": sets[11] == sets[seed], "ordered_equal": orders[11] == orders[seed],
            "missing_in_other": ";".join(sorted(sets[11] - sets[seed])),
            "extra_in_other": ";".join(sorted(sets[seed] - sets[11]))})
    vs = valid_set(arm, "baseline")
    vsets = {s: {it["filename"] for it in canonical[(arm, s)] if it["language"] in vs} for s in SEEDS}
    itemset_checks.append({"arm": arm, "compare": "valid_seed29_vs_seed11_and_seed47",
        "n_seed11": len(vsets[11]), "n_other": len(vsets[29]),
        "set_equal": vsets[11] == vsets[29] == vsets[47], "ordered_equal": None,
        "missing_in_other": "", "extra_in_other": ""})

# ---- item x seed cap table (valid) + capped-any --------------------------
item_seed_rows, capped_any_rows = [], []
for arm in ARMS:
    vs = valid_set(arm, "baseline")
    byfn = {}
    for seed in SEEDS:
        for it in canonical[(arm, seed)]:
            byfn.setdefault(it["filename"], {"language": it["language"], "valid": it["language"] in vs})
            byfn[it["filename"]][f"cap{seed}"] = bool(it["hit_max_frames"])
    rep = {}
    for it in items_of(arm, "g47", 11):
        rep[it["filename"]] = bool(it["hit_max_frames"])
    for fn, rec in sorted(byfn.items()):
        if not rec["valid"]:
            if any(rec.get(f"cap{s}") for s in SEEDS) or rep.get(fn):
                capped_any_rows.append({"arm": arm, "filename": fn, "language": rec["language"], "valid": False,
                    "cap11_baseline": rec.get("cap11"), "cap29_baseline": rec.get("cap29"), "cap47": rec.get("cap47"),
                    "cap11_g47rep": rep.get(fn)})
            continue
        ncaps = sum(1 for s in SEEDS if rec.get(f"cap{s}"))
        item_seed_rows.append({"arm": arm, "filename": fn, "language": rec["language"],
            "cap11_baseline": rec.get("cap11"), "cap29_baseline": rec.get("cap29"), "cap47_g47": rec.get("cap47"),
            "n_caps_canonical_seeds": ncaps, "cap11_g47rep": rep.get(fn)})
        if ncaps > 0 or rep.get(fn):
            capped_any_rows.append({"arm": arm, "filename": fn, "language": rec["language"], "valid": True,
                "cap11_baseline": rec.get("cap11"), "cap29_baseline": rec.get("cap29"), "cap47": rec.get("cap47"),
                "cap11_g47rep": rep.get(fn)})

overlap = {}
for arm in ARMS:
    rows = [r for r in item_seed_rows if r["arm"] == arm]
    dist = collections.Counter(r["n_caps_canonical_seeds"] for r in rows)
    def capset(k):
        return {r["filename"] for r in rows if r[k]}
    s11, s29, s47 = capset("cap11_baseline"), capset("cap29_baseline"), capset("cap47_g47")
    def jacc(A, B): return (len(A & B) / len(A | B)) if (A | B) else None
    overlap[arm] = {
        "n_valid_items": len(rows),
        "dist_n_caps_0_1_2_3": {str(k): dist.get(k, 0) for k in (0, 1, 2, 3)},
        "capped_seed11": sorted(s11), "capped_seed29": sorted(s29), "capped_seed47": sorted(s47),
        "jaccard_11_29": jacc(s11, s29), "jaccard_11_47": jacc(s11, s47), "jaccard_29_47": jacc(s29, s47),
        "capped_ge2_seeds": sorted(r["filename"] for r in rows if r["n_caps_canonical_seeds"] >= 2),
        "capped_exactly1": sorted(r["filename"] for r in rows if r["n_caps_canonical_seeds"] == 1),
        "capped_any": sorted(r["filename"] for r in rows if r["n_caps_canonical_seeds"] >= 1),
    }
# cross-arm recurring valid items at the same seed
cross_arm = {}
for seed, key in ((11, "cap11_baseline"), (29, "cap29_baseline"), (47, "cap47_g47")):
    a = {r["filename"] for r in item_seed_rows if r["arm"] == "S11" and r[key]}
    b = {r["filename"] for r in item_seed_rows if r["arm"] == "S23" and r[key]}
    cross_arm[f"seed{seed}"] = sorted(a & b)
all11 = {r["filename"] for r in item_seed_rows if r["arm"] == "S11" and r["n_caps_canonical_seeds"] >= 1}
all23 = {r["filename"] for r in item_seed_rows if r["arm"] == "S23" and r["n_caps_canonical_seeds"] >= 1}
cross_arm["any_seed"] = sorted(all11 & all23)

# ---- 2. pooled caps + joint gate ----------------------------------------
pooled_rows = []
for arm in ARMS:
    k = sum(r["valid_caps"] for r in per_seed_rows if r["arm"] == arm)
    n = sum(r["valid_n"] for r in per_seed_rows if r["arm"] == arm)
    ph, lo, hi = wilson(k, n)
    pooled_rows.append({"scope": f"{arm}_pooled_seeds_11_29_47_valid", "k": k, "n": n, "rate": ph,
                        "wilson_lo": lo, "wilson_hi": hi})
for seed in SEEDS:
    k = sum(r["valid_caps"] for r in per_seed_rows if r["seed"] == seed)
    n = sum(r["valid_n"] for r in per_seed_rows if r["seed"] == seed)
    ph, lo, hi = wilson(k, n)
    pooled_rows.append({"scope": f"both_arms_seed{seed}_valid", "k": k, "n": n, "rate": ph,
                        "wilson_lo": lo, "wilson_hi": hi})
k_all = sum(r["valid_caps"] for r in per_seed_rows); n_all = sum(r["valid_n"] for r in per_seed_rows)
ph, lo, hi = wilson(k_all, n_all)
pooled_rows.append({"scope": "both_arms_pooled_3seeds_valid", "k": k_all, "n": n_all, "rate": ph, "wilson_lo": lo, "wilson_hi": hi})

joint_rows = []
for arm in ARMS:
    by_seed = {r["seed"]: r["valid_caps"] for r in per_seed_rows if r["arm"] == arm}
    ns = {r["seed"]: r["valid_n"] for r in per_seed_rows if r["arm"] == arm}
    k = sum(by_seed.values()); n = sum(ns.values())
    ph, lo, hi = wilson(k, n)
    clause1 = bool(k <= 5 and n == 180)
    clause2 = bool(all(v <= 3 for v in by_seed.values()) and all(ns[s] == 60 for s in SEEDS))
    hist_k = by_seed[11] + by_seed[29]
    joint_rows.append({
        "arm": arm, "label": spec["arms"][arm].get("label", arm),
        "caps11": by_seed[11], "caps29": by_seed[29], "caps47": by_seed[47],
        "n_per_seed": ";".join(str(ns[s]) for s in SEEDS),
        "pooled_k": k, "pooled_n": n, "pooled_rate": ph, "wilson_lo": lo, "wilson_hi": hi,
        "clause1_pooled_le5_of_180": clause1, "clause1_margin_tokens": 5 - k,
        "clause2_each_le3_of_60": clause2, "worst_seed_caps": max(by_seed.values()),
        "clause2_margin_worst_seed": 3 - max(by_seed.values()),
        "joint_gate_pooled_le5_and_each_le3": bool(clause1 and clause2),
        "historical_11_29_subtotal": hist_k, "historical_le3_of_120": bool(hist_k <= 3),
        "per_macro_11": [r["per_macro_valid"] for r in per_seed_rows if r["arm"] == arm and r["seed"] == 11][0],
        "per_macro_29": [r["per_macro_valid"] for r in per_seed_rows if r["arm"] == arm and r["seed"] == 29][0],
        "per_macro_47": [r["per_macro_valid"] for r in per_seed_rows if r["arm"] == arm and r["seed"] == 47][0],
    })

# ---- seed-effect tests (secondary, mirror multiseedread) -----------------
seed_tests = []
for arm in ARMS:
    vs = valid_set(arm, "baseline")
    byseed = {}
    for seed in SEEDS:
        byseed[seed] = {it["filename"]: bool(it["hit_max_frames"]) for it in canonical[(arm, seed)]}
        byseed[(seed, "v")] = {it["filename"]: bool(it["hit_max_frames"]) for it in canonical[(arm, seed)] if it["language"] in vs}
    fns_all = sorted(byseed[11].keys()); fns_v = sorted(byseed[(11, "v")].keys())
    for scope, fns in (("valid", fns_v), ("all", fns_all)):
        mat = []
        for fn in fns:
            if scope == "valid":
                mat.append(tuple(1 if byseed[(s, "v")][fn] else 0 for s in SEEDS))
            else:
                mat.append(tuple(1 if byseed[s][fn] else 0 for s in SEEDS))
        Q, pQ, C = cochran_q(mat)
        seed_tests.append({"arm": arm, "scope": scope, "test": "cochran_Q_3seeds", "n_items": len(mat),
                           "col_caps_11_29_47": ";".join(map(str, C)), "Q": Q, "df": 2, "p_chi2_df2": pQ})
        for i, j, lab in ((0, 1, "11_vs_29"), (0, 2, "11_vs_47"), (1, 2, "29_vs_47")):
            b = sum(1 for r in mat if r[i] == 1 and r[j] == 0)
            c = sum(1 for r in mat if r[i] == 0 and r[j] == 1)
            seed_tests.append({"arm": arm, "scope": scope, "test": f"mcnemar_exact_{lab}",
                               "n_items": len(mat), "b_first_only": b, "c_second_only": c,
                               "n_discordant": b + c, "p_exact_two_sided": mcnemar_exact(b, c)})
mat_pool = []
for arm in ARMS:
    vs = valid_set(arm, "baseline")
    byseed = {s: {it["filename"]: bool(it["hit_max_frames"]) for it in canonical[(arm, s)] if it["language"] in vs} for s in SEEDS}
    for fn in sorted(byseed[11].keys()):
        mat_pool.append(tuple(1 if byseed[s][fn] else 0 for s in SEEDS))
Q, pQ, C = cochran_q(mat_pool)
seed_tests.append({"arm": "BOTH", "scope": "valid", "test": "cochran_Q_3seeds_pooled_arms_strata_armxitem",
                   "n_items": len(mat_pool), "col_caps_11_29_47": ";".join(map(str, C)), "Q": Q, "df": 2, "p_chi2_df2": pQ})
for i, j, lab in ((0, 1, "11_vs_29"), (0, 2, "11_vs_47"), (1, 2, "29_vs_47")):
    b = sum(1 for r in mat_pool if r[i] == 1 and r[j] == 0); c = sum(1 for r in mat_pool if r[i] == 0 and r[j] == 1)
    seed_tests.append({"arm": "BOTH", "scope": "valid", "test": f"mcnemar_exact_{lab}_pooled_arms",
                       "n_items": len(mat_pool), "b_first_only": b, "c_second_only": c,
                       "n_discordant": b + c, "p_exact_two_sided": mcnemar_exact(b, c)})

# ---- 3. replication: g47 seed11 vs baseline seed11 -----------------------
rep_summary_rows, rep_item_rows = [], []
for arm in ARMS:
    vs = valid_set(arm, "baseline")
    base11 = {it["filename"]: it for it in items_of(arm, "baseline", 11)}
    rep11 = {it["filename"]: it for it in items_of(arm, "g47", 11)}
    fns = sorted(set(base11) & set(rep11))
    macro_base, _ = macro_per([base11[f] for f in fns if base11[f]["language"] in vs])
    macro_rep, _ = macro_per([rep11[f] for f in fns if rep11[f]["language"] in vs])
    vfn = [f for f in fns if base11[f]["language"] in vs]
    rep_summary_rows.append({
        "arm": arm, "replicate_source": "g47_seed11", "n_items_common": len(fns), "n_valid_common": len(vfn),
        "hyp_equal_all": sum(1 for f in fns if rep11[f]["hyp"] == base11[f]["hyp"]),
        "hyp_equal_valid": sum(1 for f in vfn if rep11[f]["hyp"] == base11[f]["hyp"]),
        "edits_equal_all": sum(1 for f in fns if rep11[f]["edits"] == base11[f]["edits"]),
        "frames_equal_all": sum(1 for f in fns if rep11[f]["frames"] == base11[f]["frames"]),
        "caps_baseline_valid": sum(1 for f in vfn if base11[f]["hit_max_frames"]),
        "caps_replicate_valid": sum(1 for f in vfn if rep11[f]["hit_max_frames"]),
        "caps_baseline_all": sum(1 for f in fns if base11[f]["hit_max_frames"]),
        "caps_replicate_all": sum(1 for f in fns if rep11[f]["hit_max_frames"]),
        "cap_disagreements_all": sum(1 for f in fns if rep11[f]["hit_max_frames"] != base11[f]["hit_max_frames"]),
        "per_macro_valid_baseline_s11": macro_base, "per_macro_valid_replicate_s11": macro_rep,
        "per_macro_diff_rep_minus_base": macro_rep - macro_base,
        "only_in_baseline": ";".join(sorted(set(base11) - set(rep11))),
        "only_in_replicate": ";".join(sorted(set(rep11) - set(base11))),
    })
    for f in fns:
        b_it, r_it = base11[f], rep11[f]
        rep_item_rows.append({
            "arm": arm, "replicate_source": "g47_seed11", "filename": f, "language": b_it["language"],
            "valid": b_it["language"] in vs, "hyp_equal": r_it["hyp"] == b_it["hyp"],
            "hyp_len_baseline": len(b_it["hyp"]), "hyp_len_replicate": len(r_it["hyp"]),
            "edits_baseline": b_it["edits"], "edits_replicate": r_it["edits"],
            "frames_baseline": b_it["frames"], "frames_replicate": r_it["frames"],
            "cap_baseline": bool(b_it["hit_max_frames"]), "cap_replicate": bool(r_it["hit_max_frames"]),
            "ref_equal": r_it["ref"] == b_it["ref"],
        })

# ---- PER method validation (pooled per source vs by_condition_language) -
val_rows = []
val_maxdiff = 0.0
for arm in ARMS:
    for kind in ("baseline", "g47"):
        d = sources[(arm, kind)]
        by = collections.defaultdict(lambda: [0, 0, 0])
        for it in d["items"]:
            by[it["language"]][0] += it["edits"]; by[it["language"]][1] += it["ref_len"]; by[it["language"]][2] += 1
        for lang, (e, rl, n) in sorted(by.items()):
            per_rec = e / rl if rl else float("nan")
            ref = d["by_condition_language"][f"upb_true_cfg2|{lang}"]["per"]
            val_rows.append({"arm": arm, "source": kind, "language": lang, "n_pooled_seeds": n,
                             "per_recomputed": per_rec, "per_by_condition_language": ref,
                             "abs_diff": abs(per_rec - ref)})
            val_maxdiff = max(val_maxdiff, abs(per_rec - ref))

# ---- write CSVs ----------------------------------------------------------
def write_csv(name, rows, fields=None):
    if not rows:
        rows = [{}]
    fields = fields or list(rows[0].keys())
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows: w.writerow(r)

write_csv("per_seed_arm.csv", per_seed_rows)
write_csv("per_seed_language_valid.csv", per_lang_rows)
write_csv("pooled_caps.csv", pooled_rows)
write_csv("joint_gate.csv", joint_rows)
write_csv("itemset_checks.csv", itemset_checks)
write_csv("item_seed_caps_valid.csv", item_seed_rows)
write_csv("capped_items_any.csv", capped_any_rows)
write_csv("seed_effect_tests.csv", seed_tests,
          fields=["arm", "scope", "test", "n_items", "col_caps_11_29_47", "Q", "df", "p_chi2_df2",
                  "b_first_only", "c_second_only", "n_discordant", "p_exact_two_sided"])
write_csv("replication_seed11_summary.csv", rep_summary_rows)
write_csv("replication_seed11_items.csv", rep_item_rows)
write_csv("per_validation.csv", val_rows)

summary = {
    "valid_languages_by_source": valid_by_source,
    "valid_expected_match_all_sources": all(set(v) == VALID_EXPECTED for v in valid_by_source.values()),
    "duplicate_checks": dup_checks,
    "file_sha256": file_hashes,
    "per_seed_arm": per_seed_rows,
    "pooled_caps": pooled_rows,
    "joint_gate": joint_rows,
    "overlap_valid": overlap,
    "cross_arm_recurring_valid": cross_arm,
    "seed_effect_tests": seed_tests,
    "replication_seed11_summary": rep_summary_rows,
    "per_validation_max_abs_diff_vs_by_condition_language": val_maxdiff,
    "itemset_checks": itemset_checks,
    "status_by_source": {f"{a}/{k}": sources[(a, k)].get("status") for a in ARMS for k in ("baseline", "g47")},
    "n_items_by_source": {f"{a}/{k}": len(sources[(a, k)]["items"]) for a in ARMS for k in ("baseline", "g47")},
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(json.dumps({"per_seed_arm": per_seed_rows, "pooled": pooled_rows, "joint_gate": joint_rows,
                  "per_validation_max_abs_diff": val_maxdiff,
                  "overlap": {a: {k: v for k, v in overlap[a].items() if k not in ("capped_exactly1",)} for a in overlap},
                  "cross_arm": cross_arm,
                  "replication": rep_summary_rows}, indent=2, ensure_ascii=False))
print("WROTE", OUT)

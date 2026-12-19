#!/usr/bin/env python3
"""Multi-seed PV caps readout for STEP3TRIM2 (items-only, CPU, stdlib only).

Sources on dgx (read-only): recognition.json items for
  baseline PV500 arms (SEQSTEP3TRIM2-S{11,23}PV500-EMA, seeds 11+29)
  multiseed arms G11 (seed 11) and G47 (seeds 11+47), filtered by item seed.
Canonical (arm,seed) cells: seed11=baseline, seed29=baseline, seed47=G47.
G11-seed11 and G47-seed11 are replication checks only (never pooled, to
avoid double-counting the same seed draw).
Outputs CSVs + summary.json into outdir (argv[1], default ./out).
"""
import collections, csv, hashlib, json, math, pathlib, sys

HOME = pathlib.Path.home()
BASE = HOME / "upb-runtime/exp/nc1"
VALID_EXPECTED = {"cs", "en", "it", "sw", "xh"}
ARMS = {
    "S11": {"baseline": "SEQSTEP3TRIM2-S11PV500-EMA",
            "G11": "SEQSTEP3TRIM2-S11PV8G11-EMA",
            "G47": "SEQSTEP3TRIM2-S11PV8G47-EMA"},
    "S23": {"baseline": "SEQSTEP3TRIM2-S23PV500-EMA",
            "G23_G11dummy": None,
            "G11": "SEQSTEP3TRIM2-S23PV8G11-EMA",
            "G47": "SEQSTEP3TRIM2-S23PV8G47-EMA"},
}
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("./out")
OUT.mkdir(parents=True, exist_ok=True)

def load(arm_dir):
    p = BASE / arm_dir / f"{arm_dir}_preserve" / "recognition.json"
    raw = p.read_bytes()
    d = json.loads(raw.decode("utf-8"))
    return d, hashlib.sha256(raw).hexdigest(), str(p)

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0, 0.0)
    ph = k / n
    den = 1 + z * z / n
    cen = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (ph, max(0.0, cen - half), min(1.0, cen + half))

def binom_cdf_le(k, n, p):
    if p <= 0: return 1.0 if k >= 0 else 0.0
    if p >= 1: return 1.0 if k >= n else 0.0
    return sum(math.comb(n, i) * p**i * (1-p)**(n-i) for i in range(0, k+1))

def prob_gt3_binom(n, p):
    return 1.0 - binom_cdf_le(3, n, p)

def prob_gt3_betabinom(n, kcap, N):
    # posterior predictive, Uniform(0,1) prior on p: Beta(1+k, 1+N-k)
    a, b = 1 + kcap, 1 + N - kcap
    def logB(x, y): return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    tot = 0.0
    for x in range(4, n + 1):
        lp = math.log(math.comb(n, x)) + logB(x + a, n - x + b) - logB(a, b)
        tot += math.exp(lp)
    return tot

def mcnemar_exact(b, c):
    m = b + c
    if m == 0: return 1.0
    lo = min(b, c)
    p_le = sum(math.comb(m, i) for i in range(lo + 1)) / (2 ** m)
    return min(1.0, 2 * p_le)

def cochran_q(rows):
    # rows: list of tuples length k (0/1)
    k = len(rows[0]); N = len(rows)
    C = [sum(r[j] for r in rows) for j in range(k)]
    R = [sum(r) for r in rows]
    num = (k - 1) * (k * sum(c*c for c in C) - sum(C)**2)
    den = k * sum(R) - sum(r*r for r in R)
    if den == 0: return (float("nan"), float("nan"), C)
    Q = num / den
    # chi2 df=2 survival is exp(-Q/2); general k here is 3
    p = math.exp(-Q / 2) if k == 3 else float("nan")
    return (Q, p, C)

def macro_per(items):
    # per valid language corpus PER, then unweighted macro over languages present
    by = collections.defaultdict(lambda: [0, 0])
    for it in items:
        by[it["language"]][0] += it["edits"]; by[it["language"]][1] += it["ref_len"]
    pers = {lang: (e / rl if rl else float("nan")) for lang, (e, rl) in sorted(by.items())}
    macro = sum(pers.values()) / len(pers) if pers else float("nan")
    return macro, pers

# ---- load sources -------------------------------------------------------
sources = {}   # (arm, kind) -> dict with data
file_hashes = {}
valid_langs_by_source = {}
for arm in ("S11", "S23"):
    for kind in ("baseline", "G11", "G47"):
        arm_dir = ARMS[arm][kind]
        d, h, path = load(arm_dir)
        sources[(arm, kind)] = d
        file_hashes[f"{arm}/{kind}"] = {"sha256": h, "path": "exp/nc1/" + path.split("exp/nc1/")[-1]}
        vl = {lang for lang, v in d["valid_languages"].items() if v}
        valid_langs_by_source[f"{arm}/{kind}"] = sorted(vl)

def items_of(arm, kind, seed=None):
    its = sources[(arm, kind)]["items"]
    if seed is not None:
        its = [it for it in its if it["seed"] == seed]
    return its

def valid_set(arm, kind):
    return {l for l, v in sources[(arm, kind)]["valid_languages"].items() if v}

# canonical cells
canonical = {}  # (arm, seed) -> items (baseline for 11/29, G47 for 47)
canon_src = {}
for arm in ("S11", "S23"):
    canonical[(arm, 11)] = items_of(arm, "baseline", 11); canon_src[(arm, 11)] = "baseline"
    canonical[(arm, 29)] = items_of(arm, "baseline", 29); canon_src[(arm, 29)] = "baseline"
    canonical[(arm, 47)] = items_of(arm, "G47", 47);    canon_src[(arm, 47)] = "G47(seed47-filtered)"
    # valid set for canonical cells must match expected; assert later

# ---- 1. per seed x arm --------------------------------------------------
per_seed_rows = []
per_lang_rows = []
for arm in ("S11", "S23"):
    for seed in (11, 29, 47):
        its = canonical[(arm, seed)]
        vs = valid_set(arm, "baseline" if seed in (11, 29) else "G47")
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
            "arm": arm, "seed": seed, "source": canon_src[(arm, seed)],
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
for arm in ("S11", "S23"):
    sets = {}
    orders = {}
    for seed in (11, 29, 47):
        fn = [it["filename"] for it in canonical[(arm, seed)]]
        sets[seed] = set(fn); orders[seed] = fn
    for seed in (29, 47):
        itemset_checks.append({"arm": arm, "compare": f"seed{seed}_vs_seed11",
            "n_seed11": len(sets[11]), "n_other": len(sets[seed]),
            "set_equal": sets[11] == sets[seed],
            "ordered_equal": orders[11] == orders[seed],
            "missing_in_other": ";".join(sorted(sets[11] - sets[seed])),
            "extra_in_other": ";".join(sorted(sets[seed] - sets[11]))})
    # valid subsets
    vs = valid_set(arm, "baseline")
    vsets = {s: {it["filename"] for it in canonical[(arm, s)] if it["language"] in vs} for s in (11, 29, 47)}
    itemset_checks.append({"arm": arm, "compare": "valid_seed29_vs_seed11_and_seed47",
        "n_seed11": len(vsets[11]), "n_other": len(vsets[29]),
        "set_equal": vsets[11] == vsets[29] == vsets[47],
        "ordered_equal": None, "missing_in_other": "", "extra_in_other": ""})

# ---- item x seed cap table (valid items, canonical) ----------------------
item_seed_rows = []
capped_any_rows = []
for arm in ("S11", "S23"):
    vs = valid_set(arm, "baseline")
    byfn = {}
    for seed in (11, 29, 47):
        for it in canonical[(arm, seed)]:
            byfn.setdefault(it["filename"], {"language": it["language"], "valid": it["language"] in vs})
            byfn[it["filename"]][f"cap{seed}"] = bool(it["hit_max_frames"])
    # replicate caps at seed11
    rep = {}
    for kind in ("G11", "G47"):
        for it in items_of(arm, kind, 11):
            rep.setdefault(it["filename"], {})[kind] = bool(it["hit_max_frames"])
    for fn, rec in sorted(byfn.items()):
        if not rec["valid"]:
            if any(rec.get(f"cap{s}") for s in (11, 29, 47)) or any(rep.get(fn, {}).get(k) for k in ("G11", "G47")):
                capped_any_rows.append({"arm": arm, "filename": fn, "language": rec["language"], "valid": False,
                    "cap11_baseline": rec.get("cap11"), "cap29_baseline": rec.get("cap29"), "cap47": rec.get("cap47"),
                    "cap11_G11rep": rep.get(fn, {}).get("G11"), "cap11_G47rep": rep.get(fn, {}).get("G47")})
            continue
        ncaps = sum(1 for s in (11, 29, 47) if rec.get(f"cap{s}"))
        row = {"arm": arm, "filename": fn, "language": rec["language"],
               "cap11_baseline": rec.get("cap11"), "cap29_baseline": rec.get("cap29"), "cap47_G47": rec.get("cap47"),
               "n_caps_canonical_seeds": ncaps,
               "cap11_G11rep": rep.get(fn, {}).get("G11"), "cap11_G47rep": rep.get(fn, {}).get("G47")}
        item_seed_rows.append(row)
        if ncaps > 0 or any(rep.get(fn, {}).get(k) for k in ("G11", "G47")):
            capped_any_rows.append({"arm": arm, "filename": fn, "language": rec["language"], "valid": True,
                "cap11_baseline": rec.get("cap11"), "cap29_baseline": rec.get("cap29"), "cap47": rec.get("cap47"),
                "cap11_G11rep": rep.get(fn, {}).get("G11"), "cap11_G47rep": rep.get(fn, {}).get("G47")})

overlap = {}
for arm in ("S11", "S23"):
    rows = [r for r in item_seed_rows if r["arm"] == arm]
    dist = collections.Counter(r["n_caps_canonical_seeds"] for r in rows)
    def jac(a, b):
        A = {r["filename"] for r in rows if r[f"cap{a}"] if False}
        return None
    def capset(seedkey):
        return {r["filename"] for r in rows if r[seedkey]}
    s11, s29, s47 = capset("cap11_baseline"), capset("cap29_baseline"), capset("cap47_G47")
    def jacc(A, B): return (len(A & B) / len(A | B)) if (A | B) else None
    overlap[arm] = {
        "n_valid_items": len(rows),
        "dist_n_caps_0_1_2_3": {str(k): dist.get(k, 0) for k in (0, 1, 2, 3)},
        "capped_seed11": sorted(s11), "capped_seed29": sorted(s29), "capped_seed47": sorted(s47),
        "jaccard_11_29": jacc(s11, s29), "jaccard_11_47": jacc(s11, s47), "jaccard_29_47": jacc(s29, s47),
        "capped_ge2_seeds": sorted(r["filename"] for r in rows if r["n_caps_canonical_seeds"] >= 2),
        "capped_exactly1": sorted(r["filename"] for r in rows if r["n_caps_canonical_seeds"] == 1),
    }

# ---- 2. pooled caps + seed-effect tests ---------------------------------
pooled_rows = []
for arm in ("S11", "S23"):
    k = sum(r["valid_caps"] for r in per_seed_rows if r["arm"] == arm)
    n = sum(r["valid_n"] for r in per_seed_rows if r["arm"] == arm)
    ph, lo, hi = wilson(k, n)
    pooled_rows.append({"scope": f"{arm}_pooled_seeds_11_29_47_valid", "k": k, "n": n, "rate": ph,
                        "wilson_lo": lo, "wilson_hi": hi})
# pooled across arms per seed
for seed in (11, 29, 47):
    k = sum(r["valid_caps"] for r in per_seed_rows if r["seed"] == seed)
    n = sum(r["valid_n"] for r in per_seed_rows if r["seed"] == seed)
    ph, lo, hi = wilson(k, n)
    pooled_rows.append({"scope": f"both_arms_seed{seed}_valid", "k": k, "n": n, "rate": ph,
                        "wilson_lo": lo, "wilson_hi": hi})
k_all = sum(r["valid_caps"] for r in per_seed_rows); n_all = sum(r["valid_n"] for r in per_seed_rows)
ph, lo, hi = wilson(k_all, n_all)
pooled_rows.append({"scope": "both_arms_pooled_3seeds_valid", "k": k_all, "n": n_all, "rate": ph, "wilson_lo": lo, "wilson_hi": hi})

seed_tests = []
for arm in ("S11", "S23"):
    vs = valid_set(arm, "baseline")
    rows_valid, rows_all = [], []
    byseed = {}
    for seed in (11, 29, 47):
        byseed[seed] = {it["filename"]: bool(it["hit_max_frames"]) for it in canonical[(arm, seed)]}
        byseed[(seed, "v")] = {it["filename"]: bool(it["hit_max_frames"]) for it in canonical[(arm, seed)] if it["language"] in vs}
    fns_all = sorted(byseed[11].keys())
    fns_v = sorted(byseed[(11, "v")].keys())
    for scope, fns, key in (("valid", fns_v, None), ("all", fns_all, None)):
        mat = []
        for fn in fns:
            if scope == "valid":
                mat.append(tuple(1 if byseed[(s, "v")][fn] else 0 for s in (11, 29, 47)))
            else:
                mat.append(tuple(1 if byseed[s][fn] else 0 for s in (11, 29, 47)))
        Q, pQ, C = cochran_q(mat)
        seed_tests.append({"arm": arm, "scope": scope, "test": "cochran_Q_3seeds", "n_items": len(mat),
                           "col_caps_11_29_47": ";".join(map(str, C)), "Q": Q, "df": 2, "p_chi2_df2": pQ})
        for i, j, lab in ((0, 1, "11_vs_29"), (0, 2, "11_vs_47"), (1, 2, "29_vs_47")):
            b = sum(1 for r in mat if r[i] == 1 and r[j] == 0)
            c = sum(1 for r in mat if r[i] == 0 and r[j] == 1)
            seed_tests.append({"arm": arm, "scope": scope, "test": f"mcnemar_exact_{lab}",
                               "n_items": len(mat), "b_first_only": b, "c_second_only": c,
                               "n_discordant": b + c, "p_exact_two_sided": mcnemar_exact(b, c)})

# pooled across arms (strata = arm x item), valid only
mat_pool = []
for arm in ("S11", "S23"):
    vs = valid_set(arm, "baseline")
    byseed = {s: {it["filename"]: bool(it["hit_max_frames"]) for it in canonical[(arm, s)] if it["language"] in vs} for s in (11, 29, 47)}
    for fn in sorted(byseed[11].keys()):
        mat_pool.append(tuple(1 if byseed[s][fn] else 0 for s in (11, 29, 47)))
Q, pQ, C = cochran_q(mat_pool)
seed_tests.append({"arm": "BOTH", "scope": "valid", "test": "cochran_Q_3seeds_pooled_arms_strata_armxitem",
                   "n_items": len(mat_pool), "col_caps_11_29_47": ";".join(map(str, C)), "Q": Q, "df": 2, "p_chi2_df2": pQ})
for i, j, lab in ((0, 1, "11_vs_29"), (0, 2, "11_vs_47"), (1, 2, "29_vs_47")):
    b = sum(1 for r in mat_pool if r[i] == 1 and r[j] == 0); c = sum(1 for r in mat_pool if r[i] == 0 and r[j] == 1)
    seed_tests.append({"arm": "BOTH", "scope": "valid", "test": f"mcnemar_exact_{lab}_pooled_arms",
                       "n_items": len(mat_pool), "b_first_only": b, "c_second_only": c,
                       "n_discordant": b + c, "p_exact_two_sided": mcnemar_exact(b, c)})

# ---- 3. replication: multiseed seed11 vs baseline seed11 ----------------
rep_summary_rows = []
rep_item_rows = []
for arm in ("S11", "S23"):
    vs = valid_set(arm, "baseline")
    base11 = {it["filename"]: it for it in items_of(arm, "baseline", 11)}
    macro_base, _ = macro_per([it for it in base11.values() if it["language"] in vs])
    for kind in ("G11", "G47"):
        rep11 = {it["filename"]: it for it in items_of(arm, kind, 11)}
        fns = sorted(set(base11) & set(rep11))
        macro_rep, _ = macro_per([rep11[f] for f in fns if rep11[f]["language"] in vs])
        n_hyp_eq = sum(1 for f in fns if rep11[f]["hyp"] == base11[f]["hyp"])
        n_ed_eq = sum(1 for f in fns if rep11[f]["edits"] == base11[f]["edits"])
        n_fr_eq = sum(1 for f in fns if rep11[f]["frames"] == base11[f]["frames"])
        vfn = [f for f in fns if base11[f]["language"] in vs]
        rep_summary_rows.append({
            "arm": arm, "replicate_source": f"{kind}_seed11", "n_items_common": len(fns),
            "n_valid_common": len(vfn),
            "hyp_equal_all": n_hyp_eq, "hyp_equal_rate_all": n_hyp_eq / len(fns) if fns else None,
            "hyp_equal_valid": sum(1 for f in vfn if rep11[f]["hyp"] == base11[f]["hyp"]),
            "hyp_equal_rate_valid": (sum(1 for f in vfn if rep11[f]["hyp"] == base11[f]["hyp"]) / len(vfn)) if vfn else None,
            "edits_equal_all": n_ed_eq, "frames_equal_all": n_fr_eq,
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
                "arm": arm, "replicate_source": f"{kind}_seed11", "filename": f, "language": b_it["language"],
                "valid": b_it["language"] in vs,
                "hyp_equal": r_it["hyp"] == b_it["hyp"],
                "hyp_len_baseline": len(b_it["hyp"]), "hyp_len_replicate": len(r_it["hyp"]),
                "edits_baseline": b_it["edits"], "edits_replicate": r_it["edits"],
                "frames_baseline": b_it["frames"], "frames_replicate": r_it["frames"],
                "cap_baseline": bool(b_it["hit_max_frames"]), "cap_replicate": bool(r_it["hit_max_frames"]),
                "ref_equal": r_it["ref"] == b_it["ref"],
                "per_baseline": b_it["edits"] / b_it["ref_len"] if b_it["ref_len"] else None,
                "per_replicate": r_it["edits"] / r_it["ref_len"] if r_it["ref_len"] else None,
            })

# ---- PER method validation on baseline pooled ---------------------------
val_rows = []
val_maxdiff = 0.0
for arm in ("S11", "S23"):
    d = sources[(arm, "baseline")]
    its = d["items"]  # pooled seeds 11+29
    by = collections.defaultdict(lambda: [0, 0, 0])
    for it in its:
        by[it["language"]][0] += it["edits"]; by[it["language"]][1] += it["ref_len"]; by[it["language"]][2] += 1
    for lang, (e, rl, n) in sorted(by.items()):
        per_rec = e / rl if rl else float("nan")
        ref = d["by_condition_language"][f"upb_true_cfg2|{lang}"]["per"]
        val_rows.append({"arm": arm, "language": lang, "n_pooled_seeds": n, "per_recomputed": per_rec,
                         "per_by_condition_language": ref, "abs_diff": abs(per_rec - ref)})
        val_maxdiff = max(val_maxdiff, abs(per_rec - ref))

# ---- 4. gate probabilities ----------------------------------------------
gate_rows = []
for scope_label, k, n in [(r["scope"], r["k"], r["n"]) for r in pooled_rows if "pooled_seeds" in r["scope"] or r["scope"] == "both_arms_pooled_3seeds_valid"]:
    ph, lo, hi = wilson(k, n)
    gate_rows.append({"scope": scope_label, "pooled_k": k, "pooled_n": n, "pooled_rate": ph,
                      "wilson_lo": lo, "wilson_hi": hi,
                      "P_caps_gt3_n60_plugin": prob_gt3_binom(60, ph),
                      "P_caps_gt3_n60_at_wilson_lo": prob_gt3_binom(60, lo),
                      "P_caps_gt3_n60_at_wilson_hi": prob_gt3_binom(60, hi),
                      "P_caps_gt3_n60_betabinom_uniform_prior": prob_gt3_betabinom(60, k, n),
                      "P_caps_le3_n60_plugin": binom_cdf_le(3, 60, ph),
                      "P_all3_seeds_le3_plugin_indep": binom_cdf_le(3, 60, ph) ** 3})
# post-hoc sensitivity: pooled over seeds 29+47 only (seed11 is 0 in both arms)
for arm in ("S11", "S23"):
    k = sum(r["valid_caps"] for r in per_seed_rows if r["arm"] == arm and r["seed"] in (29, 47))
    n = sum(r["valid_n"] for r in per_seed_rows if r["arm"] == arm and r["seed"] in (29, 47))
    ph, lo, hi = wilson(k, n)
    gate_rows.append({"scope": f"{arm}_pooled_seeds_29_47only_valid_SENSITIVITY", "pooled_k": k, "pooled_n": n, "pooled_rate": ph,
                      "wilson_lo": lo, "wilson_hi": hi,
                      "P_caps_gt3_n60_plugin": prob_gt3_binom(60, ph),
                      "P_caps_gt3_n60_at_wilson_lo": prob_gt3_binom(60, lo),
                      "P_caps_gt3_n60_at_wilson_hi": prob_gt3_binom(60, hi),
                      "P_caps_gt3_n60_betabinom_uniform_prior": prob_gt3_betabinom(60, k, n),
                      "P_caps_le3_n60_plugin": binom_cdf_le(3, 60, ph),
                      "P_all3_seeds_le3_plugin_indep": binom_cdf_le(3, 60, ph) ** 3})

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
write_csv("gate_probs.csv", gate_rows)
write_csv("itemset_checks.csv", itemset_checks)
write_csv("item_seed_caps_valid.csv", item_seed_rows)
write_csv("capped_items_any.csv", capped_any_rows)
write_csv("seed_effect_tests.csv", seed_tests,
          fields=["arm", "scope", "test", "n_items", "col_caps_11_29_47", "Q", "df", "p_chi2_df2",
                  "b_first_only", "c_second_only", "n_discordant", "p_exact_two_sided"])
write_csv("replication_seed11_summary.csv", rep_summary_rows)
write_csv("replication_seed11_items.csv", rep_item_rows)
write_csv("per_validation_baseline_pooled.csv", val_rows)

summary = {
    "valid_languages_by_source": valid_langs_by_source,
    "valid_expected_match_all_sources": all(set(v) == VALID_EXPECTED for v in valid_langs_by_source.values()),
    "file_sha256": file_hashes,
    "per_seed_arm": per_seed_rows,
    "pooled_caps": pooled_rows,
    "gate_probs": gate_rows,
    "overlap_valid": overlap,
    "seed_effect_tests": seed_tests,
    "replication_seed11_summary": rep_summary_rows,
    "per_validation_max_abs_diff_vs_by_condition_language": val_maxdiff,
    "itemset_checks": itemset_checks,
    "status_by_source": {f"{a}/{k}": sources[(a, k)].get("status") for a in ("S11", "S23") for k in ("baseline", "G11", "G47")},
    "n_items_by_source": {f"{a}/{k}": len(sources[(a, k)]["items"]) for a in ("S11", "S23") for k in ("baseline", "G11", "G47")},
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(json.dumps({"per_seed_arm": per_seed_rows, "pooled": pooled_rows, "gate": gate_rows,
                  "per_validation_max_abs_diff": val_maxdiff,
                  "overlap": {a: {k: v for k, v in overlap[a].items() if k not in ("capped_exactly1",)} for a in overlap},
                  "replication": rep_summary_rows}, indent=2, ensure_ascii=False))
print("WROTE", OUT)

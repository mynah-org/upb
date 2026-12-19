#!/usr/bin/env python3
"""DE gate sensitivity + anomaly item for SEQSTEP3TRIM25P-S11 and -S23 (dgx).

Adapted from reviews/20261218_trim17ps23/de_gate_sensitivity.py
(forms_for() verbatim from reviews/20261218_deanomaly/, B=20000,
seed 20261218), applied to both seeds in one run:
  cand11 = SEQSTEP3TRIM25P-S11 DE vs SEQTRIM-S11 (step-2 parent, gated)
                                and vs DEACQ-S11 (step-0 anchor, gated)
                                and vs SEQSTEP3TRIM2-S11 (full pool, descriptive)
                                and vs SEQSTEP3TRIM17P-S11 (17% pool, descriptive)
                                and vs SEQSTEP3TRIM25P-S23 (cross-seed, descriptive)
  cand23 = SEQSTEP3TRIM25P-S23 DE vs SEQTRIM-S23 (step-2 parent, gated)
                                and vs DEACQ-S23 (step-0 anchor, gated)
                                and vs SEQSTEP3TRIM2-S23 (full pool, descriptive)
                                and vs SEQSTEP3TRIM17P-S23 (17% pool, descriptive)
                                and vs SEQSTEP3TRIM25P-S11 (cross-seed, descriptive)
Target item de__5283_4428_000564 (the s11 STEP3TRIM2 loop unit, PER 3.143)
reported for both candidates and all baselines. Also panel loop counts
for each candidate, including the Neon Q3 catastrophic-loop definition
(reviews/20261218_neon11 Q3): not hit_max_frames AND
(PER > 1.0 OR hyp_len > 2.0 * ref_len). Mean-utterance form is the
preregistered gated form and STANDS as written; all other forms are
labelled non-gating sensitivity analogs (Neon Q3 companion).

usage: de_gate_sensitivity.py NC1_ROOT OUT_PREFIX
writes OUT_PREFIX.json, OUT_PREFIX_gate.csv, OUT_PREFIX_target.csv
"""
import csv, json, random, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUTP = Path(sys.argv[2])
TARGET_FN = "de__5283_4428_000564"
rng_seed = 20261218

ARMS = {
    "S3TRIM25PS11": "SEQSTEP3TRIM25P-S11DE-EMA",
    "TRIM11": "SEQTRIM-S11DE-EMA",
    "DEACQ11": "DEACQ-S11E500-EMA",
    "S3TRIM2S11": "SEQSTEP3TRIM2-S11DE-EMA",
    "S3TRIM17PS11": "SEQSTEP3TRIM17P-S11DE-EMA",
    "S3TRIM25PS23": "SEQSTEP3TRIM25P-S23DE-EMA",
    "TRIM23": "SEQTRIM-S23DE-EMA",
    "DEACQ23": "DEACQ-S23E500-EMA",
    "S3TRIM2S23": "SEQSTEP3TRIM2-S23DE-EMA",
    "S3TRIM17PS23": "SEQSTEP3TRIM17P-S23DE-EMA",
}

def load_rec(arm_dir):
    p = ROOT / arm_dir / f"{arm_dir}_preserve" / "recognition.json"
    return (json.loads(p.read_text()), p) if p.exists() else (None, p)

recs, target_rows = {}, {}
for label, d in ARMS.items():
    rec, p = load_rec(d)
    recs[label] = rec
    if rec is None:
        target_rows[label] = {"arm": label, "dir": d, "missing": str(p)}
        continue
    items = {(str(i["language"]), str(i["filename"]), str(i.get("seed"))): i for i in rec["items"]}
    cand_keys = sorted(k for k in items if k[1] == TARGET_FN)
    t = items.get(("de", TARGET_FN, "11")) or (items[cand_keys[0]] if cand_keys else None)
    if t is None:
        target_rows[label] = {"arm": label, "dir": d, "missing_target": True}
        continue
    pers = [(it["edits"]/it["ref_len"], k) for k, it in items.items() if it.get("ref_len")]
    def is_q3_loop(it):
        per = it["edits"]/it["ref_len"] if it.get("ref_len") else 0
        return (not it.get("hit_max_frames")) and (per > 1.0 or len(it.get("hyp") or []) > 2 * (it.get("ref_len") or 0))
    q3_units = [
        {"filename": k[1], "PER": round(items[k]["edits"]/items[k]["ref_len"], 3) if items[k].get("ref_len") else None,
         "ref_len": items[k]["ref_len"], "edits": items[k]["edits"],
         "hyp_len": len(items[k].get("hyp") or []), "hit_max": bool(items[k].get("hit_max_frames"))}
        for k in sorted(items) if is_q3_loop(items[k])]
    target_rows[label] = {
        "arm": label, "dir": d, "filename": t["filename"], "language": t["language"],
        "seed": t.get("seed"), "condition": t.get("condition"), "ref_len": t["ref_len"],
        "edits": t["edits"], "PER": round(t["edits"]/t["ref_len"], 4) if t["ref_len"] else None,
        "hyp_len": len(t.get("hyp") or []), "frames": t.get("frames"),
        "hit_max_frames": bool(t.get("hit_max_frames")),
        "ref_ipa": " ".join(t.get("ref") or []), "hyp_ipa": " ".join(t.get("hyp") or []),
        "n_PER_gt_1_panel": sum(1 for x, _ in pers if x > 1.0),
        "n_hyp_gt_2x_ref_panel": sum(1 for it in items.values() if len(it.get("hyp") or []) > 2 * (it.get("ref_len") or 0)),
        "n_catastrophic_Q3_panel": len(q3_units),
        "catastrophic_Q3_units_panel": q3_units,
        "loop_units_panel": [
            {"filename": k[1], "PER": round(x, 3), "ref_len": items[k]["ref_len"],
             "edits": items[k]["edits"], "hyp_len": len(items[k].get("hyp") or []),
             "hit_max": bool(items[k].get("hit_max_frames"))}
            for x, k in sorted(pers, reverse=True)
            if x > 1.0 or len(items[k].get("hyp") or []) > 2 * items[k]["ref_len"]],
    }

def paired_arrays(cand_label, base_label):
    rc, rb = recs.get(cand_label), recs.get(base_label)
    if rc is None or rb is None:
        return None
    ic = {(str(i["language"]), str(i["filename"]), str(i.get("seed"))): i for i in rc["items"]}
    ib = {(str(i["language"]), str(i["filename"]), str(i.get("seed"))): i for i in rb["items"]}
    rows = []
    for k in sorted(set(ic) & set(ib)):
        a, b = ic[k], ib[k]
        rows.append({"key": list(k), "diff": a["edits"]/a["ref_len"] - b["edits"]/b["ref_len"],
                     "ce": a["edits"], "be": b["edits"], "ref": a["ref_len"],
                     "cper": a["edits"]/a["ref_len"], "bper": b["edits"]/b["ref_len"]})
    return rows

def boot_ci(vals_fn, n, B=20000, seed=rng_seed):
    rng = random.Random(seed)
    stats = [vals_fn([rng.randrange(n) for _ in range(n)]) for _ in range(B)]
    stats.sort()
    return round(stats[int(0.025*B)], 4), round(stats[int(0.975*B)-1] if int(0.975*B) < B else stats[-1], 4)

def trimmed_mean(diffs, frac):
    s = sorted(diffs); k = int(frac*len(s))
    core = s[k:len(s)-k] if k else s
    return sum(core)/len(core)

def winsorized_mean(diffs, frac):
    s = sorted(diffs); k = int(frac*len(s))
    lo, hi = s[k], s[-1-k]
    return sum(min(max(x, lo), hi) for x in s)/len(s)

def forms_for(rows):
    diffs = [r["diff"] for r in rows]
    n = len(rows)
    def mean_idx(idx): return sum(diffs[i] for i in idx)/len(idx)
    def pooled_idx(idx):
        ce = sum(rows[i]["ce"] for i in idx); be = sum(rows[i]["be"] for i in idx); rf = sum(rows[i]["ref"] for i in idx)
        return ce/rf - be/rf
    def trim5_idx(idx): return trimmed_mean([diffs[i] for i in idx], 0.05)
    def trim1_idx(idx): return trimmed_mean([diffs[i] for i in idx], 0.01)
    def wins5_idx(idx): return winsorized_mean([diffs[i] for i in idx], 0.05)
    def clip1_idx(idx): return sum(min(rows[i]["cper"], 1.0)-min(rows[i]["bper"], 1.0) for i in idx)/len(idx)
    allidx = list(range(n))
    res = {}
    for name, fn in [("mean_utt_PREREGISTERED", mean_idx), ("pooled", pooled_idx),
                     ("trimmed5pct_symmetric", trim5_idx), ("trimmed1pct_symmetric", trim1_idx),
                     ("winsorized5pct", wins5_idx), ("per_clipped_at_1.0", clip1_idx)]:
        pt = fn(allidx); lo, hi = boot_ci(fn, n=n)
        res[name] = {"point": round(pt, 4), "ci95": [lo, hi],
                     "analog_pass_point<=0.015_CIup<=0.020": bool(pt <= 0.015 and hi <= 0.020),
                     "gating": name == "mean_utt_PREREGISTERED"}
    ti = next((i for i, r in enumerate(rows) if r["key"][1] == TARGET_FN), None)
    if ti is not None:
        keep = [i for i in range(n) if i != ti]
        sub = [rows[i] for i in keep]
        sd = sum(r["diff"] for r in sub)
        # bootstrap CIs on n=99 excl-target subsets (mean + pooled), same conventions
        def mean_sub(idx): return sum(sub[i]["diff"] for i in idx)/len(idx)
        def pooled_sub(idx):
            ce = sum(sub[i]["ce"] for i in idx); be = sum(sub[i]["be"] for i in idx); rf = sum(sub[i]["ref"] for i in idx)
            return ce/rf - be/rf
        res["mean_utt_excl_target_LOO"] = {"point": round(sd/len(sub), 4), "ci95": list(boot_ci(mean_sub, n=len(sub))), "n": len(sub)}
        res["pooled_excl_target_LOO"] = {"point": round(pooled_sub(list(range(len(sub)))), 4), "ci95": list(boot_ci(pooled_sub, n=len(sub))), "n": len(sub)}
        res["target"] = {"diff": round(rows[ti]["diff"], 4), "cper": round(rows[ti]["cper"], 4),
                         "bper": round(rows[ti]["bper"], 4), "ref": rows[ti]["ref"],
                         "cedits": rows[ti]["ce"], "bedits": rows[ti]["be"]}
        tot_excess = sum(r["ce"] for r in rows) - sum(r["be"] for r in rows)
        res["target_share_of_mean_delta_pct"] = round(100*rows[ti]["diff"]/sum(diffs), 1) if sum(diffs) else None
        res["target_share_of_pooled_excess_edits_pct"] = round(100*(rows[ti]["ce"]-rows[ti]["be"])/tot_excess, 1) if tot_excess else None
    res["top_diffs"] = [{"key": r["key"], "diff": round(r["diff"], 3), "cper": round(r["cper"], 3),
                         "bper": round(r["bper"], 3), "ref": r["ref"], "cedits": r["ce"], "bedits": r["be"]}
                        for r in sorted(rows, key=lambda r: r["diff"], reverse=True)[:6]]
    res["W_T_B_worse_tied_better"] = [sum(1 for r in rows if r["diff"] > 1e-12),
                                      sum(1 for r in rows if abs(r["diff"]) <= 1e-12),
                                      sum(1 for r in rows if r["diff"] < -1e-12)]
    res["pooled_counts"] = {"cand_edits": sum(r["ce"] for r in rows), "base_edits": sum(r["be"] for r in rows),
                            "refs": sum(r["ref"] for r in rows)}
    return res

gate = {}
CONTRASTS = [
    ("S3TRIM25PS11", "TRIM11", "S11_vs_SEQTRIM-S11_step2parent"),
    ("S3TRIM25PS11", "DEACQ11", "S11_vs_DEACQ-S11_step0anchor"),
    ("S3TRIM25PS11", "S3TRIM2S11", "S11_vs_SEQSTEP3TRIM2-S11_descriptive"),
    ("S3TRIM25PS11", "S3TRIM17PS11", "S11_vs_SEQSTEP3TRIM17P-S11_descriptive"),
    ("S3TRIM25PS11", "S3TRIM25PS23", "S11_vs_SEQSTEP3TRIM25P-S23_crossseed_descriptive"),
    ("S3TRIM25PS23", "TRIM23", "S23_vs_SEQTRIM-S23_step2parent"),
    ("S3TRIM25PS23", "DEACQ23", "S23_vs_DEACQ-S23_step0anchor"),
    ("S3TRIM25PS23", "S3TRIM2S23", "S23_vs_SEQSTEP3TRIM2-S23_descriptive"),
    ("S3TRIM25PS23", "S3TRIM17PS23", "S23_vs_SEQSTEP3TRIM17P-S23_descriptive"),
    ("S3TRIM25PS23", "S3TRIM25PS11", "S23_vs_SEQSTEP3TRIM25P-S11_crossseed_descriptive"),
]
for cand, base, lbl in CONTRASTS:
    rows = paired_arrays(cand, base)
    gate[lbl] = {"n": len(rows) if rows else 0}
    if rows:
        gate[lbl]["forms"] = forms_for(rows)

out = {"target_file": TARGET_FN, "target_rows": target_rows, "gate_sensitivity": gate}
OUTP.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
grows = []
for lbl, g in gate.items():
    for form, v in (g.get("forms") or {}).items():
        if not isinstance(v, dict) or "point" not in v:
            continue
        grows.append({"contrast": lbl, "form": form, "point": v["point"], "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1],
                      "analog_pass": v.get("analog_pass_point<=0.015_CIup<=0.020", ""), "gating": v.get("gating", "")})
with open(str(OUTP) + "_gate.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(grows[0].keys())); w.writeheader(); w.writerows(grows)
with open(str(OUTP) + "_target.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["arm", "dir", "filename", "seed", "PER", "edits", "ref_len", "hyp_len", "frames",
              "hit_max_frames", "n_PER_gt_1_panel", "n_hyp_gt_2x_ref_panel", "n_catastrophic_Q3_panel", "ref_ipa", "hyp_ipa"]
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for r in target_rows.values():
        w.writerow({k: r.get(k) for k in fields})
print(json.dumps({"target_rows": {k: {kk: vv for kk, vv in v.items() if kk not in ("ref_ipa", "hyp_ipa", "loop_units_panel", "catastrophic_Q3_units_panel")} for k, v in target_rows.items()},
                  "gate": grows}, ensure_ascii=False, indent=1))
print("WROTE", str(OUTP) + ".json", str(OUTP) + "_gate.csv", str(OUTP) + "_target.csv")

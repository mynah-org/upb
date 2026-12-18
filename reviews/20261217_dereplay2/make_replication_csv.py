#!/usr/bin/env python3
"""Assemble seed_replication.csv from the two arms' summary.json outputs
(already computed on the workers by analyze_dereplay2.py). Pure stdlib
JSON summarisation; no recognition/model data is touched.

usage: make_replication_csv.py OUT.csv [A_s11_dir B_s23_dir]
Defaults: A_s11/ B_s23/ relative to this script's directory.
"""
import csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

def de_vs_parent(summary_path, pair_key):
    s = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    v = s["paired"][pair_key]
    return v, s

def pv_caps(summary_path, arm_key):
    s = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    return s["caps"][arm_key]

def main(argv):
    out = Path(argv[1]) if len(argv) > 1 else HERE / "seed_replication.csv"
    a_dir = Path(argv[2]) if len(argv) > 2 else HERE / "A_s11"
    b_dir = Path(argv[3]) if len(argv) > 3 else HERE / "B_s23"
    rows = []
    # s11 lambda1-DEREPLAY vs parent (recheck pair in A run; s23 lambda1 vs parent in B run)
    v11, s11 = de_vs_parent(a_dir / "summary.json", "DE_SEQDEREPLAY1_vs_DEACQ_parent")
    v23, s23 = de_vs_parent(b_dir / "summary.json", "DE_SEQQDEREPLAY23_vs_DEACQ23_parent")
    v2, _ = de_vs_parent(a_dir / "summary.json", "DE_SEQQDEREPLAY2_vs_DEACQ_parent")
    caps = {
        11: pv_caps(a_dir / "summary.json", "SEQDEREPLAY1/PV"),
        23: pv_caps(b_dir / "summary.json", "SEQQDEREPLAY23/PV"),
    }
    for seed, v, lam in [(11, v11, 1.0), (23, v23, 1.0)]:
        rows.append({
            "seed": seed, "lambda_vel": lam, "contrast": "DE-inclusive vs DEACQ parent (mean-utt paired)",
            "delta_mean": v["delta_mean"], "ci95_lo": v["ci95"][0], "ci95_hi": v["ci95"][1],
            "units_worse": v["units_worse"], "units_tied": v["units_tied"], "units_better": v["units_better"],
            "pv_caps_valid_only": caps[seed]["caps_valid_only"],
            "pv_caps_all_lang": caps[seed]["caps_all_lang"],
            "pv_caps_by_lang_valid": {k: n for k, n in caps[seed]["caps_by_lang"].items()
                                      if caps[seed]["valid_languages"].get(k)},
        })
    rows.append({
        "seed": 11, "lambda_vel": 2.0, "contrast": "DE-inclusive vs DEACQ parent (mean-utt paired)",
        "delta_mean": v2["delta_mean"], "ci95_lo": v2["ci95"][0], "ci95_hi": v2["ci95"][1],
        "units_worse": v2["units_worse"], "units_tied": v2["units_tied"], "units_better": v2["units_better"],
        "pv_caps_valid_only": pv_caps(a_dir / "summary.json", "SEQQDEREPLAY2/PV")["caps_valid_only"],
        "pv_caps_all_lang": pv_caps(a_dir / "summary.json", "SEQQDEREPLAY2/PV")["caps_all_lang"],
        "pv_caps_by_lang_valid": {},
    })
    fields = ["seed", "lambda_vel", "contrast", "delta_mean", "ci95_lo", "ci95_hi",
              "units_worse", "units_tied", "units_better",
              "pv_caps_valid_only", "pv_caps_all_lang", "pv_caps_by_lang_valid"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

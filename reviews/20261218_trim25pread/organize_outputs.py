#!/usr/bin/env python3
"""Mechanical per-arm split of worker outputs (no recomputation).

Inputs (staged copies of the dgx worker outputs at this dir's top level):
  out_s11_{unpaired,paired_de,paired_es,paired_pt,paired_pv,telemetry_rows}.csv
  out_s23_{unpaired,paired_de,paired_es,paired_pt,paired_pv,telemetry_rows}.csv
  summary_s11.json, summary_s23.json
  caps_dgx_full.csv
  de_gate_trim25p_gate.csv, de_gate_trim25p_target.csv, de_gate_trim25p.json
  pvseed_trim25p_{per_seed_arm,per_seed_language,capped_items,item_matrix,validation}.csv
  pvseed_trim25p.json
Outputs under A/ (SEQSTEP3TRIM25P-S11) and B/ (SEQSTEP3TRIM25P-S23):
filtered CSVs plus mechanical copies of the worker summaries and the
unified de_gate/pvseed JSONs. Row filters only; every number stays
byte-identical to the worker output.
"""
import csv, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def filt(src, dst, keep):
    rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
    fields = list(rows[0].keys()) if rows else []
    out = [r for r in rows if keep(r)]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(dst.name, len(out), "rows")

S11_ARMS = {"S3TRIM25PS11", "TRIM11", "S3TRIM2S11", "DEACQ11", "S3TRIM17PS11"}
S23_ARMS = {"S3TRIM25PS23", "TRIM23", "S3TRIM2S23", "DEACQ23", "S3TRIM17PS23"}

def main():
    for seed_tag, arm_set, cand_full, outdir in [
        ("s11", S11_ARMS, "SEQSTEP3TRIM25P-S11", ROOT / "A"),
        ("s23", S23_ARMS, "SEQSTEP3TRIM25P-S23", ROOT / "B"),
    ]:
        filt(ROOT / f"out_{seed_tag}_unpaired.csv", outdir / "unpaired.csv", lambda r: True)
        for name in ("paired_de", "paired_es", "paired_pt", "paired_pv"):
            filt(ROOT / f"out_{seed_tag}_{name}.csv", outdir / f"{name}.csv",
                 lambda r: "S3TRIM25P" in r["pair"])
        filt(ROOT / f"out_{seed_tag}_telemetry_rows.csv", outdir / "telemetry_rows.csv",
             lambda r: r["arm"] == "S3TRIM25P")
        filt(ROOT / "caps_dgx_full.csv", outdir / "caps.csv",
             lambda r, cf=cand_full: r["arm"].startswith(cf))
        # de_gate (unified run): contrasts prefixed S11_/S23_; target arms by seed set
        filt(ROOT / "de_gate_trim25p_gate.csv", outdir / "de_gate_sensitivity.csv",
             lambda r, p=f"{seed_tag.upper()}_": r["contrast"].startswith(p))
        filt(ROOT / "de_gate_trim25p_target.csv", outdir / "de_anomaly_target.csv",
             lambda r, s=arm_set: r["arm"] in s)
        shutil.copyfile(ROOT / "de_gate_trim25p.json", outdir / f"de_gate_trim25p_{seed_tag}.json")
        # pvseed (unified run)
        for src_name, dst_name in [
            ("pvseed_trim25p_per_seed_arm.csv", "pv_per_seed_arm.csv"),
            ("pvseed_trim25p_per_seed_language.csv", "pv_per_seed_language.csv"),
            ("pvseed_trim25p_capped_items.csv", "pv_capped_items_by_seed.csv"),
            ("pvseed_trim25p_item_matrix.csv", "pv_item_caps_matrix.csv"),
            ("pvseed_trim25p_validation.csv", "pv_per_validation.csv"),
        ]:
            filt(ROOT / src_name, outdir / dst_name, lambda r, s=arm_set: r["arm"] in s)
        shutil.copyfile(ROOT / "pvseed_trim25p.json", outdir / f"pvseed_trim25p_{seed_tag}.json")
        shutil.copyfile(ROOT / f"summary_{seed_tag}.json", outdir / "summary.json")

if __name__ == "__main__":
    main()

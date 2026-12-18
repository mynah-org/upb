#!/usr/bin/env python3
"""Mechanical per-arm split of worker outputs (no recomputation).

Inputs (staged copies of worker outAB2/outC2 outputs + final caps files):
  outAB2_{unpaired,paired_de,paired_es,paired_pv,telemetry_rows}.csv
  outC2_{unpaired,paired_de,paired_es,paired_pt,paired_pv,telemetry_rows}.csv
  caps_dgx2_full.csv, caps_dgx_full.csv
Outputs: A/ (SEQCOV25), B/ (SEQPROP10), C/ (SEQSTEP3TRIM) filtered CSVs.
Row filters only; every number stays byte-identical to the worker output.
"""
import csv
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


def main():
    # A: COV25 (refs PROP25R/PARENT kept in unpaired for context)
    filt(ROOT / "outAB2_unpaired.csv", ROOT / "A/unpaired.csv",
         lambda r: r["arm"] in ("COV25", "PROP25R", "PARENT"))
    for name in ("paired_de", "paired_es", "paired_pv"):
        filt(ROOT / f"outAB2_{name}.csv", ROOT / f"A/{name}.csv",
             lambda r: "COV25" in r["pair"])
    filt(ROOT / "outAB2_telemetry_rows.csv", ROOT / "A/telemetry_rows.csv",
         lambda r: r["arm"] == "COV25")
    filt(ROOT / "caps_dgx2_full.csv", ROOT / "A/caps.csv",
         lambda r: r["arm"].startswith("SEQCOV25"))
    # B: PROP10
    filt(ROOT / "outAB2_unpaired.csv", ROOT / "B/unpaired.csv",
         lambda r: r["arm"] in ("PROP10", "PROP25R", "PARENT"))
    for name in ("paired_de", "paired_es", "paired_pv"):
        filt(ROOT / f"outAB2_{name}.csv", ROOT / f"B/{name}.csv",
             lambda r: "PROP10" in r["pair"])
    filt(ROOT / "outAB2_telemetry_rows.csv", ROOT / "B/telemetry_rows.csv",
         lambda r: r["arm"] == "PROP10")
    filt(ROOT / "caps_dgx2_full.csv", ROOT / "B/caps.csv",
         lambda r: r["arm"].startswith("SEQPROP10"))
    # C: STEP3TRIM (all worker pairs already have S3TRIM as candidate)
    filt(ROOT / "outC2_unpaired.csv", ROOT / "C/unpaired.csv", lambda r: True)
    for name in ("paired_de", "paired_es", "paired_pt", "paired_pv"):
        filt(ROOT / f"outC2_{name}.csv", ROOT / f"C/{name}.csv",
             lambda r: "S3TRIM" in r["pair"])
    filt(ROOT / "outC2_telemetry_rows.csv", ROOT / "C/telemetry_rows.csv",
         lambda r: r["arm"] == "S3TRIM")
    filt(ROOT / "caps_dgx_full.csv", ROOT / "C/caps.csv",
         lambda r: r["arm"].startswith("SEQSTEP3TRIM"))


if __name__ == "__main__":
    main()

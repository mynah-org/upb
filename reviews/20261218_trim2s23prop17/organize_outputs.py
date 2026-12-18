#!/usr/bin/env python3
"""Mechanical per-arm split of worker outputs (no recomputation).

Inputs (staged copies of worker outA/outB outputs + final caps files):
  outA_{unpaired,paired_de,paired_es,paired_pt,paired_pv,telemetry_rows}.csv
  outB_{unpaired,paired_de,paired_es,paired_pv,telemetry_rows}.csv
  caps_dgx_full.csv, caps_dgx2_full.csv
Outputs: A/ (SEQSTEP3TRIM2-S23), B/ (SEQPROP17P-S11) filtered CSVs.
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
    # A: STEP3TRIM2-S23 (dgx worker pairs all have S3TRIM2S23 as candidate)
    filt(ROOT / "outA_unpaired.csv", ROOT / "A/unpaired.csv", lambda r: True)
    for name in ("paired_de", "paired_es", "paired_pt", "paired_pv"):
        filt(ROOT / f"outA_{name}.csv", ROOT / f"A/{name}.csv",
             lambda r: "S3TRIM2S23" in r["pair"])
    filt(ROOT / "outA_telemetry_rows.csv", ROOT / "A/telemetry_rows.csv",
         lambda r: r["arm"] == "S3TRIM2S23")
    filt(ROOT / "caps_dgx_full.csv", ROOT / "A/caps.csv",
         lambda r: r["arm"].startswith("SEQSTEP3TRIM2-S23"))
    # B: PROP17P (dgx2)
    filt(ROOT / "outB_unpaired.csv", ROOT / "B/unpaired.csv", lambda r: True)
    for name in ("paired_de", "paired_es", "paired_pv"):
        filt(ROOT / f"outB_{name}.csv", ROOT / f"B/{name}.csv",
             lambda r: "PROP17P" in r["pair"])
    filt(ROOT / "outB_telemetry_rows.csv", ROOT / "B/telemetry_rows.csv",
         lambda r: r["arm"] == "PROP17P")
    filt(ROOT / "caps_dgx2_full.csv", ROOT / "B/caps.csv",
         lambda r: r["arm"].startswith("SEQPROP17P"))


if __name__ == "__main__":
    main()

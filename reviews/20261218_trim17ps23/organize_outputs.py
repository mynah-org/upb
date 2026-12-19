#!/usr/bin/env python3
"""Mechanical per-arm split of worker outputs (no recomputation).

Inputs (staged copies of the dgx worker outputs at this dir's top level):
  out_{unpaired,paired_de,paired_es,paired_pt,paired_pv,telemetry_rows}.csv
  caps_dgx_full.csv
Outputs under A/ (SEQSTEP3TRIM17P-S23) filtered CSVs. Row filters only;
every number stays byte-identical to the worker output.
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
    filt(ROOT / "out_unpaired.csv", ROOT / "A/unpaired.csv", lambda r: True)
    for name in ("paired_de", "paired_es", "paired_pt", "paired_pv"):
        filt(ROOT / f"out_{name}.csv", ROOT / f"A/{name}.csv",
             lambda r: "S3TRIM17P" in r["pair"])
    filt(ROOT / "out_telemetry_rows.csv", ROOT / "A/telemetry_rows.csv",
         lambda r: r["arm"] == "S3TRIM17P")
    filt(ROOT / "caps_dgx_full.csv", ROOT / "A/caps.csv",
         lambda r: r["arm"].startswith("SEQSTEP3TRIM17P-S23"))

if __name__ == "__main__":
    main()

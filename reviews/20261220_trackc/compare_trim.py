#!/usr/bin/env python3
"""Compare TRIM25P mismatched falsifier cells vs matched sweep controls.

usage: compare_trim.py FT3_READOUT.json SWEEP_ALL13.json OUT.json
Per pair/direction (L12 a1.0): delta = probe_frozen cell - clean own
(creation -> clean_host, abolition -> clean_mod), mismatched vs matched.
Refusals (no ok token) reported as None with the cell tag.
"""
import json
import sys
from pathlib import Path


def cell_score(cell):
    if not cell:
        return None
    toks = [t for t in cell.get("tokens", []) if t.get("status") == "ok"]
    if not toks:
        return None
    return sum(t["probe_frozen_score"] for t in toks) / len(toks)


def main():
    fals = json.load(open(sys.argv[1]))
    matched = json.load(open(sys.argv[2]))
    out = []
    for pair_base, fp in fals["pairs"].items():
        mp = matched["pairs"].get(pair_base, {})
        for clean_key, dname in (("clean_host", "creation"), ("clean_mod", "abolition")):
            clean = fp[clean_key][0]["probe_frozen_score"] if fp.get(clean_key) else None
            mtag = f"{pair_base}__L12_{dname}_a1p0"
            ftag = f"{pair_base}__L12_{dname}_a1p0_mismatch"
            ms = cell_score(mp.get("cells", {}).get(mtag))
            fs = cell_score(fp.get("cells", {}).get(ftag))
            out.append({
                "pair": pair_base, "direction": dname,
                "clean_score": clean,
                "delta_matched": None if (ms is None or clean is None) else round(ms - clean, 3),
                "delta_mismatched": None if (fs is None or clean is None) else round(fs - clean, 3),
                "matched_frames": (mp.get("cells", {}).get(mtag) or {}).get("frames"),
                "mismatched_frames": (fp.get("cells", {}).get(ftag) or {}).get("frames"),
                "mismatched_status": (fp.get("cells", {}).get(ftag) or {}).get("run_status"),
            })
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    for r in out:
        print(r["pair"][-12:], r["direction"][:4],
              "matched Δ", r["delta_matched"], f"(f={r['matched_frames']})",
              "| mismatched Δ", r["delta_mismatched"], f"(f={r['mismatched_frames']}, {r['mismatched_status']})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare mismatched falsifier cells vs matched sweep controls (local, CPU).

usage: compare_falsifier.py FALSIFY_READOUT.json MATCHED_READOUT.json OUT.json
Per pair/direction/layer/alpha: delta = cell probe_frozen_score - clean own
(creation -> clean_host, abolition -> clean_mod), mismatched vs matched.
Falsifier cells matched to a pair via cell info target_filename.
Pure json; no worker access.
"""
import json
import re
import sys
from pathlib import Path

TAG_RE = re.compile(r"^(AB|BA)-(CRE|ABOL)-L(\d+)-A(10|5)$")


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
        f_cells = {}
        for tag, cell in fp.get("cells", {}).items():
            m = TAG_RE.match(tag)
            if m:
                f_cells[(m.group(2), int(m.group(3)), int(m.group(4)))] = cell
        for clean_key, direction in (("clean_host", "CRE"), ("clean_mod", "ABOL")):
            clean = fp[clean_key][0]["probe_frozen_score"] if fp.get(clean_key) else None
            dname = "creation" if direction == "CRE" else "abolition"
            for layer in (6, 12, 18):
                for alpha, atag, aval in ((1.0, "a1p0", 10), (0.5, "a0p5", 5)):
                    mtag = f"{pair_base}__L{layer}_{dname}_{atag}"
                    ms = cell_score(mp.get("cells", {}).get(mtag))
                    fs = cell_score(f_cells.get((direction, layer, aval)))
                    out.append({
                        "pair": pair_base, "direction": direction, "layer": layer,
                        "alpha": alpha, "matched_tag": mtag,
                        "clean_score": clean,
                        "delta_matched": None if (ms is None or clean is None) else round(ms - clean, 3),
                        "delta_mismatched": None if (fs is None or clean is None) else round(fs - clean, 3),
                        "matched_frames": (mp.get("cells", {}).get(mtag) or {}).get("frames"),
                        "mismatched_frames": (f_cells.get((direction, layer, aval)) or {}).get("frames"),
                    })
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    for r in out:
        print(r["pair"][-9:], r["direction"], f"L{r['layer']}", f"a{r['alpha']}",
              "matched Δ", r["delta_matched"], f"(f={r['matched_frames']})",
              "| mismatched Δ", r["delta_mismatched"], f"(f={r['mismatched_frames']})")


if __name__ == "__main__":
    main()

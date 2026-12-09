#!/usr/bin/env python3
"""C-MERGE generation parity (CPU): the u7_gen.py path that generates the merged model must reproduce, bit for bit, the
PX-ta-eval / PX-kab-eval wavs of base and of each single-donor delta on the same (model, role, filename, seed).
PASS = every compared pair has identical samples; anything else = FAIL (the PX comparators cannot be reused as paired
controls). usage: cmerge_parity.py OUT.json GEN_DIR:PX_GEN_DIR [GEN_DIR:PX_GEN_DIR ...]"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf

out, rows = sys.argv[1], []
for spec in sys.argv[2:]:
    g, px = [Path(x) for x in spec.split(":")]
    mine = json.load(open(g / "results.json"))["records"]
    ref = {(r["model"], r["role"], r["filename"], r["seed"]): r for r in json.load(open(px / "results.json"))["records"]}
    for r in mine:
        k = (r["model"], r["role"], r["filename"], r["seed"])
        o = ref.get(k)
        if o is None:
            rows.append({"key": list(k), "status": "NO_PX_RECORD"}); continue
        a, _ = sf.read(str(g / r["file"]), dtype="float32"); b, _ = sf.read(str(px / o["file"]), dtype="float32")
        same = a.shape == b.shape and np.array_equal(a, b)
        n = min(len(a), len(b))
        rows.append({"key": list(k), "status": "IDENTICAL" if same else "DIFFERENT", "len": [len(a), len(b)],
                     "max_abs_common": float(np.abs(a[:n] - b[:n]).max()) if n else None})
ok = rows and all(r["status"] == "IDENTICAL" for r in rows)
summary = {s: sum(r["status"] == s for r in rows) for s in ("IDENTICAL", "DIFFERENT", "NO_PX_RECORD")}
json.dump({"status": "PASS" if ok else "FAIL", "summary": summary, "rows": rows}, open(out, "w"), indent=1, ensure_ascii=False)
print("PARITY", "PASS" if ok else "FAIL", summary)

#!/usr/bin/env python3
"""Compare two generation directories record by record (condition, filename, seed): frames and waveform.
usage: compare_gen.py A/gen B/gen -> JSON {common, only_a, only_b, frames_differ, max_abs_diff}"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

a, b = Path(sys.argv[1]), Path(sys.argv[2])
ra, rb = ({(r["condition"], r["filename"], r["seed"]): r for r in json.loads((d / "results.json").read_text())["records"]}
          for d in (a, b))
common = sorted(set(ra) & set(rb))
frames_differ, worst = 0, 0.0
for k in common:
    if ra[k]["frames"] != rb[k]["frames"]:
        frames_differ += 1
        continue
    x, _ = sf.read(a / ra[k]["wav_file"], dtype="float32")
    y, _ = sf.read(b / rb[k]["wav_file"], dtype="float32")
    if len(x) != len(y):
        frames_differ += 1
    elif len(x):
        worst = max(worst, float(np.abs(x - y).max()))
print(json.dumps({"common": len(common), "only_a": len(set(ra) - set(rb)), "only_b": len(set(rb) - set(ra)),
                  "frames_differ": frames_differ, "max_abs_diff": worst}))

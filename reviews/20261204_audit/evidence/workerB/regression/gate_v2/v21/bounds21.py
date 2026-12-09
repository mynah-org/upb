#!/usr/bin/env python3
"""Gate v2.1 input: hybrid speech bounds (stit.speech_bounds.measure_hybrid + ctc_span) for the REPLAY rows of an
evaluation run (the only rows the v2 length check reads). usage: bounds21.py EVAL_RUN_DIR OUT.jsonl (no overwrite)"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, soundfile as sf
import speech_bounds as SB, ctc_span as CS
ev, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists(): raise SystemExit(f"refusing to overwrite {out}")
res = json.load(open(ev / "gen/results.json")); n = 0
with open(str(out) + ".tmp", "w") as f:
    for x in res["records"]:
        if x["role"] != "eval_replay": continue
        a, sr = sf.read(str(ev / "gen" / x["file"]), dtype="float64", always_2d=True); a = a.mean(axis=1)
        s, e, k = CS.span(a, sr); m = SB.measure_hybrid(a, sr, s, e)
        f.write(json.dumps({"system": x["model"], "item": f"{x['role']}/{x['filename']}#s{x['seed']}", "frames": x["frames"],
                            "ctc_phone_frames": k, "evaluator": SB.hybrid_evaluator(), **m}) + "\n"); n += 1
Path(str(out) + ".tmp").rename(out); print("BOUNDS21_DONE", n, out)

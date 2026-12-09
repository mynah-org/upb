#!/usr/bin/env python3
"""Gate v2 input: stit.speech_bounds estimates for every output of an evaluation run (CPU, reads wavs only).
usage: bounds.py EVAL_RUN_DIR OUT.jsonl   (refuses to overwrite OUT)"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import speech_bounds as SB  # byte copy of stit.speech_bounds (sha in V2_FROZEN_sha256.txt)
ev, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    raise SystemExit(f"refusing to overwrite {out}")
res = json.load(open(ev / "gen/results.json"))
n = 0
with open(str(out) + ".tmp", "w") as f:
    for x in res["records"]:
        m = SB.measure_file(ev / "gen" / x["file"])
        f.write(json.dumps({"system": x["model"], "item": f"{x['role']}/{x['filename']}#s{x['seed']}", "frames": x["frames"],
                            "evaluator": SB.evaluator(), **m}) + "\n"); n += 1
Path(str(out) + ".tmp").rename(out)
print("BOUNDS_DONE", n, out)

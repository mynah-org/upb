#!/usr/bin/env python3
"""Existence (stat only, no decoding) of audio/prompt_audio paths in a pool."""
import json
import collections
from pathlib import Path
import sys

pool = Path(sys.argv[1])
rows = [json.loads(l) for l in pool.read_text(encoding="utf-8").splitlines() if l.strip()]
res = {}
for field in ("audio", "prompt_audio"):
    present = [r for r in rows if r.get(field)]
    missing = [r[field] for r in present if not Path(r[field]).exists()]
    res[field] = {"rows_with_field": len(present), "missing": len(missing),
                  "missing_examples": missing[:5]}
print(json.dumps(res, indent=1, sort_keys=True))
print("AUDIO_PATHS_ALL_PRESENT" if res["audio"]["missing"] == 0 and res["prompt_audio"]["missing"] == 0
      else "AUDIO_PATHS_MISSING_FOUND")

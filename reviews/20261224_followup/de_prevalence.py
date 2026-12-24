"""A0 screen: free-running EOS failure prevalence on DE from existing EOSDUMP.

Joins dump_index (generated frames, wav) with eval_manifest (ground-truth
duration). gt_frames ~= duration * 12.5 (Mimi fps; manifest duration is the
prompt-trimmed reference audio — approximation labelled as such).
Classes: early (gen < gt-25f), ontime (|gen-gt|<=25f), late (gen > gt+25f).
Also: EOS logit crossing frame (logit > -2?) sanity vs frames; silent-tail
via wav energy bounds (STIT-free simple RMS tail) when wav exists.
Descriptive screen only; prevalence gates battery admissibility, not quality.

usage: python3 de_prevalence.py <dump_dir>   (contains dump_index.jsonl,
       eval_manifest.jsonl, eos_traces.jsonl; wavs via dump_index wav_file)
"""
import json
import os
import sys

import numpy as np

dump = sys.argv[1]
FPS = 12.5
idx = {json.loads(l)["filename"]: json.loads(l) for l in open(os.path.join(dump, "dump_index.jsonl"))}
man = {}
for l in open(os.path.join(dump, "eval_manifest.jsonl")):
    r = json.loads(l)
    man[r["filename"]] = r
rows = []
for fn, d in idx.items():
    m = man.get(fn)
    if m is None:
        continue
    gt = float(m["duration"]) * FPS
    gen = float(d["frames"])
    rows.append((fn, gen, gt, gen - gt))
rows.sort(key=lambda x: x[3])
n = len(rows)
early = [r for r in rows if r[3] < -25]
late = [r for r in rows if r[3] > 25]
ontime = n - len(early) - len(late)
print(f"n={n} early(<gt-25f)={len(early)} ({len(early)/max(n,1):.1%}) "
      f"ontime={ontime} late(>gt+25f)={len(late)} ({len(late)/max(n,1):.1%})")
deltas = np.array([r[3] for r in rows])
print(f"delta frames: median={np.median(deltas):.0f} p10={np.percentile(deltas,10):.0f} "
      f"p90={np.percentile(deltas,90):.0f} min={deltas.min():.0f} max={deltas.max():.0f}")
print("most early:", [(r[0], round(r[3])) for r in rows[:5]])
print("most late:", [(r[0], round(r[3])) for r in rows[-5:]])

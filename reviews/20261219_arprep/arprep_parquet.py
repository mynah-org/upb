#!/usr/bin/env python3
"""Parquet path-column check on dgx (read-only): schema columns + path-set vs manifest filenames.

Reads ONLY the `path` column (no audio bytes, no client_id values printed).
Compares present shards (validation 0-7, test 1-7 in raw/cv17_ar) against pool filenames.
"""
import json, collections
from pathlib import Path

ROOT = Path.home() / "disk/ft-audio/ar_donor_20261204"
RAW = ROOT / "raw/cv17_ar"

import pyarrow.parquet as pq

def shard_paths(p):
    t = pq.read_table(p, columns=["path"])
    vals = t.column("path").to_pylist()
    stems = set()
    for v in vals:
        if v:
            stems.add(Path(v).stem)
    return len(vals), stems, vals[:2]

pool_names = set()
with open(ROOT / "manifests/pool_cv_before.jsonl", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            pool_names.add(json.loads(line)["filename"])

out = dict(pool_rows_distinct=len(pool_names), shards={})
all_stems = set()
for p in sorted(RAW.glob("*.parquet")):
    n, stems, ex = shard_paths(p)
    all_stems |= stems
    out["shards"][p.name] = dict(rows=n, distinct_path_stems=len(stems),
                                 in_pool=len(stems & pool_names),
                                 examples=ex)
    print("done", p.name, n, flush=True)
out["present_shard_stems_total_distinct"] = len(all_stems)
out["present_stems_in_pool"] = len(all_stems & pool_names)
cols = pq.read_schema(RAW / "validation-00000-of-00008.parquet")
out["validation_shard_columns"] = [f.name for f in cols]
print(json.dumps(out, ensure_ascii=False, indent=1))

#!/usr/bin/env python3
"""Post-hoc speaker-capped subsamples of the arflr2 primary tier (local, read-only input).

Input: reviews/20261218_arflr2/items.jsonl (per-item edits/ref_len/per_utt/speaker).
Subsample = first K items per speaker in file (manifest) order. Descriptive only:
no CIs, no gate claim. Prints JSON.
"""
import json, collections, sys
from pathlib import Path

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reviews/20261218_arflr2/items.jsonl")
items = [json.loads(l) for l in open(src, encoding="utf-8")]
prim = [r for r in items if r.get("vowels") == "written"]

def agg(rows):
    e = sum(r["edits"] for r in rows); n = sum(r["ref_len"] for r in rows)
    return dict(pooled=round(e / n, 4) if n else None,
                mean_utt=round(sum(r["per_utt"] for r in rows) / len(rows), 4) if rows else None,
                n=len(rows), speakers=len(set(r["speaker"] for r in rows)))

out = dict(source=str(src), primary_full=agg(prim), caps={})
for cap in [2, 3, 4, 6, 8]:
    cnt = collections.Counter(); sub = []
    for r in prim:
        if cnt[r["speaker"]] < cap:
            sub.append(r); cnt[r["speaker"]] += 1
    out["caps"][str(cap)] = agg(sub)
byspk = collections.defaultdict(list)
for r in prim:
    byspk[r["speaker"]].append(r["per_utt"])
out["speaker_equal_mean_per"] = round(
    sum(sum(v) / len(v) for v in byspk.values()) / len(byspk), 4)
print(json.dumps(out, indent=1))

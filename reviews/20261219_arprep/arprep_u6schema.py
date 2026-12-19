#!/usr/bin/env python3
"""U6 artifact schema inspection on dgx (read-only). Prints keys/counts only, no row dumps."""
import json, collections
from pathlib import Path

BASE = Path.home() / "fable-upb-staging/regression/ar_donor/u6"

def inspect_tokens(p):
    keys = collections.Counter()
    n = 0
    spk_vals = collections.Counter()
    pair_vals = collections.Counter()
    score_keys = set()
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            for k in r:
                keys[k] += 1
                lk = k.lower()
                if any(s in lk for s in ("score", "prob", "poster", "logit", "margin")):
                    score_keys.add(k)
            for cand in ("speaker", "spk", "speaker_id"):
                if cand in r:
                    spk_vals[str(r[cand])] += 1
                    break
            for cand in ("pair", "contrast", "cell"):
                if cand in r:
                    pair_vals[f"{cand}={r[cand]}"] += 1
                    break
    return dict(path=str(p), rows=n, keys=dict(keys.most_common()),
                score_like_keys=sorted(score_keys),
                distinct_speakers=len(spk_vals),
                pair_key_values=dict(pair_vals.most_common(20)))

out = {}
for sub in ["prereg/tokens.jsonl", "exploratory/tokens.jsonl"]:
    out[sub] = inspect_tokens(BASE / sub)
    print("done", sub, flush=True)

for sub in ["prereg/summary.json", "exploratory/summary.json",
            "prereg_cells.json", "exploratory_cells.json"]:
    p = BASE / sub
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict):
        out[sub] = dict(top_keys=sorted(d.keys()))
    elif isinstance(d, list):
        out[sub] = dict(type="list", len=len(d),
                        first_type=type(d[0]).__name__ if d else None)
    print("done", sub, flush=True)

prs = BASE / "prereg_set.jsonl"
if prs.exists():
    n = sum(1 for _ in open(prs, encoding="utf-8"))
    out["prereg_set.jsonl"] = dict(rows=n)
print(json.dumps(out, ensure_ascii=False, indent=1))

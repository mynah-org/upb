#!/usr/bin/env python3
"""Track C route-A precheck (Neon #17): strict 1-to-1 token alignment
of host/mod minimal pairs under the model's SentencePiece tokenizer.

Run on a worker with the pocket venv python:
  python precheck_route_a.py PANEL_ITEMS.jsonl TOKENIZER.json OUT.json
PANEL rows carry filename ...__base / ...__replace* and ipa.
For each pair: equal token length? diff = single contiguous span?
index invariance outside span? Output per-pair verdict + counts.
Fail-closed: refuses to guess (missing partner = recorded failure,
not silent skip).
"""
import json
import sys
from collections import Counter

import tokenizers

panel_path, tok_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
tok = tokenizers.Tokenizer.from_file(tok_path)
rows = [json.loads(l) for l in open(panel_path)]

def pair_key(fn):
    for suf in ("__replace_nasal", "__replace", "__base"):
        if fn.endswith(suf):
            return fn[: -len(suf)], suf
    return fn, ""

pairs = {}
for r in rows:
    k, suf = pair_key(r["filename"])
    pairs.setdefault(k, {})[suf] = r

results = []
counts = Counter()
for k in sorted(pairs):
    sides = pairs[k]
    entry = {"pair": k}
    if "__base" not in sides or not any(s.startswith("__replace") for s in sides):
        entry["verdict"] = "MISSING_PARTNER"
        counts["MISSING_PARTNER"] += 1
        results.append(entry)
        continue
    mod_suf = [s for s in sides if s.startswith("__replace")][0]
    a = tok.encode(sides["__base"]["ipa"]).ids
    b = tok.encode(sides[mod_suf]["ipa"]).ids
    entry["len_host"], entry["len_mod"] = len(a), len(b)
    # common prefix/suffix structure (insertion-type pairs have
    # unequal lengths but a unique insertion point)
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a) - p, len(b) - p) and a[len(a) - 1 - s] == b[len(b) - 1 - s]:
        s += 1
    mid_a, mid_b = len(a) - p - s, len(b) - p - s
    entry.update({"common_prefix": p, "common_suffix": s,
                  "mid_host": mid_a, "mid_mod": mid_b})
    if mid_a == 0 and mid_b == 0:
        entry["verdict"] = "IDENTICAL"
    elif mid_a == 0:
        entry["verdict"] = f"INSERTION_{mid_b}TOK"
    elif mid_b == 0:
        entry["verdict"] = f"DELETION_{mid_a}TOK"
    elif len(a) == len(b):
        entry["verdict"] = "SUBSTITUTION_SPAN"
    else:
        entry["verdict"] = "COMPLEX_DIFF"
    counts[entry["verdict"]] += 1
    results.append(entry)

summary = {
    "panel": panel_path,
    "tokenizer": tok_path,
    "n_pairs": len(pairs),
    "counts": dict(counts),
    "pairs": results,
}
json.dump(summary, open(out_path, "w"), indent=1, ensure_ascii=False)
print(json.dumps({"n_pairs": len(pairs), "counts": dict(counts)}, indent=1))

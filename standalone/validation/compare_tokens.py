#!/usr/bin/env python3
"""Compare the per-token probe export of a new scoring with a previous one, for the files the new one holds.
usage: compare_tokens.py NEW_TOKENS.jsonl OLD_TOKENS.jsonl OUT.json
For every generated (non-reference) token record of the new export: the same file must hold, in the same order, a
token of the same symbol with the same status and the same pair scores (difference at most 1e-6). COMPLETE only if
every token matches and at least one was compared."""
import json
import sys


def toks(path, only=None):
    o = {}
    for line in open(path, encoding="utf-8"):
        t = json.loads(line)
        if t.get("rec") != "token" or t.get("role") == "reference":
            continue
        if only is not None and t["filename"] not in only:
            continue
        o.setdefault(t["filename"], []).append((t.get("sym"), t.get("status"), t.get("scores") or {}))
    return o


def main(a):
    new = toks(a[0]); old = toks(a[1], set(new))
    n = bad = 0; worst = 0.0; ex = []
    for fn, rows in new.items():
        other = old.get(fn, [])
        if len(other) != len(rows):
            bad += len(rows); ex.append(f"{fn}: {len(rows)} tokens against {len(other)}"); continue
        for (s1, st1, sc1), (s2, st2, sc2) in zip(rows, other):
            n += 1
            d = max([abs(sc1[k] - sc2[k]) for k in sc1 if k in sc2] or [0.0])
            worst = max(worst, d)
            if s1 != s2 or st1 != st2 or sc1.keys() != sc2.keys() or d > 1e-6:
                bad += 1; ex.append(f"{fn}: {s1}/{st1} against {s2}/{st2}, difference {d}")
    rep = {"status": "COMPLETE" if n and not bad else "FAILED", "files": len(new), "tokens_compared": n, "tokens_different": bad, "largest_score_difference": worst, "examples": ex[:5]}
    json.dump(rep, open(a[2], "w"), indent=1); print(json.dumps(rep))
    return 0 if rep["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

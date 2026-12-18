#!/usr/bin/env python3
"""Compare two pt_nasal_export-schema extracts token-by-token (pure).

Key: (filename, j). Compares status, sym, max_post (exact dict equality after
the exporter's own rounding), window and centre_frame when present.
usage: compare_extract.py OLD.jsonl NEW.jsonl OUT.json
Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def load(path):
    d = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            d[(str(r.get("filename")), int(r.get("j")))] = r
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    old, new = load(a.old), load(a.new)
    diffs = collections.Counter()
    examples = []
    for k in sorted(set(old) | set(new)):
        if k not in old:
            diffs["only_in_new"] += 1
            continue
        if k not in new:
            diffs["only_in_old"] += 1
            continue
        o, n = old[k], new[k]
        bad = []
        for f in ("status", "sym"):
            if o.get(f) != n.get(f):
                bad.append(f)
        if o.get("max_post") != n.get("max_post"):
            bad.append("max_post")
        if o.get("window") != n.get("window"):
            bad.append("window")
        if o.get("centre_frame") != n.get("centre_frame"):
            bad.append("centre_frame")
        if bad:
            diffs["+".join(bad)] += 1
            if len(examples) < 5:
                examples.append({"key": list(k), "fields": bad,
                                 "old_max_post": o.get("max_post"), "new_max_post": n.get("max_post")})
        else:
            diffs["identical"] += 1
    res = {"schema": "ptnasal-extract-compare/1", "old": a.old, "new": a.new,
           "n_old": len(old), "n_new": len(new), "diffs": dict(sorted(diffs.items())),
           "examples": examples}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

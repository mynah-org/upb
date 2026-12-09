#!/usr/bin/env python3
"""The NEW arm's validation file: the OLD arm's balanced validation rows (same order), each replaced by the
relabelled row of the same audio path from the relabelled full validation manifest (CPU, pure apart from files).

    mk_valid_twin.py OLD_ARM_VALID.jsonl RELABELLED_FULL_VALID.jsonl OUT.jsonl
"""
import json
import sys

old, full, out = sys.argv[1:4]
by = {}
for line in open(full, encoding="utf-8"):
    r = json.loads(line)
    by.setdefault(r["path"], line)
n = 0
with open(out, "x", encoding="utf-8") as fo:
    for line in open(old, encoding="utf-8"):
        p = json.loads(line)["path"]
        if p not in by:
            sys.exit(f"MK_VALID_FAIL: {p} not in {full}")
        fo.write(by[p]); n += 1
print("MK_VALID rows", n, "out", out, flush=True)

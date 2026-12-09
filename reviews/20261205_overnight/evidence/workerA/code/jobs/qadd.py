#!/usr/bin/env python3
"""Append entries to a persistent queue (atomic replace, refuses duplicate ids). usage: qadd.py QUEUE.json < entries.json"""
import json, os, sys, time
path = sys.argv[1]; new = json.load(sys.stdin)
for attempt in range(3):
    q = json.load(open(path)); ids = {x["id"] for x in q}
    dup = [e["id"] for e in new if e["id"] in ids]
    if dup: sys.exit(f"duplicate ids {dup}")
    before = json.dumps(q, sort_keys=True)
    time.sleep(0.2)
    if json.dumps(json.load(open(path)), sort_keys=True) != before: continue  # worker wrote meanwhile; retry
    tmp = path + ".fable.tmp"
    open(tmp, "w").write(json.dumps(q + new, ensure_ascii=False, indent=2) + "\n"); os.replace(tmp, path)
    print("added", [e["id"] for e in new], "queue length", len(q) + len(new)); break
else: sys.exit("queue kept changing")

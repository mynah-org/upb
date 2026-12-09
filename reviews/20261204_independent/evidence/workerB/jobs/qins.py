#!/usr/bin/env python3
"""Insert entries before the first PENDING entry of a queue (atomic, refuses duplicate ids). usage: qins.py QUEUE.json < entries.json"""
import json, os, sys, time
path = sys.argv[1]; new = json.load(sys.stdin)
for attempt in range(3):
    q = json.load(open(path)); ids = {x["id"] for x in q}
    dup = [e["id"] for e in new if e["id"] in ids]
    if dup: sys.exit(f"duplicate ids {dup}")
    before = json.dumps(q, sort_keys=True)
    i = next((n for n, e in enumerate(q) if e["status"] == "PENDING" and e["id"].startswith(sys.argv[2] if len(sys.argv) > 2 else "")), len(q))
    q[i:i] = new
    time.sleep(0.2)
    if json.dumps(json.load(open(path)), sort_keys=True) != before: continue
    tmp = path + ".fable.tmp"
    open(tmp, "w").write(json.dumps(q, ensure_ascii=False, indent=2) + "\n"); os.replace(tmp, path)
    print("inserted", [e["id"] for e in new], "at", i); break
else: sys.exit("queue kept changing")

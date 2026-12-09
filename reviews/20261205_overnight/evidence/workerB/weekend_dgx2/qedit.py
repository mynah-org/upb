#!/usr/bin/env python3
"""Atomic edits of the DGX2 persistent queue (tmp + os.replace). Re-reads the queue immediately before writing.
usage: qedit.py QUEUE hold ID[,ID..] REASON | append ENTRIES.json [--after ID] | set ID KEY JSONVALUE"""
import json, os, sys, tempfile, datetime
q_path = sys.argv[1]; op = sys.argv[2]
def load():
    return json.load(open(q_path))
def save(q):
    d = os.path.dirname(q_path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".qedit_", suffix=".json")
    with os.fdopen(fd, "w") as f: json.dump(q, f, indent=2, ensure_ascii=False); f.write("\n")
    os.replace(tmp, q_path)
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
q = load(); ids = [e["id"] for e in q]
if op == "hold":
    want = sys.argv[3].split(","); reason = sys.argv[4]
    for e in q:
        if e["id"] in want:
            if e.get("status") != "PENDING": print("SKIP not pending", e["id"], e.get("status")); continue
            e["status"] = "HELD"; e["held_reason"] = reason; e["held_at"] = now; print("HELD", e["id"])
elif op == "append":
    new = json.load(open(sys.argv[3]))
    for n in new:
        assert n["id"] not in ids, "duplicate id " + n["id"]
        q.append(n); ids.append(n["id"]); print("APPENDED", n["id"])
elif op == "set":
    e = next(x for x in q if x["id"] == sys.argv[3]); e[sys.argv[4]] = json.loads(sys.argv[5]); print("SET", sys.argv[3], sys.argv[4])
else: sys.exit("bad op")
save(q)

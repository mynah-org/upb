"""Append queue entries atomically (tmp + os.replace). usage: python3 qappend.py QUEUE.json ENTRIES.json
Handles a list or a dict with "entries". Refuses duplicate ids; never edits other entries; keeps a backup copy."""
import json, os, shutil, sys, time

qp, ep = sys.argv[1], sys.argv[2]
raw = open(qp).read()
d = json.loads(raw)
lst = d["entries"] if isinstance(d, dict) else d
new = json.load(open(ep))
ids = {e["id"] for e in lst}
for e in new:
    assert e["id"] not in ids, f"duplicate id {e['id']}"
    for k in ("id", "status", "command", "depends", "allow_dependency_status", "timeout_s", "result_file", "pass_statuses", "fail_statuses", "package", "hypothesis"):
        assert k in e, (e["id"], k)
    assert e["status"] == "PENDING"
    for dep in e["depends"]:
        assert dep in ids or dep in {x["id"] for x in new}, f"unknown dependency {dep}"
    ids.add(e["id"])
bak = os.path.join(os.path.dirname(qp), f".{os.path.basename(qp)}.before_append_{time.strftime('%Y%m%dT%H%M%S')}")
shutil.copy2(qp, bak)
# re-read right before writing to minimise the race window with the runner
d = json.load(open(qp))
lst = d["entries"] if isinstance(d, dict) else d
n0 = len(lst)
lst.extend(new)
tmp = qp + ".tmp_append"
with open(tmp, "w") as f:
    json.dump(d, f, indent=1, ensure_ascii=False)
    f.flush(); os.fsync(f.fileno())
os.replace(tmp, qp)
chk = json.load(open(qp))
chk = chk["entries"] if isinstance(chk, dict) else chk
print("appended", [e["id"] for e in new], "entries", n0, "->", len(chk), "backup", bak)

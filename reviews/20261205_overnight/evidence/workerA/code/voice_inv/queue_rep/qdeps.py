"""Change the depends of ONE own PENDING entry atomically. usage: qdeps.py QUEUE.json ID DEP1[,DEP2]"""
import json, os, shutil, sys, time
qp, i, deps = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
shutil.copy2(qp, os.path.join(os.path.dirname(qp), f".{os.path.basename(qp)}.before_deps_{time.strftime('%Y%m%dT%H%M%S')}"))
d = json.load(open(qp)); lst = d["entries"] if isinstance(d, dict) else d
x = [e for e in lst if e["id"] == i]; assert len(x) == 1 and x[0]["status"] == "PENDING", x
ids = {e["id"] for e in lst}; assert all(dp in ids for dp in deps), deps
x[0]["depends"] = deps
tmp = qp + ".tmp_deps"; json.dump(d, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, qp)
print("depends", i, "->", deps)

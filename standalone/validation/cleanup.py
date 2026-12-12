#!/usr/bin/env python3
"""Bounded retention for a validation or smoke directory: remove its weight files (their names, sizes and — where an
index file sits beside them — recorded hashes are written first), keep every log, result and configuration.
usage: cleanup.py DIR OUT.json     (DIR must be under the standalone runtime root; only *.pt / *.safetensors inside it)"""
import json
import os
import sys


def main(a):
    d, out = os.path.realpath(a[0]), a[1]
    rt = os.path.realpath(os.environ["UPB_RUNTIME"])
    if not d.startswith(rt + os.sep) or d.count(os.sep) < rt.count(os.sep) + 2:
        raise SystemExit("refused: not a run directory under the standalone runtime root")
    rows = []
    for sub, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(sub, x))]
        for f in sorted(files):
            p = os.path.join(sub, f)
            if f.endswith((".pt", ".safetensors")) and not os.path.islink(p) and os.lstat(p).st_nlink == 1:
                idx = p[:-3] + ".json"
                rows.append({"path": p, "bytes": os.path.getsize(p), "index": json.load(open(idx)) if p.endswith(".pt") and os.path.exists(idx) else None})
    json.dump({"status": "COMPLETE", "removed": rows, "bytes": sum(r["bytes"] for r in rows)}, open(out, "w"), indent=1)
    for r in rows:
        os.unlink(r["path"])
    print(json.dumps({"removed": len(rows), "gib": round(sum(r["bytes"] for r in rows) / 2**30, 1)}))


if __name__ == "__main__":
    main(sys.argv[1:])

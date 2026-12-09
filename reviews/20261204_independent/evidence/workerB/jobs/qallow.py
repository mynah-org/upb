#!/usr/bin/env python3
"""Let every PENDING P5/R1/R3 entry run whatever the outcome of its dependencies (a failed job must not stall the night)."""
import json, os, sys, time
path = sys.argv[1]; allow = ["PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE"]
for _ in range(3):
    q = json.load(open(path)); before = json.dumps(q, sort_keys=True); n = 0
    for x in q:
        if x.get("status") == "PENDING" and x["id"].startswith(("P5", "R1", "R3")):
            x["allow_dependency_status"] = allow; n += 1
    time.sleep(0.2)
    if json.dumps(json.load(open(path)), sort_keys=True) != before: continue
    tmp = path + ".fable.tmp"; open(tmp, "w").write(json.dumps(q, ensure_ascii=False, indent=2) + "\n"); os.replace(tmp, path)
    print("patched", n); break

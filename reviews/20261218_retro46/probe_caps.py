#!/usr/bin/env python3
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
items = d.get("items") or []
print("valid_languages:", d.get("valid_languages"))
if items:
    print("item0 keys:", sorted(items[0].keys()))
    print("item0:", {k: items[0][k] for k in sorted(items[0]) if not isinstance(items[0][k], (list, dict))})
bcl = d.get("by_condition_language") or {}
print("by_condition_language type:", type(bcl).__name__)
s = json.dumps(bcl)[:1500]
print(s)
# generic: find keys containing 'cap' anywhere in first levels
def find(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if "cap" in k.lower():
                print("CAPKEY", path + "/" + k, "=", str(v)[:200])
            find(v, path + "/" + k)
    elif isinstance(o, list) and o:
        find(o[0], path + "[0]")
find(d)

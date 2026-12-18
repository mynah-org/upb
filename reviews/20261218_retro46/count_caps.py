#!/usr/bin/env python3
import json, sys
for p in sys.argv[1:]:
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        print(p, "UNREADABLE", e); continue
    valid = d.get("valid_languages") or {}
    items = d.get("items") or []
    caps_valid = sum(1 for i in items if i.get("hit_max_frames") and valid.get(i.get("language")))
    caps_all = sum(1 for i in items if i.get("hit_max_frames"))
    per_lang = {}
    for i in items:
        if i.get("hit_max_frames"):
            per_lang[i.get("language")] = per_lang.get(i.get("language"), 0) + 1
    print(f"{p}\n  items={len(items)} caps_valid_only={caps_valid} caps_all={caps_all} per_lang={per_lang}")

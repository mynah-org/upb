#!/usr/bin/env python3
"""Mean real-speech PER per language from a ZS1 recognition.json (CPU, no audio).
Usage: cpu.sh - PATH...  (each recognition.json for ZS1H-EMA / FLAT arms)
Reads the 'reference'/'real' per-item error fields if present; prints keys of
the first item and per-language means for the fields found.
"""
import json, sys, collections

for path in sys.argv[1:]:
    d = json.load(open(path, encoding="utf-8"))
    items = d.get("items") or d.get("records") or []
    if not items and isinstance(d, dict):
        # find first list value
        for v in d.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                items = v; break
    print(path, "topkeys:", list(d.keys())[:12], "n_items:", len(items))
    if items:
        print(" item keys:", sorted(items[0].keys()))
    # try common field names for per-item real/reference PER
    for field in ("real_per", "reference_per", "per_real", "error_rate_real"):
        if items and field in items[0]:
            agg = collections.defaultdict(list)
            for it in items:
                lang = (it.get("filename", "").split("__")[0] or it.get("language", "?"))
                if isinstance(it.get(field), (int, float)):
                    agg[lang].append(it[field])
            print(" field", field, {k: (len(v), round(sum(v)/len(v), 4)) for k, v in sorted(agg.items()) if k in ("de", "es", "fr", "cs", "en", "it")})

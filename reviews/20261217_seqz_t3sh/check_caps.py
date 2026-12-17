#!/usr/bin/env python3
"""Item-level cap check for PV arms (run on dgx via cpu.sh): list hit_max_frames items per language."""
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
arms = {
 "T3SH": "T3SH-S11PV500-EMA/T3SH-S11PV500-EMA_preserve/recognition.json",
 "B3_s11": "B3DONOR25PV500-EMA/B3DONOR25PV500-EMA_preserve/recognition.json",
 "T3C2_s11": "T3C2-S11PV500-EMA/T3C2-S11PV500-EMA_preserve/recognition.json",
 "T3x1_s11": "T3FRAGQ-S11PV500-EMA/T3FRAGQ-S11PV500-EMA_preserve/recognition.json",
 "T3C1_s11": "T3C1-S11PV500-EMA/T3C1-S11PV500-EMA_preserve/recognition.json",
}
out = {}
for arm, rel in arms.items():
    doc = json.loads((root/rel).read_text())
    vl = doc.get("valid_languages") or {}
    # item keys inspection for near-cap items in C2
    caps = {}
    for i in doc["items"]:
        if i.get("hit_max_frames"):
            caps.setdefault(str(i["language"]), []).append(i["filename"])
    out[arm] = {"valid": vl, "caps_by_lang": {k: len(v) for k, v in sorted(caps.items())},
                "caps_valid_only": sum(len(v) for k, v in caps.items() if vl.get(k)),
                "caps_all_lang": sum(len(v) for v in caps.values()),
                "cap_files": caps}
    if arm == "T3C2_s11":
        near = []
        for i in doc["items"]:
            fr = i.get("n_frames") or i.get("frames") or i.get("gen_frames")
            if fr is not None and fr >= 1000:
                near.append({k: i.get(k) for k in ["language", "filename", "seed", "hit_max_frames", "n_frames", "frames", "gen_frames"]})
        out[arm]["items_ge_1000_frames"] = near
print(json.dumps(out, ensure_ascii=False, indent=1))

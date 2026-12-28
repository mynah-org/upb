#!/usr/bin/env python3
import json, statistics
BASE = "/home/gabriele/upb-runtime/exp/nc1"
def load(arm):
    d = json.load(open(f"{BASE}/{arm}/{arm}_preserve/recognition.json"))
    per = {}
    for it in d["items"]:
        if it.get("language") == "ar":
            per[(it["filename"], it.get("seed"))] = it["edits"] / max(1, it["ref_len"])
    agg = d["by_condition_language"]["upb_true_cfg2|ar"]
    return per, agg
parent, p_agg = load("TAMIL1G1AR2-EMA")
for arm in ("TAMIL1G1AR4DONOR-EMA", "TAMIL1G1AR4FS0-EMA"):
    mine, agg = load(arm)
    keys = sorted(set(parent) & set(mine))
    deltas = sorted(mine[k] - parent[k] for k in keys)
    med = statistics.median(deltas)
    print(arm, "aggPER", round(agg["per"], 4), "hitmax", round(agg["hit_max_frames_rate"], 4),
          "valid", agg.get("valid"), "paired_n", len(keys), "median_delta", round(med, 4),
          "agg_delta_vs_parent", round(agg["per"] - p_agg["per"], 4))
print("parent aggPER", round(p_agg["per"], 4))

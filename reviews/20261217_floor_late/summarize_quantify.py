#!/usr/bin/env python3
"""Pure-JSON summariser for quantify_gen.py outputs (night-2 floor/late).

Classes (same definitions as reviews/20261216_night_prosody/REPORT.md #1):
  cap       = hit_max_frames
  late_stop = non-cap & speech_bounds trail_s_est > 5 s
  trail2_5  = non-cap & 2 < trail <= 5 s
  normal    = non-cap & trail <= 2 s
All trail/gap values are pinned STIT speech_bounds energy estimates
(quantify_gen.py glue for internal gaps); quote the instrument with them.
Usage: summarize_quantify.py OUT.json LABEL=quantify.json [LABEL=... ...]
"""
import json, statistics, sys
from pathlib import Path

def median(xs):
    xs = sorted(float(x) for x in xs if x is not None)
    return round(statistics.median(xs), 3) if xs else None

def cls(r):
    if r.get("hit_max_frames"):
        return "cap"
    t = (r.get("sb") or {}).get("trail_s_est") or 0.0
    return "late_stop" if t > 5 else ("trail2_5" if t > 2 else "normal")

out_path = sys.argv[1]
sets = {}
for spec in sys.argv[2:]:
    label, path = spec.split("=", 1)
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = d["rows"]
    classes = {"cap": 0, "late_stop": 0, "trail2_5": 0, "normal": 0}
    by_seed = {}
    for r in rows:
        c = cls(r); classes[c] += 1
        s = by_seed.setdefault(str(r.get("seed")), {"cap":0,"late_stop":0,"trail2_5":0,"normal":0,"n":0})
        s[c] += 1; s["n"] += 1
    sets[label] = {
        "gen_dir": d.get("gen_dir"), "quantify_file": path,
        "n_results_records": len(rows), "errors": d["summary"]["errors"],
        "classes": classes,
        "trail_median_all_s_statistics_median": median([(r.get("sb") or {}).get("trail_s_est") for r in rows]),
        "trail_median_all_s": d["summary"]["overall"]["gen_trail_s_est"],
        "trail_median_noncap_statistics_s": median([(r.get("sb") or {}).get("trail_s_est") for r in rows if not r.get("hit_max_frames")]),
        "max_gap_median_s": d["summary"]["overall"]["gen_max_gap_s"],
        "max_gap_median_statistics_s": median([r.get("max_gap_s") for r in rows]),
        "max_gap_p90_s": (lambda xs: round(sorted(xs)[int(round(0.9*(len(xs)-1)))],3) if xs else None)([r.get("max_gap_s") or 0 for r in rows]),
        "gaps_ge_0.30_per_item_mean": round(sum(r.get("gap_ge_0.30",0) for r in rows)/len(rows), 3) if rows else None,
        "trail_gt5_incl_caps": d["summary"]["overall"]["trail_gt_5s"],
        "trail_gt2_incl_caps": d["summary"]["overall"]["trail_gt_2s"],
        "paired_effective_ratio_gen_over_ref": d["summary"]["paired_effective_ratio_gen_over_ref"],
        "effective_median_s": d["summary"]["overall"]["gen_effective_s_est"],
        "by_generation_seed": by_seed,
        "languages": sorted({r.get("language") for r in rows}),
        "speech_bounds_evaluator": d.get("stit_speech_bounds_evaluator"),
    }
Path(out_path).write_text(json.dumps({"instrument": "stit.speech_bounds (pinned 8b9631f) via quantify_gen.py unchanged sha d586e86744e046af2f504a6b1534146c3ba8ea0bc91871876f9241641af42865",
                                      "class_definitions": "cap=hit_max_frames; late_stop=non-cap trail>5s; trail2_5=non-cap 2<trail<=5s; normal=non-cap trail<=2s (speech_bounds trail_s_est)",
                                      "sets": sets}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
for label, s in sets.items():
    c = s["classes"]
    print(f"{label:22} n={s['n_results_records']:3} err={s['errors']} cap={c['cap']:2} late={c['late_stop']:2} t2-5={c['trail2_5']:3} norm={c['normal']:3} trail_med={s['trail_median_all_s']['median']} maxgap_med={s['max_gap_median_s']['median']} gaps>=0.3/item={s['gaps_ge_0.30_per_item_mean']}")

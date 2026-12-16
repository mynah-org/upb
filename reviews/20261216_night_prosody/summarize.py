#!/usr/bin/env python3
"""Summarize fetched quantify_gen + eos_thresholds outputs (pure JSON, dev machine).

Usage: python3 summarize.py OUT.json   (run in this directory)
All trail/gap/effective numbers are stit.speech_bounds energy estimates
(pinned 8b9631f, from quantify_gen.py); PER medians come from the preserve
recognition.json joined by quantify_gen when present beside each gen set.
Classes: cap = hit_max_frames; late_stop = non-cap & trail_s_est > 5 s;
trail2_5 = non-cap & 2 < trail <= 5 s; normal = non-cap & trail <= 2 s.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = {
    "W2 (R0G0-W2-EMA, ckpt8000)": "w2_pv.json",
    "CTRL@2k (B1CTRL11PV2000-EMA, ckpt2000)": "ctrl2k_pv.json",
    "B3@500 (B3DONOR25PV500-EMA, ckpt500)": "b3_500_pv.json",
    "ANCHORXL2K@500 (s11/s29 gen, ckpt500)": "xl2k_pv500.json",
    "ANCHORXL2K@500 seed23 gen (R1PV500, ckpt500)": "xl2k_s23_pv500.json",
}
THR = {
    "W2 (R0G0-W2-EMA, ckpt8000)": "w2_pv_thr.json",
    "CTRL@2k (B1CTRL11PV2000-EMA, ckpt2000)": "ctrl2k_pv.json".replace("_pv.json", "_pv_thr.json"),
    "B3@500 (B3DONOR25PV500-EMA, ckpt500)": "b3_500_pv_thr.json",
    "ANCHORXL2K@500 (s11/s29 gen, ckpt500)": "xl2k_pv500_thr.json",
    "ANCHORXL2K@500 seed23 gen (R1PV500, ckpt500)": "xl2k_s23_pv500_thr.json",
}


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def cls_of(r):
    if r.get("hit_max_frames"):
        return "cap"
    t = (r.get("sb") or {}).get("trail_s_est")
    if t is not None and t > 5:
        return "late_stop"
    if t is not None and t > 2:
        return "trail2_5"
    return "normal"


def block(rows):
    per = {}
    for c in ("cap", "late_stop", "trail2_5", "normal"):
        sel = [r for r in rows if cls_of(r) == c]
        per_vals = [(r.get("recognition") or {}).get("per") for r in sel]
        per[c] = {"n": len(sel),
                  "per_median": med(per_vals),
                  "per_n": sum(v is not None for v in per_vals),
                  "trail_median": med([(r.get("sb") or {}).get("trail_s_est") for r in sel]),
                  "eff_median": med([(r.get("sb") or {}).get("effective_speech_s_est") for r in sel])}
    ratios = []
    for r in rows:
        g, rf = r.get("sb") or {}, r.get("ref_sb") or {}
        if g.get("effective_speech_s_est") and rf.get("effective_speech_s_est"):
            ratios.append(round(g["effective_speech_s_est"] / rf["effective_speech_s_est"], 3))
    langs_late = Counter(r["language"] for r in rows if cls_of(r) == "late_stop")
    langs_cap = Counter(r["language"] for r in rows if cls_of(r) == "cap")
    return {
        "n": len(rows),
        "seeds": dict(sorted(Counter(str(r.get("seed")) for r in rows).items())),
        "classes": per,
        "trail_median_all": med([(r.get("sb") or {}).get("trail_s_est") for r in rows]),
        "max_gap_median": med([r.get("max_gap_s") for r in rows]),
        "gaps_ge_0.30_per_item_mean": (round(statistics.fmean([r.get("gap_ge_0.30", 0) for r in rows]), 3)
                                       if rows else None),
        "gaps_ge_0.30_total": sum(r.get("gap_ge_0.30", 0) for r in rows),
        "paired_eff_ratio_median": med(ratios),
        "paired_eff_ratio_n": len(ratios),
        "late_stop_by_language": dict(langs_late),
        "cap_by_language": dict(langs_cap),
    }


def main():
    out = {}
    for label, fn in SETS.items():
        q = json.loads((HERE / fn).read_text(encoding="utf-8"))
        rows = q.get("rows") or []
        entry = {"quantify_file": fn, "gen_dir": q.get("gen_dir"),
                 "results_meta": q.get("results_meta"),
                 "summary_instrument": q.get("stit_speech_bounds_evaluator"),
                 "overall": block(rows), "by_seed": {}}
        for seed in sorted({str(r.get("seed")) for r in rows}):
            entry["by_seed"][seed] = block([r for r in rows if str(r.get("seed")) == seed])
        # PER by class from the unchanged recog_join.py output (edits/ref_len)
        recog_fn = {"w2_pv.json": "w2_pv_recog.json", "ctrl2k_pv.json": "ctrl2k_pv_recog.json",
                    "b3_500_pv.json": "b3_500_pv_recog.json", "xl2k_pv500.json": "xl2k_pv500_recog.json",
                    "xl2k_s23_pv500.json": "xl2k_s23_pv500_recog.json"}[fn]
        if (HERE / recog_fn).is_file():
            entry["per_by_class_from_recog_join"] = json.loads(
                (HERE / recog_fn).read_text(encoding="utf-8")).get("classes")
        thr_fn = THR[label]
        if (HERE / thr_fn).is_file():
            t = json.loads((HERE / thr_fn).read_text(encoding="utf-8"))
            entry["thresholds_file"] = thr_fn
            entry["threshold_summary_by_class"] = t.get("summary_by_class")
            # per-seed verdicts for cap+late_stop rows
            vs = {}
            for r in t.get("rows") or []:
                if r["class"] in ("cap", "late_stop"):
                    key = f"{r['class']}/seed{r['seed']}"
                    vs.setdefault(key, Counter())[r.get("verdict", "no_trace")] += 1
            entry["threshold_verdicts_cap_late_by_seed"] = {k: dict(v) for k, v in sorted(vs.items())}
            # normal-class threshold shift: how much earlier -4/-6 would stop normals
            normals = [r for r in t.get("rows") or [] if r["class"] == "normal"]
            def delta_med(rows_, thr_):
                return med([(r.get("thresholds") or {}).get(thr_, {}).get("delta_vs_energy_end_s")
                            for r in rows_])
            entry["normal_threshold_shift"] = {
                "n": len(normals),
                "delta_median_-1": delta_med(normals, "-1.0"),
                "delta_median_-2": delta_med(normals, "-2.0"),
                "delta_median_-4": delta_med(normals, "-4.0"),
                "delta_median_-6": delta_med(normals, "-6.0"),
                "frac_cross_-6_before_energy_end": (
                    round(sum(1 for r in normals
                              if ((r.get("thresholds") or {}).get("-6.0", {}).get("delta_vs_energy_end_s") or 99) < 0)
                          / max(1, len(normals)), 3)),
                "frac_cross_-4_before_energy_end": (
                    round(sum(1 for r in normals
                              if ((r.get("thresholds") or {}).get("-4.0", {}).get("delta_vs_energy_end_s") or 99) < 0)
                          / max(1, len(normals)), 3)),
            }
            # plateau detail for cap+late
            entry["threshold_rows_cap_late"] = [
                {"filename": r["filename"], "language": r["language"], "seed": r["seed"],
                 "class": r["class"], "verdict": r.get("verdict"),
                 "trail": r.get("trail_s_est_speech_bounds"),
                 "d_-2": (r.get("thresholds") or {}).get("-2.0", {}),
                 "d_-4": (r.get("thresholds") or {}).get("-4.0", {}),
                 "d_-6": (r.get("thresholds") or {}).get("-6.0", {}),
                 "post": r.get("post_energy_end")}
                for r in t.get("rows") or [] if r["class"] in ("cap", "late_stop")]
        out[label] = entry
    # item-level overlap of cap / late_stop (filename, gen-seed) across sets
    for cls_name, pred in (("late_stop", lambda r: cls_of(r) == "late_stop"),
                           ("cap", lambda r: cls_of(r) == "cap")):
        per_set = {}
        for label, fn in SETS.items():
            q = json.loads((HERE / fn).read_text(encoding="utf-8"))
            per_set[label] = {(r["filename"], r["seed"]) for r in q.get("rows") or [] if pred(r)}
        labels = list(per_set)
        pair = {}
        for i, a_lab in enumerate(labels):
            for b_lab in labels[i + 1:]:
                pair[f"{a_lab} ∩ {b_lab}"] = len(per_set[a_lab] & per_set[b_lab])
        from collections import Counter as _C
        membership = _C()
        for s in per_set.values():
            for k in s:
                membership[k] += 1
        out.setdefault("_overlap", {})[cls_name] = {
            "pairwise_intersections": pair,
            "union_n": len(membership),
            "n_in_>=2_sets": sum(1 for v in membership.values() if v >= 2),
            "n_in_all_5_sets": sum(1 for v in membership.values() if v >= 5),
            "keys_in_>=3_sets": sorted([f"{k[0]}|s{k[1]}" for k, v in membership.items() if v >= 3]),
        }
    dest = HERE / "summary.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for label, e in out.items():
        if label.startswith("_"):
            continue
        o = e["overall"]
        print(label, "| seeds", o["seeds"], "| classes",
              {c: v["n"] for c, v in o["classes"].items()},
              "| trail_med", o["trail_median_all"], "| maxgap_med", o["max_gap_median"],
              "| gaps>=.3/item", o["gaps_ge_0.30_per_item_mean"],
              "| paired_ratio", o["paired_eff_ratio_median"],
              "| PER medians", {c: v["per_median"] for c, v in o["classes"].items()},
              "| PER n", {c: v["per_n"] for c, v in o["classes"].items()})


if __name__ == "__main__":
    main()

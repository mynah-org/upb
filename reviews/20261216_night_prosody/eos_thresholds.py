#!/usr/bin/env python3
"""EOS-trace threshold analysis (discriminant #2 of reviews/20261216_prosody_audit/REPORT.md).

Usage:
  python3 eos_thresholds.py --quantify QUANTIFY.json --gen-dir DIR --out OUT.json

Reads DIR/eos_traces.jsonl (per-item guided EOS logits saved at generation) and
a quantify_gen.py output (speech_bounds energy estimates per row). No audio is
read; no STIT module is used. "Energy speech end" is the speech_bounds
estimate from the quantify run (stit.speech_bounds, pinned 8b9631f) -- a proxy,
NOT a verified speech end, so no eos_margin verdict is claimed.

For each row and each threshold T in {-1,-2,-4,-6} (stop rule: first frame
with logit > T; the serving rule is T=-1.0), computes the would-be stop frame
and its offset vs the energy speech end (frame = 0.08 s, as in quantify_gen.py).
Offset bins (predefined, applied mechanically):
  early   cross_s <  end - 0.5 s   (lowering the threshold would cut speech)
  timely  end - 0.5 s <= cross_s <= end + 1.0 s
  late    cross_s >  end + 1.0 s
  never   no frame above T in the saved trace

Item classes (speech_bounds trail, quoted with the instrument):
  cap       hit_max_frames
  late_stop not cap and trail_s_est > 5 s
  trail2_5  not cap and 2 s < trail_s_est <= 5 s
  normal    not cap and trail_s_est <= 2 s
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

FRAME_S = 0.08  # as in quantify_gen.py (cross * 0.08)
THRESHOLDS = [-1.0, -2.0, -4.0, -6.0]
EARLY_S = 0.5   # cross more than this before the energy end = early
TIMELY_S = 1.0  # cross within this after the energy end = timely


def quantiles(xs):
    xs = sorted(float(x) for x in xs if x is not None)
    if not xs:
        return None

    def q(p):
        return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]

    return {"n": len(xs), "median": round(q(0.5), 3), "p90": round(q(0.9), 3),
            "max": round(xs[-1], 3), "mean": round(statistics.fmean(xs), 3)}


def bin_offset(cross_s, end_s):
    if cross_s is None:
        return "never"
    if end_s is None:
        return "no_energy_end"
    d = cross_s - end_s
    if d < -EARLY_S:
        return "early"
    if d <= TIMELY_S:
        return "timely"
    return "late"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantify", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    q = json.loads(Path(a.quantify).read_text(encoding="utf-8"))
    gen = Path(a.gen_dir)
    traces = {}
    for line in (gen / "eos_traces.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            traces[(t["filename"], t["seed"])] = t.get("eos") or []

    rows = []
    for rec in q.get("rows") or []:
        sb = rec.get("sb") or {}
        trail = sb.get("trail_s_est")
        end = sb.get("speech_end_s_est")
        cap = bool(rec.get("hit_max_frames"))
        if cap:
            cls = "cap"
        elif trail is not None and trail > 5:
            cls = "late_stop"
        elif trail is not None and trail > 2:
            cls = "trail2_5"
        else:
            cls = "normal"
        tr = traces.get((rec.get("filename"), rec.get("seed")))
        row = {"filename": rec.get("filename"), "language": rec.get("language"),
               "seed": rec.get("seed"), "class": cls, "hit_max_frames": cap,
               "frames_record": rec.get("frames"),
               "trail_s_est_speech_bounds": trail,
               "speech_end_s_est_speech_bounds": end,
               "effective_speech_s_est_speech_bounds": sb.get("effective_speech_s_est"),
               "total_s_speech_bounds": sb.get("total_s"),
               "has_trace": tr is not None}
        if tr is None:
            row["thresholds"] = {}
            rows.append(row)
            continue
        per_thr = {}
        for thr in THRESHOLDS:
            cross = next((i for i, v in enumerate(tr) if v > thr), None)
            cross_s = round(cross * FRAME_S, 3) if cross is not None else None
            per_thr[str(thr)] = {
                "first_cross_frame": cross,
                "first_cross_s": cross_s,
                "delta_vs_energy_end_s": (round(cross_s - end, 3)
                                           if cross_s is not None and end is not None else None),
                "bin": bin_offset(cross_s, end),
            }
        row["thresholds"] = per_thr
        row["n_logits"] = len(tr)
        # post-energy-end plateau stats (diagnostic vs the energy end, not eos_margin)
        if end is not None:
            end_frame = end / FRAME_S
            post = [v for i, v in enumerate(tr) if i > end_frame]
            post_excl_last = post[:-1] if (post and not cap) else post
            row["post_energy_end"] = {
                "n_frames": len(post),
                "median_excl_last": (round(statistics.median(post_excl_last), 3)
                                     if post_excl_last else None),
                "max_excl_last": max(post_excl_last) if post_excl_last else None,
                "frac_gt_-2": (round(sum(v > -2 for v in post) / len(post), 3) if post else None),
                "frac_gt_-4": (round(sum(v > -4 for v in post) / len(post), 3) if post else None),
                "frac_gt_-6": (round(sum(v > -6 for v in post) / len(post), 3) if post else None),
            }
        # mechanical verdict from the -4 / -6 bins
        b4, b6 = per_thr["-4.0"]["bin"], per_thr["-6.0"]["bin"]
        if b4 == "timely":
            verdict = "rescuable_at_-4_timely"
        elif b4 == "early":
            verdict = "early_cross_at_-4_would_cut_speech"
        elif b6 == "timely":
            verdict = "rescuable_only_at_-6_timely"
        elif b6 == "early":
            verdict = "early_cross_only_at_-6"
        else:
            verdict = "never_approaches_timely_even_at_-6"
        row["verdict"] = verdict
        rows.append(row)

    classes = ["cap", "late_stop", "trail2_5", "normal"]
    summary = {}
    for cls in classes:
        sel = [r for r in rows if r["class"] == cls]
        entry = {"n": len(sel), "n_with_trace": sum(r["has_trace"] for r in sel),
                 "n_with_energy_end": sum(r.get("speech_end_s_est_speech_bounds") is not None
                                          for r in sel),
                 "verdicts": {}, "by_threshold": {}}
        for r in sel:
            v = r.get("verdict", "no_trace")
            entry["verdicts"][v] = entry["verdicts"].get(v, 0) + 1
        for thr in THRESHOLDS:
            key = str(thr)
            bins = {}
            deltas = []
            for r in sel:
                t = (r.get("thresholds") or {}).get(key)
                if t is None:
                    continue
                bins[t["bin"]] = bins.get(t["bin"], 0) + 1
                if t["delta_vs_energy_end_s"] is not None:
                    deltas.append(t["delta_vs_energy_end_s"])
            entry["by_threshold"][key] = {"bins": bins, "delta_vs_energy_end_s": quantiles(deltas)}
        entry["post_median_excl_last"] = quantiles(
            [(r.get("post_energy_end") or {}).get("median_excl_last") for r in sel])
        summary[cls] = entry

    out = {"schema": "upb-night-prosody-eos-thresholds/1",
           "quantify_file": str(a.quantify), "gen_dir": str(gen),
           "instrument": "stit.speech_bounds energy estimates from the quantify run "
                         "(pinned 8b9631f); energy end is NOT verified; no eos_margin verdict",
           "frame_s_assumed": FRAME_S,
           "bin_definition": {"early": f"cross < end-{EARLY_S}s", "timely": f"within [end-{EARLY_S}, end+{TIMELY_S}]s",
                              "late": f"cross > end+{TIMELY_S}s", "never": "no frame above threshold"},
           "summary_by_class": summary, "rows": rows}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({"out": a.out, "summary_by_class": summary}, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()

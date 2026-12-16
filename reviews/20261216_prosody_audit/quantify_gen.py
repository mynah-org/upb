#!/usr/bin/env python3
"""Quantify one generation set with pinned STIT (worker CPU only, via cpu.sh).

Usage:
  python3 quantify_gen.py --gen-dir DIR --stit-src SRC --out OUT.json
        [--recognition RECOGNITION.json]

Reads DIR/results.json (records with wav_file/duration_s/frames/hit_max_frames/
ipa/language/seed/filename) and DIR/eval_manifest.jsonl (reference audio +
split) when present, DIR/eos_traces.jsonl when present.

Per generated item: stit.speech_bounds.measure_file (energy estimate),
stit.acoustic.measure (level-dependent energy estimate), internal gap runs
>=0.10/0.20/0.30 s derived from the pinned speech_bounds frame levels inside
the speech span (script glue, labelled *_framegap_*), and EOS-trace facts
(stopped/capped, first crossing of -1.0, crossing time vs energy speech end;
the energy end is NOT a verified end, so no eos_margin verdict is claimed).
Per reference: speech_bounds only. Paired gen/ref ratios included.

Distributions (median/p90/max, shares over thresholds) per language and overall.
No STIT module is modified; no audio is written.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np


def quantiles(xs):
    xs = sorted(float(x) for x in xs if x is not None)
    if not xs:
        return None
    def q(p):
        return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
    return {"n": len(xs), "median": round(q(0.5), 3), "p90": round(q(0.9), 3),
            "max": round(xs[-1], 3), "mean": round(statistics.fmean(xs), 3)}


def gaps_in_span(x, sr, sb):
    """Gap runs inside the speech_bounds span, using its own frame levels/threshold."""
    cfg = sb.config()
    e = sb.frame_levels(np.asarray(x, dtype=np.float64), sr, cfg["frame_s"])
    if not len(e):
        return []
    peak = float(np.percentile(e, 99)); noise = float(np.percentile(e, 10))
    if peak < cfg["digital_silence_dbfs"] or peak - noise < cfg["min_dynamic_db"]:
        return []
    thr = max(noise + cfg["noise_margin_db"], peak - cfg["rel_range_db"])
    active = e > thr
    idx = np.flatnonzero(active)
    if not len(idx):
        return []
    # span = first/last run of >= min_run_frames (same rule as measure)
    runs = [r for r in sb._runs(active) if r[1] - r[0] >= cfg["min_run_frames"]]
    if not runs:
        return []
    s_frame, t_frame = runs[0][0], runs[-1][1]
    fs = cfg["frame_s"]
    gaps, i = [], s_frame
    while i < t_frame:
        if active[i]:
            i += 1; continue
        j = i
        while j < t_frame and not active[j]:
            j += 1
        gaps.append({"start_s": round(i * fs, 3), "dur_s": round((j - i) * fs, 3)})
        i = j
    return gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--stit-src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recognition", default=None,
                    help="optional preserve-score recognition.json (item/file -> phones/per)")
    a = ap.parse_args()
    sys.path.insert(0, a.stit_src)
    import soundfile as sf
    from stit import speech_bounds as sb
    from stit import acoustic

    gen = Path(a.gen_dir)
    results = json.loads((gen / "results.json").read_text(encoding="utf-8"))
    records = results.get("records") or []
    manifest = {}
    mp = gen / "eval_manifest.jsonl"
    if mp.is_file():
        for line in mp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                manifest[r["filename"]] = r
    traces = {}
    tp = gen / "eos_traces.jsonl"
    if tp.is_file():
        for line in tp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                traces[(t["filename"], t["seed"])] = t.get("eos") or []
    recog = {}
    if a.recognition and Path(a.recognition).is_file():
        rd = json.loads(Path(a.recognition).read_text(encoding="utf-8"))
        items = rd if isinstance(rd, list) else rd.get("items") or rd.get("records") or []
        for it in items if isinstance(items, list) else []:
            key = it.get("file") or it.get("filename") or it.get("item") or ""
            recog[str(key)] = it

    rows = []
    for rec in records:
        wav = gen / rec["wav_file"] if rec.get("wav_file") else None
        row = {"filename": rec.get("filename"), "language": rec.get("language"),
               "seed": rec.get("seed"), "frames": rec.get("frames"),
               "hit_max_frames": bool(rec.get("hit_max_frames")),
               "duration_s_record": rec.get("duration_s"), "duration_ratio_record": rec.get("duration_ratio"),
               "ipa_words": len((rec.get("ipa") or "").split()),
               "segments_record": rec.get("segments")}
        if wav is None or not wav.is_file():
            row["error"] = "wav_missing"
            rows.append(row); continue
        x, sr = sf.read(str(wav), dtype="float64", always_2d=True)
        mono = x.mean(axis=1)
        b = sb.measure(mono, sr)
        row["sb"] = b
        try:
            row["acoustic"] = {k: acoustic.measure(mono, sr).get(k) for k in
                               ("active_s_est", "speech_share_est", "max_internal_pause_s_est",
                                "internal_silence_s_est", "lead_s_est", "trail_s_est", "silent")}
        except Exception as e:  # pragma: no cover
            row["acoustic_error"] = str(e)
        gaps = gaps_in_span(mono, sr, sb)
        row["gaps"] = gaps
        row["gap_ge_0.10"] = sum(g["dur_s"] >= 0.10 for g in gaps)
        row["gap_ge_0.20_s_total"] = round(sum(g["dur_s"] for g in gaps if g["dur_s"] >= 0.20), 3)
        row["gap_ge_0.30"] = sum(g["dur_s"] >= 0.30 for g in gaps)
        row["max_gap_s"] = max([g["dur_s"] for g in gaps], default=0.0)
        # EOS trace facts (diagnostic; energy end is not verified)
        tr = traces.get((rec.get("filename"), rec.get("seed")))
        if tr is not None:
            cross = next((i for i, v in enumerate(tr) if v > -1.0), None)
            row["eos"] = {"n_logits": len(tr), "first_cross_frame": cross,
                          "first_cross_s": round(cross * 0.08, 3) if cross is not None else None,
                          "max_logit": round(max(tr), 3) if tr else None,
                          "cross_minus_energy_end_s": round(cross * 0.08 - b["speech_end_s_est"], 3)
                          if cross is not None and b.get("speech_end_s_est") is not None else None}
        # reference (paired)
        mrow = manifest.get(rec.get("filename"))
        if mrow:
            split = mrow.get("split") if isinstance(mrow.get("split"), dict) else {}
            row["manifest"] = {"duration": mrow.get("duration"), "self_prompt": mrow.get("self_prompt"),
                               "prompt_policy": mrow.get("prompt_policy"),
                               "split_type": type(mrow.get("split")).__name__,
                               "words_prompt": split.get("words_prompt"),
                               "words_target": split.get("words_target"),
                               "ipa_eq_target": mrow.get("ipa") == rec.get("ipa"),
                               "ipa_full_suffix_eq_target": (
                                   " ".join((split.get("ipa_full") or "").split()[
                                       int(split.get("words_prompt") or 0):]) == (rec.get("ipa") or ""))
                                   if split else None}
            ref = mrow.get("audio")
            if ref and Path(ref).is_file():
                row["ref_sb"] = sb.measure_file(ref)
        # recognition hyp (if supplied)
        for key in (rec.get("wav_file"), rec.get("filename")):
            if key and str(key) in recog:
                it = recog[str(key)]
                row["recognition"] = {"per": it.get("per"), "hyp_len": len(it.get("hyp") or it.get("phones") or "")}
                break
        rows.append(row)

    def dist(sel, key_path):
        vals = []
        for r in sel:
            v = r
            for k in key_path:
                v = (v or {}).get(k) if isinstance(v, dict) else None
            vals.append(v)
        return quantiles(vals)

    langs = sorted({r["language"] for r in rows})
    summary = {"n": len(rows), "errors": sum("error" in r for r in rows),
               "hit_max_frames": sum(r["hit_max_frames"] for r in rows),
               "overall": {
                   "gen_total_s": dist(rows, ["sb", "total_s"]),
                   "gen_effective_s_est": dist(rows, ["sb", "effective_speech_s_est"]),
                   "gen_trail_s_est": dist(rows, ["sb", "trail_s_est"]),
                   "gen_lead_s_est": dist(rows, ["sb", "lead_s_est"]),
                   "gen_max_gap_s": dist(rows, ["max_gap_s"]),
                   "ref_effective_s_est": dist(rows, ["ref_sb", "effective_speech_s_est"]),
                   "trail_gt_2s": sum((r.get("sb") or {}).get("trail_s_est", 0) > 2 for r in rows),
                   "trail_gt_5s": sum((r.get("sb") or {}).get("trail_s_est", 0) > 5 for r in rows),
                   "trail_share_gt_50pct": sum(
                       (r.get("sb") or {}).get("trail_s_est", 0) > 0.5 * ((r.get("sb") or {}).get("total_s") or 1)
                       for r in rows),
               },
               "by_language": {}}
    for lg in langs:
        sel = [r for r in rows if r["language"] == lg]
        summary["by_language"][lg] = {
            "n": len(sel), "hit_max_frames": sum(r["hit_max_frames"] for r in sel),
            "gen_effective_s_est": dist(sel, ["sb", "effective_speech_s_est"]),
            "gen_trail_s_est": dist(sel, ["sb", "trail_s_est"]),
            "gen_max_gap_s": dist(sel, ["max_gap_s"]),
            "gap_ge_0.30_total": sum(r.get("gap_ge_0.30", 0) for r in sel),
            "trail_gt_2s": sum((r.get("sb") or {}).get("trail_s_est", 0) > 2 for r in sel),
        }
    paired = []
    for r in rows:
        g, rf = r.get("sb") or {}, r.get("ref_sb") or {}
        if g.get("effective_speech_s_est") and rf.get("effective_speech_s_est"):
            paired.append(round(g["effective_speech_s_est"] / rf["effective_speech_s_est"], 3))
    summary["paired_effective_ratio_gen_over_ref"] = quantiles(paired)

    out = {"schema": "upb-prosody-audit-quantify/1", "gen_dir": str(gen),
           "stit_speech_bounds_evaluator": sb.evaluator(),
           "stit_acoustic_evaluator": acoustic.evaluator(),
           "instrument_caveat": "speech_bounds/acoustic are energy ESTIMATES at the pinned config; "
                                "gap runs are derived from speech_bounds frame levels by this script",
           "results_meta": {k: results.get(k) for k in ("status", "schema", "arm", "checkpoint_step")},
           "summary": summary,
           "rows_sorted_by_trail_desc": sorted(rows, key=lambda r: -((r.get("sb") or {}).get("trail_s_est") or 0)),
           "rows": rows}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": a.out, "n": len(rows), "summary_overall": summary["overall"],
                      "paired": summary["paired_effective_ratio_gen_over_ref"]}, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()

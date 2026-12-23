"""Sec.71 calibration: teacher-forced EOS firing (sec.66 BASE traces,
Tend_GT clock) vs free-running stop (eosmech D3A3000 dumps) per item.

For each pt/pv item present in both: TF j_fire (first logit > -1 in the
TF loop fed GT+silence-25) vs free-run stop_frame (eos_replay
stop_frame on dump logits, threshold -1.0 countdown 1). Offsets are
relative to Tend_GT frames (items_gt speech_end * 12.5). Reports
paired median/CI of (TF_offset - FR_offset), correlation, and
per-panel summaries. Descriptive calibration only (no gate).

Usage: tf_freerun_calibration.py <tf_traces.jsonl> <items_gt.jsonl> \
         <dump_index.jsonl> <dump_dir>
"""
import json
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "experiments", "r9", "next"))
import eos_replay as er  # noqa: E402


def main(argv):
    tf_path, items_path, index_path, dump_dir = argv[1:5]
    items = {}
    for line in open(items_path):
        if line.strip():
            r = json.loads(line)
            if r.get("end_min") is not None:
                items[r["id"].split("|")[1]] = r["end_min"] * er.FPS
    tf = {}
    for line in open(tf_path):
        if line.strip():
            r = json.loads(line)
            tf[r["filename"]] = r
    fr = {}
    for line in open(index_path):
        if line.strip():
            r = json.loads(line)
            fr[r["filename"]] = r
    rows = []
    for fn in sorted(set(tf) & set(fr) & set(items)):
        t = tf[fn]
        if not t.get("speech_found"):
            continue
        # BASE traces carry no j_fire (silence_endpoint path): recompute
        # the first threshold crossing from logits_exact directly.
        j_fire = t.get("j_fire")
        if j_fire is None:
            lg = t.get("logits_exact") or []
            j_fire = next((i for i, v in enumerate(lg) if v > -1.0), None)
        if j_fire is None:
            continue
        t = {**t, "j_fire": j_fire}
        tend = items[fn]
        if tend < 35:
            continue
        _f = fr[fn]["file"]
        _p = os.path.join(dump_dir, _f)
        if not os.path.exists(_p):
            _p = os.path.join(os.path.dirname(os.path.abspath(dump_dir)), _f)
        d = np.load(_p)
        frames, fired, _ = er.stop_frame([float(x) for x in d["logit"]],
                                         -1.0, countdown=1)
        if not fired:
            continue
        rows.append({"filename": fn, "tend_frames": tend,
                     "tf_offset": t["j_fire"] - (tend + 1),
                     "fr_offset": frames - (tend + 1),
                     "tf_cls": t.get("cls")})
    diffs = [r["tf_offset"] - r["fr_offset"] for r in rows]
    def med(xs):
        return statistics.median(xs) if xs else None
    corr = None
    if len(rows) > 2:
        a = np.array([r["tf_offset"] for r in rows], float)
        b = np.array([r["fr_offset"] for r in rows], float)
        corr = float(np.corrcoef(a, b)[0, 1])
    out = {"n": len(rows),
           "tf_offset_median": med([r["tf_offset"] for r in rows]),
           "fr_offset_median": med([r["fr_offset"] for r in rows]),
           "paired_diff_median": med(diffs),
           "paired_diff_mean": (statistics.mean(diffs) if diffs else None),
           "pearson_r": corr,
           "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv)

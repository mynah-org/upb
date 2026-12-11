#!/usr/bin/env python3
"""Offline replay of the stop rule on recorded EOS logits (CPU, pure reading). SCREENING ONLY: after a different stop
the trajectory would differ (EOS playbook, section 3.4); a threshold is never selected here for a result.

For each readout directory and panel, and each threshold of the grid (all values are printed, none is hidden): the
first frame whose logit exceeds the threshold, against the expected length (reference duration in frames):
  never    no crossing in the recorded frames (the generation would still reach the cap)
  late     first crossing after 1.5 x the expected length + 8 frames (more than about 0.6 s of tail on a typical item)
  early    NOT a truncation estimate: first crossing before 0.85 x the reference recording's length. The reference
           recordings carry leading / trailing silence, so the served rule itself scores 100-160 of 551 here; the
           column only shows how the stops move with the threshold. Whether a stop cuts content needs the audio
           (free-running confirmation with the content check), which this replay cannot give.
The served rule is threshold -1. Items stopped by the served rule have no logits after their stop.
usage: threshold_replay.py OUT.json LABEL=EVAL_DIR [...]"""
import json
import os
import sys

GRID = (-1.0, -1.5, -2.0, -2.5, -3.0, -4.0, -5.0)
PANELS = (("kab", "kab"), ("preserve", os.path.join("preserve", "gen")), ("host", "host"), ("kabvoice", "kabvoice"))


def replay(records, traces, grid=GRID):
    out = {str(t): {"n": 0, "never": 0, "early": 0, "late": 0} for t in grid}
    for r in records:
        eos = traces.get((r["condition"], r["filename"], r["seed"]))
        if not eos or not r.get("duration_ratio"):
            continue
        exp = r["frames"] / r["duration_ratio"]
        for t in grid:
            o = out[str(t)]; o["n"] += 1
            first = next((i for i, v in enumerate(eos) if v > t), None)
            if first is None:
                o["never"] += 1
            elif first < 0.85 * exp:
                o["early"] += 1
            elif first > 1.5 * exp + 8:
                o["late"] += 1
    return out


def main(argv):
    res = {}
    for spec in argv[1:]:
        label, d = spec.split("=", 1)
        res[label] = {}
        for name, sub in PANELS:
            p = os.path.join(d, sub, "results.json")
            if not os.path.exists(p):
                continue
            recs = json.load(open(p, encoding="utf-8")).get("records") or []
            traces = {}
            for line in open(os.path.join(d, sub, "eos_traces.jsonl"), encoding="utf-8"):
                t = json.loads(line); traces[(t["condition"], t["filename"], t["seed"])] = t["eos"]
            res[label][name] = replay(recs, traces)
        tot = {str(t): {"n": 0, "never": 0, "early": 0, "late": 0} for t in GRID}
        for p in res[label].values():
            for t, o in p.items():
                for k in o:
                    tot[t][k] += o[k]
        res[label]["all"] = tot
        print(f"{label:26}", "  ".join(f"{t}: never {o['never']:3} early {o['early']:3} late {o['late']:3}" for t, o in tot.items()), f" n={tot[str(GRID[0])]['n']}")
    json.dump({"grid": GRID, "systems": res}, open(argv[0], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

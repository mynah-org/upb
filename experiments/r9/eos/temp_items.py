#!/usr/bin/env python3
"""Items of the tail-temperature diagnostic, chosen deterministically from a seed-variance run (pure selection).
high = capped in at least six of eight streams and stopping in stream A; mid = capped in one or two streams;
never = never capped; control = never-capped items of the control language. usage: temp_items.py SEEDRUN_DIR
[--a 11] [--per-group 6]  -> JSON {"items": {group: [filenames]}, "frames": {filename: {seed: frames or null}}}"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("seedrun", type=Path); ap.add_argument("--a", type=int, default=11)
ap.add_argument("--per-group", type=int, default=6); ap.add_argument("--lang", default="yo"); ap.add_argument("--control-lang", default="en")
a = ap.parse_args()
frames, caps, lang = defaultdict(dict), defaultdict(int), {}
for r in json.loads((a.seedrun / "recognition_input.json").read_text())["records"]:
    frames[r["filename"]][str(r["seed"])] = None if r["hit_max_frames"] else int(r["frames"])
    caps[r["filename"]] += bool(r["hit_max_frames"]); lang[r["filename"]] = r["language"]
pick = lambda cond: sorted(f for f in caps if cond(f))[:a.per_group]
items = {"high": pick(lambda f: lang[f] == a.lang and caps[f] >= 6 and frames[f].get(str(a.a)) is not None),
         "mid": pick(lambda f: lang[f] == a.lang and 1 <= caps[f] <= 2),
         "never": pick(lambda f: lang[f] == a.lang and caps[f] == 0),
         "control": pick(lambda f: lang[f] == a.control_lang and caps[f] == 0)}
chosen = [f for g in items.values() for f in g]
print(json.dumps({"items": items, "frames": {f: frames[f] for f in chosen}}, ensure_ascii=False))

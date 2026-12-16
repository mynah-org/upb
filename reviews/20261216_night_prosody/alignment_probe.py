#!/usr/bin/env python3
"""Executed probe of pinned STIT stit.alignment (8b9631f) on synthetic words[].
Usage: python3 alignment_probe.py STIT_SRC OUT.json   (worker CPU, via cpu.sh)
Shows check_words validates structure/timings and last_spoken_end exists;
no boundary-gap function is probed because none is exported (dir listing)."""
import json
import sys
from pathlib import Path

src = sys.argv[1]
sys.path.insert(0, src)
from stit import alignment  # noqa: E402

good = [{"word": "a", "start": 0.0, "end": 0.5},
        {"word": "b", "start": 0.9, "end": 1.4},
        {"word": "?", "start": None, "end": None}]
inverted = [{"word": "a", "start": 0.5, "end": 0.2}]
missing = [{"word": "a", "start": None, "end": None}]
oob = [{"word": "a", "start": 0.0, "end": 9.9}]
out = {
    "module_file": alignment.__file__.replace("/home/gabriele", "~"),
    "exported_functions": sorted(n for n in dir(alignment) if not n.startswith("_")),
    "good": alignment.check_words(good, duration=2.0),
    "inverted": alignment.check_words(inverted, duration=2.0),
    "missing_times": alignment.check_words(missing, duration=2.0),
    "out_of_bounds_vs_duration_2s": alignment.check_words(oob, duration=2.0),
    "last_spoken_end_good": alignment.last_spoken_end(good),
    "interword_gap_from_words": round(good[1]["start"] - good[0]["end"], 3),
}
Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                             encoding="utf-8")
print(json.dumps(out, ensure_ascii=False)[:2000])

"""U7 pool statistics (CPU): per-speaker hours and feature densities of the Kabyle and vowelled-Arabic pools."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import u7_common as U  # noqa: E402

out = {}
for name, fn in (("kab", U.kab_pool), ("ar_vowelled", U.ar_pool)):
    rows, drop = fn()
    bs = U.by_speaker(rows)
    secs = sorted(((sum(r["duration"] for r in v), k) for k, v in bs.items()), reverse=True)
    cum = 0.0
    tops = {}
    for i, (s, k) in enumerate(secs, 1):
        cum += s
        if i in (10, 20, 23, 30, 40, 60, 80, 100, 120, 127, 140):
            tops[i] = round(cum / 3600, 3)
    ge = {m: sum(1 for s, _ in secs if s >= m * 60) for m in (1, 1.5, 2, 3, 4.5, 6, 9)}
    sm = U.summarise(rows)
    dens = {f: round(sm["tokens"][f] / sm["hours"], 1) for f in U.FEATS}
    out[name] = {"drop": drop, **sm, "tokens_per_hour": dens, "cum_hours_top_n_speakers": tops, "speakers_with_at_least_min": ge,
                 "speaker_seconds_top30": [round(s) for s, _ in secs[:30]], "speaker_seconds_rank_100_130": [round(s) for s, _ in secs[99:130]]}
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))

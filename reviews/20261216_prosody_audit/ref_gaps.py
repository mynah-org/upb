#!/usr/bin/env python3
"""Internal-gap distribution of REFERENCE wavs in eval manifests (worker CPU).
Usage: ref_gaps.py MANIFEST OUT.json STIT_SRC
Same speech_bounds frame rule as quantify_gen.gaps_in_span (replicated here,
labelled framegap-derived, energy estimate)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def gaps(x, sr, sb):
    cfg = sb.config()
    e = sb.frame_levels(np.asarray(x, dtype=np.float64), sr, cfg["frame_s"])
    if not len(e):
        return []
    peak = float(np.percentile(e, 99)); noise = float(np.percentile(e, 10))
    if peak < cfg["digital_silence_dbfs"] or peak - noise < cfg["min_dynamic_db"]:
        return []
    thr = max(noise + cfg["noise_margin_db"], peak - cfg["rel_range_db"])
    active = e > thr
    runs = [r for r in sb._runs(active) if r[1] - r[0] >= cfg["min_run_frames"]]
    if not runs:
        return []
    fs = cfg["frame_s"]; out = []; i = runs[0][0]; end = runs[-1][1]
    while i < end:
        if active[i]:
            i += 1; continue
        j = i
        while j < end and not active[j]:
            j += 1
        out.append(round((j - i) * fs, 3)); i = j
    return out


def main():
    manifest, out_path, stit_src = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    sys.path.insert(0, stit_src)
    import soundfile as sf
    from stit import speech_bounds as sb
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = Path(r["audio"])
        if not p.is_file():
            rows.append({"filename": r["filename"], "error": "missing"}); continue
        x, sr = sf.read(str(p), dtype="float64", always_2d=True)
        g = gaps(x.mean(axis=1), sr, sb)
        rows.append({"filename": r["filename"], "language": r.get("language"),
                     "max_gap_s": max(g, default=0.0), "n_gap_ge_0.30": sum(v >= 0.30 for v in g),
                     "n_gap_ge_0.20": sum(v >= 0.20 for v in g),
                     "total_gap_ge_0.20_s": round(sum(v for v in g if v >= 0.20), 3)})
    def dist(key):
        xs = sorted(r[key] for r in rows if "error" not in r)
        if not xs: return None
        return {"n": len(xs), "median": xs[len(xs)//2], "p90": xs[int(0.9*(len(xs)-1))], "max": xs[-1],
                "mean": round(sum(xs)/len(xs), 3)}
    summary = {"rows": len(rows), "errors": sum("error" in r for r in rows),
               "max_gap_s": dist("max_gap_s"), "n_gap_ge_0.30_per_item": dist("n_gap_ge_0.30")}
    out_path.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

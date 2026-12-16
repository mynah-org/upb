#!/usr/bin/env python3
"""Sample-count one JSONL manifest (worker CPU only, via cpu.sh). Usage:
  python3 manifest_sample.py MANIFEST.jsonl OUT.json
Counts rows, top-level/split key sets, split.pause_s presence/distribution,
words[] timing presence (top level or inside split), and timing-field names.
Paths in examples are home-sanitized; no audio is read.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def qstats(xs):
    xs = sorted(float(x) for x in xs if x is not None)
    if not xs:
        return None

    def q(p):
        return round(xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))], 3)

    return {"n": len(xs), "median": q(0.5), "p90": q(0.9), "max": round(xs[-1], 3),
            "mean": round(statistics.fmean(xs), 3)}


def sanitize(obj):
    if isinstance(obj, str):
        return obj.replace("/home/gabriele", "~")
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj[:3]]
    return obj


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    raw = src.read_bytes()
    rows = []
    for line in raw.decode("utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    top_keys = Counter()
    split_keys = Counter()
    pause, prompt_s = [], []
    n_pause_present = n_words_top = n_words_split = 0
    words_example = None
    timing_keys = Counter()
    for r in rows:
        for k in r:
            top_keys[k] += 1
        sp = r.get("split") if isinstance(r.get("split"), dict) else {}
        for k in sp:
            split_keys[k] += 1
        if "pause_s" in sp:
            n_pause_present += 1
            pause.append(sp.get("pause_s"))
        if "prompt_s" in sp:
            prompt_s.append(sp.get("prompt_s"))
        if isinstance(r.get("words"), list):
            n_words_top += 1
            if words_example is None:
                words_example = {"where": "top", "first": sanitize(r["words"][:2])}
                for w in r["words"][:1]:
                    if isinstance(w, dict):
                        for k in w:
                            timing_keys[k] += 1
        if isinstance(sp.get("words"), list):
            n_words_split += 1
            if words_example is None:
                words_example = {"where": "split", "first": sanitize(sp["words"][:2])}
    first = rows[0] if rows else {}
    result = {
        "file": str(src).replace("/home/gabriele", "~"),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "n_rows": len(rows),
        "top_level_keys": dict(top_keys),
        "split_keys": dict(split_keys),
        "split_pause_s_present_n": n_pause_present,
        "split_pause_s": qstats(pause),
        "split_pause_s_gt_0.3_n": sum(1 for v in pause if v is not None and v > 0.3),
        "split_prompt_s": qstats(prompt_s),
        "has_words_list_top_n": n_words_top,
        "has_words_list_split_n": n_words_split,
        "first_row_keys": sorted(first.keys()),
        "first_split_keys": sorted((first.get("split") or {}).keys()) if isinstance(first.get("split"), dict) else first.get("split"),
        "words_example": words_example,
        "words_entry_keys": dict(timing_keys),
        "boundary_state_counts": dict(Counter(str(r.get("boundary_state")) for r in rows)) if "boundary_state" in (rows[0] if rows else {}) else None,
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()

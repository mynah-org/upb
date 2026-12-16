#!/usr/bin/env python3
"""Count z / zˤ / s / sˤ tokens per speaker half in Kabyle panel manifests.

Speaker half uses identity_calib.half(): sha256("identity-calib:"+speaker) % 2
(experiments/r9/next/identity_calib.py:63-64). Token segmentation uses
upbn.phonetics_v2.segment_utterance (default SegmenterConfig); the length mark
is stripped exactly as identity_calib.sym() does (identity_calib.py:35-36).

Usage (on a worker, via $STAGE/cpu.sh):
  cpu.sh count_tokens.py PANEL.jsonl [PANEL.jsonl ...]
Prints one JSON object per panel plus a COMBINED entry (rows deduplicated by
(filename, audio) across panels, speakers taken from the first occurrence).
Also accepts --tokens FILE.jsonl for probe token exports with
{symbol, speaker} rows (kab_acq tokens_*.jsonl form).
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

SYMS = ("z", "zˤ", "s", "sˤ")


def half(speaker: str) -> int:
    return int(hashlib.sha256(("identity-calib:" + speaker).encode()).hexdigest(), 16) % 2


def sym(seg: str) -> str:
    return seg.replace("ː", "")


def main(argv):
    repo = Path.home() / "upb"
    sys.path.insert(0, str(repo))
    from upbn.phonetics_v2 import SegmenterConfig, segment_utterance

    cfg = SegmenterConfig()
    combined_counts = Counter()
    combined_speakers = set()
    seen_rows = set()

    def emit(label, counts, speakers, nrows):
        print(json.dumps({
            "panel": label, "rows": nrows, "speakers": len(speakers),
            "speakers_half0": sum(1 for s in speakers if half(s) == 0),
            "speakers_half1": sum(1 for s in speakers if half(s) == 1),
            "counts": {f"{s}|half{h}": counts.get((s, h), 0) for s in SYMS for h in (0, 1)},
        }, ensure_ascii=False))

    for arg in argv:
        if arg.startswith("--tokens="):
            path = arg.split("=", 1)[1]
            counts, speakers, n = Counter(), set(), 0
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                s = sym(str(r.get("symbol", "")))
                if s in SYMS and r.get("speaker"):
                    counts[(s, half(str(r["speaker"])))] += 1
                    speakers.add(str(r["speaker"]))
                n += 1
            emit(f"tokens:{path}", counts, speakers, n)
            continue
        path = arg
        counts, speakers, n = Counter(), set(), 0
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            spk = str(r.get("speaker"))
            speakers.add(spk)
            h = half(spk)
            rowkey = (str(r.get("filename")), str(r.get("audio")))
            is_new = rowkey not in seen_rows
            seen_rows.add(rowkey)
            for tok in segment_utterance(str(r.get("ipa", "")), cfg):
                s = sym(tok.text)
                if s in SYMS:
                    counts[(s, h)] += 1
                    if is_new:
                        combined_counts[(s, h)] += 1
            if is_new:
                combined_speakers.add(spk)
        emit(path, counts, speakers, n)
    if len(argv) > 1:
        emit("COMBINED(dedup filename+audio)", combined_counts, combined_speakers,
             len(seen_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

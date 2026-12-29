#!/usr/bin/env python3
"""Evaluation panel for full UPB-native checkpoints: held-out test rows of the seven training languages plus
the held-out language, with the row's own non-overlapping prompt. English rows also get the orthographic text of
the target part (last `words_target` words of the source transcript) for the unmodified-parent control.

usage: build_panel.py TEST.jsonl EN_TRANSCRIPTS.jsonl[,MORE.jsonl] OUT.jsonl
"""
import json
import sys
from pathlib import Path

PANEL = ("cs", "en", "hi", "it", "rw", "sw", "xh", "yo")


def main() -> int:
    test, transcripts, out = sys.argv[1:4]
    text = {}
    for path in transcripts.split(","):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                text[r["path"]] = r["transcript"]
    rows, with_text = [], 0
    for line in Path(test).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["language"] not in PANEL:
            continue
        split = r.get("split") or {}
        if r["language"] == "en" and split.get("source_audio") in text:
            words = text[split["source_audio"]].split()
            if len(words) == int(split["words_prompt"]) + int(split["words_target"]):
                r["text"] = " ".join(words[-int(split["words_target"]):])
                with_text += 1
        rows.append(r)
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    counts = {lg: sum(r["language"] == lg for r in rows) for lg in PANEL}
    print(json.dumps({"rows": len(rows), "by_language": counts, "english_rows_with_text": with_text}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

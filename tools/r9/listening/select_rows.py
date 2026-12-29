#!/usr/bin/env python3
"""Rows of the listening pack: per language the first K rows (evaluator order, so they are inside every
12-row evaluation) whose sentence is absent from the base training manifest.
usage: select_rows.py PANEL.jsonl FLAGS.json OUT.json"""
import hashlib
import json
import sys
from pathlib import Path

K = {"it": 3, "en": 3, "cs": 2, "sw": 2, "xh": 1, "yo": 1, "hi": 1, "rw": 1}
rows = [json.loads(x) for x in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if x.strip()]
flags = {k: v for part in json.loads(Path(sys.argv[2]).read_text()).values() for k, v in part.items()}
out = []
for lang, k in K.items():
    cand = sorted((r for r in rows if r["language"] == lang and 1.5 <= float(r["duration"]) <= 14.0),
                  key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())[:12]
    pick = [r for r in cand if not flags.get(r["filename"], {}).get("sentence_in_base_train", False)][:k]
    out.extend({"filename": r["filename"], "language": lang, "ipa": r["ipa"], "text": r.get("text"), "audio": r["audio"]} for r in pick)
Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps({lg: sum(r["language"] == lg for r in out) for lg in K}))

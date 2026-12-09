#!/usr/bin/env python3
"""Strict joint holdout of one base phone from a training manifest: a row is removed when ANY of its segments
contains the base symbol, whatever its stress, length or diacritics (ɲ, ɲː, ˈɲ, ɡʷ ... all count). The trainer's
own `--holdout-segments` compares stress-free keys only and would keep the long and modified variants.
Writes the filtered manifest and an audit that also counts near-alias sequences left in the data (the sound a
listener or recogniser could confuse with the held-out phone), so a later "realised" reading is not over-read.
usage: filter_holdout.py TRAIN.jsonl SYMBOL OUT.jsonl"""
import collections
import json
import sys
import unicodedata
from pathlib import Path

ALIASES = {"ɲ": ["nj", "nʲ", "ɲ"], "ɡ": ["ɡ", "g", "k̬", "ɣ"], "ʒ": ["zj", "d͡ʒ", "dʒ"]}


def contains(ipa: str, symbol: str) -> bool:
    s = unicodedata.normalize("NFD", ipa)
    return any(x in s for x in ({symbol, "g"} if symbol == "ɡ" else {symbol}))


def main() -> int:
    src, symbol, dst = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    if dst.exists():
        print(f"exists: {dst}")
        return 0
    rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    keep = [r for r in rows if not contains(r["ipa"], symbol)]
    removed = collections.Counter(r["language"] for r in rows if contains(r["ipa"], symbol))
    alias = {a: sum(a in unicodedata.normalize("NFD", r["ipa"]).replace(" ", "") for r in keep) for a in ALIASES.get(symbol, [])}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    audit = {"source": str(src), "symbol": symbol, "rows_in": len(rows), "rows_kept": len(keep),
             "removed_by_language": dict(removed), "kept_by_language": dict(collections.Counter(r["language"] for r in keep)),
             "hours_kept": round(sum(float(r["duration"]) for r in keep) / 3600, 3),
             "rows_still_containing_symbol": sum(contains(r["ipa"], symbol) for r in keep),
             "near_alias_rows_kept": alias,
             "parent_note": {"ɡ": "the English parent already produces ɡ: this holdout tests ACCESS through unseen feature composition",
                             "ɲ": "absent from the parent's language (the sequence n+j exists in English and stays in the data)"}.get(symbol, "")}
    Path(str(dst) + ".audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))
    return 0 if audit["rows_still_containing_symbol"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

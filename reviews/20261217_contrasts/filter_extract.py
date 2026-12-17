#!/usr/bin/env python3
"""Filter contrast_export rows by pair and stratum (pure JSONL; no audio, no model).

usage: filter_extract.py EXTRACT.jsonl OUT.jsonl [--pair "ɾ|r"] [--stratum NAME]
  NAME is a boolean row field written by contrast_export.py (intervocalic_within_word,
  postvocalic_utt, postvocalic_within_word, postnasal_utt, utt_initial, word_initial,
  word_final) or "all". Rows without the field are dropped for named strata.
Prints kept/dropped counts by (pair, sym) and by (pair, sym, speaker-half) using the
identity_calib half rule on the row's speaker. Refuses to overwrite OUT.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path


def half_of(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def keep(row, pair, stratum):
    if pair is not None and row.get("pair") != pair:
        return False
    if stratum == "all":
        return True
    return row.get(stratum) is True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extract")
    ap.add_argument("out", type=Path)
    ap.add_argument("--pair")
    ap.add_argument("--stratum", default="all")
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    kept, dropped = [], collections.Counter()
    for line in open(a.extract, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if keep(r, a.pair, a.stratum):
            kept.append(r)
        else:
            dropped[(r.get("pair"), r.get("sym"))] += 1
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in kept:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = collections.Counter((r.get("pair"), r.get("sym")) for r in kept)
    by_half = collections.Counter((r.get("pair"), r.get("sym"), half_of(r.get("speaker", ""))) for r in kept)
    read = collections.Counter((r.get("pair"), r.get("sym")) for r in kept if r.get("max_post") is not None)
    summary = {"kept": len(kept), "dropped": {f"{k[0]} :: {k[1]}": v for k, v in sorted(dropped.items())},
               "kept_by_pair_sym": {f"{k[0]} :: {k[1]}": v for k, v in sorted(by.items())},
               "read_by_pair_sym": {f"{k[0]} :: {k[1]}": v for k, v in sorted(read.items())},
               "kept_by_pair_sym_half": {f"{k[0]} :: {k[1]} :: half{k[2]}": v for k, v in sorted(by_half.items())}}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

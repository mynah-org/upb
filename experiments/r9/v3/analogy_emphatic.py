#!/usr/bin/env python3
"""Encoder analogy test on the pharyngealisation offset (CPU): does the encoder place an emphatic consonant where
the plain consonant plus the offset of the OTHER emphatic pairs predicts? Same statistics, null and reading rule as
upbn/analogy.py, whose code is used unchanged with another pair list and a larger inventory. With `--flag ðˤ` on a
checkpoint trained with ðˤ held out, the flagged rows say whether the ENCODER composes the unseen combination; a
failure of generation with PRESENT encoder geometry points at the backbone, ABSENT geometry at the encoder.
This measures the encoder's output space only. usage: as upbn/analogy.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upbn import analogy as A  # noqa: E402

BASE = sorted({x for pairs in A.PAIRS.values() for pair in pairs for x in pair} | set(A.EXTRA))
A.PAIRS = {"pharyngealisation": [("z", "zˤ"), ("s", "sˤ"), ("t", "tˤ"), ("ð", "ðˤ"), ("r", "rˤ")]}
A.EXTRA = BASE + ["q", "ħ", "ʕ", "ʁ", "χ"]
if __name__ == "__main__":
    raise SystemExit(A.main())

#!/usr/bin/env python3
"""Validate that a tokenizer normalizer only adds the expected word marker.

Fable P1's generic audit treats SentencePiece's ``▁`` prefix as destructive
rewriting. This check accepts only identity or ``▁`` + identity and verifies
that observed phone characters still have distinguishable token encodings.
It does not waive unknown symbols, word-additivity or speaker checks.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    chars = Counter()
    for manifest in args.manifest:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            for c in json.loads(line)["ipa"]:
                if not c.isspace():
                    chars[c] += 1
    failures = []
    observations = {}
    for c, count in sorted(chars.items()):
        normalized = tok.normalizer.normalize_str(c) if tok.normalizer is not None else c
        marker_only = normalized in (c, "▁" + c)
        enc = tok.encode(c)
        observations[f"U+{ord(c):04X} {c}"] = {
            "count": count, "normalized": normalized, "ids": enc.ids, "tokens": enc.tokens,
            "marker_only": marker_only,
        }
        if not marker_only or not enc.ids:
            failures.append(f"{c!r}: normalized={normalized!r}, ids={enc.ids}")
    probe = {}
    for left, right in (("g", "ɡ"), ("ʃ", "s"), ("ː", "a")):
        probe[f"{left}_vs_{right}"] = {
            "left": tok.encode(left).ids, "right": tok.encode(right).ids,
            "different": tok.encode(left).ids != tok.encode(right).ids,
        }
    result = {"status": "PASS" if not failures and all(x["different"] for x in probe.values()) else "BLOCKED",
              "failures": failures, "observations": observations, "identity_probes": probe,
              "tokenizer": str(args.tokenizer)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "characters": len(chars), "failures": len(failures),
                      "identity_probes": probe}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()

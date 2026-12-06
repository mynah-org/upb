#!/usr/bin/env python3
"""Build a small donor-access probe for a supported CPE language channel.

The target audio and IPA remain in the requested donor language.  ``language``
is deliberately set to an existing UPB channel (English by default) so this is
a null/true/wrong conditioning probe, not a claim that the donor was present in
the native training vocabulary.
The source language and intervention are retained in every row.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--symbol", default="ðˤ")
    ap.add_argument("--twin", default="ð")
    ap.add_argument("--channel", default="en")
    ap.add_argument("--source-language", default="kab")
    ap.add_argument("--feature", default="pharyngealization")
    ap.add_argument("--pairs", type=int, default=4)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if args.symbol in str(row.get("ipa", "")):
            by_speaker[str(row.get("speaker"))].append(row)

    selected: list[dict] = []
    for speaker in sorted(by_speaker):
        candidates = sorted(by_speaker[speaker], key=lambda row: str(row.get("filename")))
        if len(candidates) < 2:
            continue
        target = candidates[0]
        prompt = candidates[1]
        for kind, ipa, suffix in (
            ("base", str(target["ipa"]), "base"),
            ("single_segment", str(target["ipa"]).replace(args.symbol, args.twin, 1), "twin"),
        ):
            item = dict(target)
            item["filename"] = f"{target['filename']}__{suffix}"
            item["original_filename"] = target["filename"]
            item["language"] = args.channel
            item["source_language"] = args.source_language
            item["self_prompt"] = True
            item["prompt_audio"] = prompt["audio"]
            item["prompt_filename"] = prompt["filename"]
            item["ipa"] = ipa
            item["ipa_g2p"] = ipa
            item["intervention"] = {
                "kind": kind,
                "source_language": args.source_language,
                "feature": args.feature,
                "old": args.symbol,
                "new": args.symbol if kind == "base" else args.twin,
            }
            selected.append(item)
        if len(selected) >= args.pairs * 2:
            break

    if len(selected) < args.pairs * 2:
        raise SystemExit(
            f"only {len(selected)//2} {args.source_language} prompt pairs available; need {args.pairs}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    print(json.dumps({"rows": len(selected), "pairs": len(selected) // 2, "symbol": args.symbol}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

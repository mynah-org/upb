#!/usr/bin/env python3
"""Build a small, explicit IPA-intervention manifest from a held-out panel.

This is an experiment input builder, not a new evaluator.  It keeps the same
prompt, speaker, text context and seed conditions while changing one IPA
segment.  The generated rows retain the source row and intervention metadata
so STIT can score them as a matched exploratory panel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


PAIRS = (
    ("hi", "ɖ", "d", "voicing_or_retroflex_place"),
    ("hi", "ʈ", "t", "voicing_or_retroflex_place"),
    ("en", "t", "d", "voicing"),
    ("en", "k", "ɡ", "voicing"),
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected: list[dict] = []
    used: set[str] = set()
    for language, old, new, feature in PAIRS:
        candidate = next(
            (
                row
                for row in rows
                if row.get("language") == language
                and row.get("self_prompt")
                and row.get("prompt_audio")
                and old in str(row.get("ipa", ""))
                and str(row.get("filename")) not in used
            ),
            None,
        )
        if candidate is None:
            raise SystemExit(f"no explicit self-prompt row for {language} containing {old!r}")
        used.add(str(candidate["filename"]))
        base = dict(candidate)
        base["filename"] = f"{candidate['filename']}__base"
        base["original_filename"] = candidate["filename"]
        base["intervention"] = {"kind": "base", "feature": feature, "old": old, "new": old}
        selected.append(base)

        edited = dict(candidate)
        edited["filename"] = f"{candidate['filename']}__replace_{old}_with_{new}"
        edited["original_filename"] = candidate["filename"]
        edited["ipa"] = str(candidate["ipa"]).replace(old, new, 1)
        edited["ipa_g2p"] = edited["ipa"]
        edited["intervention"] = {"kind": "single_segment", "feature": feature, "old": old, "new": new}
        selected.append(edited)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8"
    )
    print(json.dumps({"rows": len(selected), "pairs": len(PAIRS), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

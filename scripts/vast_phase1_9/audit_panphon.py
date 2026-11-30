#!/usr/bin/env python3
"""Small P4 audit: articulatory features are complementary, not a full IPA codec."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import panphon

ROOT = Path("/root/upb-remote/datasets/microcorpus")
OUT = Path("/root/upb-remote/artifacts/p4_panphon.json")


def main() -> None:
    ft = panphon.FeatureTable()
    symbols = Counter()
    for path in ROOT.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            for ch in row["ipa"]:
                if not ch.isspace() and ch not in ".,!?;:" and not ch.isdigit():
                    symbols[ch] += 1
    covered, unsupported = {}, {}
    for ch, n in symbols.items():
        f = ft.fts(ch)
        (covered if f else unsupported)[ch] = {"count": n, "features": str(f)}
    result = {
        "status": "EXPLORATORY",
        "covered_count": len(covered),
        "unsupported_count": len(unsupported),
        "covered": covered,
        "unsupported": unsupported,
        "r_vs_tap_features_equal": str(ft.fts("r")) == str(ft.fts("ɾ")),
        "limitations": [
            "PanPhon segment features do not encode the full trill-vs-tap distinction here: r and ɾ receive identical feature vectors.",
            "Stress, length and labialization are modifiers/prosodic dimensions and are not represented as standalone feature rows.",
            "Coverage is a representation audit, not evidence of acoustic realization.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print({"covered": len(covered), "unsupported": len(unsupported), "r_vs_tap_equal": result["r_vs_tap_features_equal"], "unsupported_top": sorted(unsupported)[:30]})


if __name__ == "__main__": main()

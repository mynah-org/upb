#!/usr/bin/env python3
"""CPU contract tests for the canonical segment interface.

These tests cover representation parity, not model quality.  They are kept
dependency-light so they can run before reserving a GPU.
"""
from __future__ import annotations

from phonetic_interface import FEATURES, canonical_segments, normalize_ipa, segment_features


def feature_map(segment: str, language: str) -> dict[str, float]:
    return dict(zip(FEATURES, segment_features(segment, language)))


def main() -> None:
    assert normalize_ipa("g") == "ɡ"
    assert normalize_ipa("e\u0301") == "é"
    assert canonical_segments("aɡa") == canonical_segments("aɡa")
    assert canonical_segments("aɡa") == canonical_segments("aga")
    assert canonical_segments("aˈra") == ["a", "ˈr", "a"]
    assert canonical_segments("aːtʰ") == ["aː", "tʰ"]
    assert canonical_segments("a˥") == ["a˥"]
    assert canonical_segments("a b") == ["a", "<wb>", "b"]

    tone = feature_map("a˥", "es")
    assert tone["tone_1"] == 1.0
    assert sum(tone[f] for f in ("tone_1", "tone_2", "tone_3", "tone_4", "tone_5")) == 1.0
    boundary = feature_map("<wb>", "es")
    assert all(boundary[f] == 0.0 for f in FEATURES if f not in ("language_es", "language_it"))
    assert boundary["language_es"] == 1.0
    assert feature_map("ɡ", "it") == feature_map("g", "it")
    assert feature_map("ɡ", "it")["place_dorsal"] == 1.0
    assert feature_map("ɡ", "it")["manner_stop"] == 1.0
    print("interface contract: PASS")


if __name__ == "__main__":
    main()

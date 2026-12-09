"""Fixture test for the lg clean-room pack (pure python): the engine must reproduce every fixture, and every
segment it emits must parse under upb_phonetics feature version 2."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packs" / "tools"))
sys.path.insert(0, str(ROOT / "engine"))
from g2p import g2p  # noqa: E402
import upb_phonetics as up  # noqa: E402

LANG = "lg"
ROWS = [l.split("\t") for l in (Path(__file__).parent / "fixtures.tsv").read_text(encoding="utf-8").splitlines()[1:]]


def test_enough_fixtures():
    assert len(ROWS) >= 40


@pytest.mark.parametrize("word,ipa,group", ROWS)
def test_fixture(word, ipa, group):
    assert g2p(LANG, word) == ipa


@pytest.mark.parametrize("word,ipa,group", ROWS)
def test_segments_parse_v2(word, ipa, group):
    cfg = up.SegmenterConfig(feature_version=2)
    for tok in up.segment_utterance(g2p(LANG, word), cfg):
        assert not up._parse_segment(tok.text, 2).unknown, tok.text

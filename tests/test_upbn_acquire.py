"""Donor-admission helpers (CPU torch; run on a lab host)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parents[1]))
from upbn import phonetics_v2 as v2  # noqa: E402
from upbn.acquire import backbone_states, parse_layers, twin_text  # noqa: E402

CFG = v2.SegmenterConfig(stress="attach", feature_version=2)
PAIRS = {"q": "k", "ðˤ": "ð", "zˤ": "z", "ħ": "h"}


def test_parse_layers():
    assert parse_layers("0-3,8-15") == [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15] and parse_layers("6") == [6]


def test_twin_text_keeps_length_stress_words_and_segment_count():
    text, n = twin_text("iðˤəlːi nəqːa ˈħazˤ", PAIRS, CFG)
    assert text == "iðəlːi nəkːa ˈhaz" and n == 4
    a, b = v2.segment_utterance("iðˤəlːi nəqːa ˈħazˤ", CFG), v2.segment_utterance(text, CFG)
    assert len(a) == len(b) and [t.word_initial for t in a] == [t.word_initial for t in b]


def test_twin_text_leaves_other_segments_alone():
    assert twin_text("akal ð z h", PAIRS, CFG) == ("akal ð z h", 0)
    assert twin_text("tˤ", PAIRS, CFG) == ("tˤ", 0)          # not in this pair set


def test_backbone_states_gathers_audio_positions():
    class Layer(torch.nn.Module):
        def forward(self, x):
            return x + 1
    class Tr(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.layers = torch.nn.ModuleList([Layer(), Layer()])
        def forward(self, x, model_state=None):
            for l in self.layers:
                x = l(x)
            return x
    class FL:
        transformer = Tr(); out_norm = torch.nn.Identity(); z_proj = None
    x = torch.arange(2 * 6 * 1, dtype=torch.float32).reshape(2, 6, 1)
    z, caps = backbone_states(FL, x, torch.tensor([2, 3]), 3, (0,))
    assert z[:, :, 0].tolist() == [[4.0, 5.0, 6.0], [11.0, 12.0, 13.0]]
    assert caps[0][:, :, 0].tolist() == [[3.0, 4.0, 5.0], [10.0, 11.0, 12.0]]

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_model import FakeTokenizer  # noqa: E402


@pytest.fixture(scope="session")
def fake_tokenizer():
    return FakeTokenizer()


@pytest.fixture(scope="session")
def sample_tokenizer():
    return FakeTokenizer()


SAMPLE = ["aˈra", "ˈperːo", "ˈma ma", "t͡ʃa", "anˈke", "i ɛ ɔ", "r ɾ"]

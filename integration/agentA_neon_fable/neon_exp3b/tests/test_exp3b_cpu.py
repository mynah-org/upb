"""CPU-only verification tests for Package 3B-1 (Voice-Prefix Disentanglement diagnostic)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

PKG3B = Path(__file__).resolve().parents[1]
PKG1 = PKG3B.parent / "exp1_contrastive_cfg_and_onpolicy"
sys.path.insert(0, str(PKG3B))
sys.path.insert(0, str(PKG1))

from neon_upb.acoustic_eval import log_mel_features  # noqa: E402
from neon_vpd.prompt_transforms import (  # noqa: E402
    prompt_copying_score,
    speaker_and_prosody_metrics,
    transform_voice_latents,
)


def test_voice_latent_transforms_preserve_frame_statistics():
    lat = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
    nat = transform_voice_latents(lat, "natural")
    rev = transform_voice_latents(lat, "reversed")
    bp2 = transform_voice_latents(lat, "block_permuted_k2", seed=11)
    bp4 = transform_voice_latents(lat, "block_permuted_k4", seed=11)

    assert torch.equal(nat, lat)
    assert torch.equal(rev[0], lat[-1]) and torch.equal(rev[-1], lat[0])
    assert not torch.equal(bp2, lat) and not torch.equal(bp4, lat)
    # Exact multiset of frames preserved -> mean & std across time are identical!
    for m in (rev, bp2, bp4):
        assert torch.allclose(m.mean(dim=0), lat.mean(dim=0), atol=1e-6)
        assert torch.allclose(m.std(dim=0), lat.std(dim=0), atol=1e-6)


def test_speaker_prosody_and_prompt_copy_positive_controls():
    sr = 24000
    t = np.arange(int(1.2 * sr)) / sr
    spk_a = (0.4 * np.sin(2 * np.pi * 150 * t) + 0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    spk_b = (0.4 * np.sin(2 * np.pi * 260 * t) + 0.2 * np.sin(2 * np.pi * 780 * t)).astype(np.float32)

    m_same = speaker_and_prosody_metrics(spk_a, spk_a, sr=sr, log_mel_fn=log_mel_features)
    m_diff = speaker_and_prosody_metrics(spk_b, spk_a, sr=sr, log_mel_fn=log_mel_features)
    assert m_same["speaker_env_cos"] > m_diff["speaker_env_cos"]
    assert abs(m_same["f0_semitone_diff"]) < 0.5
    assert abs(m_diff["f0_semitone_diff"]) > 5.0

    # Prompt copying: identical onset yields ~1.0, different speaker/signal yields lower
    c_copy = prompt_copying_score(spk_a, spk_a, sr=sr, log_mel_fn=log_mel_features)
    c_diff = prompt_copying_score(spk_b, spk_a, sr=sr, log_mel_fn=log_mel_features)
    assert c_copy > 0.99 and c_copy > c_diff


def test_cli_parse_args_types(monkeypatch):
    spec = importlib.util.spec_from_file_location("vpd_cli", PKG3B / "bin/run_voice_prefix_diagnostic.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", [
        "run_voice_prefix_diagnostic.py", "--model-dir", "/tmp/m", "--pocket-root", "/tmp/p",
        "--phoneme-root", "/tmp/ph", "--voice", "alba", "en", "/tmp/alba.wav", "--out", "/tmp/out",
    ])
    p = mod.parse_args()
    assert isinstance(p.voice[0][0], str) and isinstance(p.voice[0][1], str) and isinstance(p.voice[0][2], str)

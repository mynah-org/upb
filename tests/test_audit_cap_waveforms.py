"""Pure contract tests for the provisional saved-cap waveform diagnostic."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.prosody.audit_cap_waveforms import delta, frame_features, load_results, safe_audio


def test_frame_features_handles_periodic_signal_without_crashing():
    sr = 16_000
    x = np.sin(2 * np.pi * 220 * np.arange(sr, dtype=float) / sr)
    out = frame_features(x, sr)
    assert out["frames"] > 0
    assert out["periodicity_q50"] is not None
    assert out["zcr_mean"] is not None
    assert 0.0 < out["periodicity_q50"] <= 1.0


def test_frame_features_does_not_call_silence_active_or_periodic():
    out = frame_features(np.zeros(16_000, dtype=float), 16_000)
    assert out["active_frame_fraction"] == 0.0
    assert out["tail_1s_below_q90_minus_35db_fraction"] is None
    assert out["spectral_flux_mean"] is None
    assert out["periodicity_q50"] is None


def test_frame_features_removes_dc_for_periodicity_and_handles_short_clip():
    out = frame_features(np.full(16_000, 0.2, dtype=float), 16_000)
    assert out["frames"] > 0
    assert out["active_frame_fraction"] == 0.0
    assert out["periodicity_q50"] is None
    short = frame_features(np.zeros(3, dtype=float), 16_000)
    assert short["frames"] == 0
    assert set(short) == set(frame_features(np.zeros(16_000, dtype=float), 16_000))


def test_delta_suppresses_sample_rate_dependent_fields():
    a = {"rms_q50_db": -20.0, "tail_1s_below_q90_minus_35db_fraction": 0.2,
         "periodicity_q50": 0.4, "spectral_flux_mean": 0.1, "spectral_flux_q95": 0.2,
         "zcr_mean": 0.3}
    b = {key: value for key, value in a.items()}
    assert delta(a, b, sample_rate_mismatch=True) == {
        "rms_q50_db": 0.0, "tail_1s_below_q90_minus_35db_fraction": 0.0,
        "periodicity_q50": 0.0, "sample_rate_mismatch": True}


def test_load_results_requires_strict_schema(tmp_path: Path):
    bad = {
        "records": [{"filename": "x", "wav_file": "x.wav", "seed": 11, "hit_max_frames": "false"}]
    }
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="hit_max_frames"):
        load_results(p)

    bad["records"][0]["hit_max_frames"] = False
    bad["records"][0]["wav_file"] = "../escape.wav"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="root-contained"):
        load_results(p)


def test_safe_audio_rejects_escape_and_missing(tmp_path: Path, monkeypatch):
    root = tmp_path / "audio"
    root.mkdir()
    (root / "ok.wav").write_bytes(b"not-audio")
    assert safe_audio(root, "ok.wav") == (root / "ok.wav").resolve()
    assert safe_audio(root, "../escape.wav") is None
    assert safe_audio(root, "missing.wav") is None
    monkeypatch.chdir(tmp_path)
    assert safe_audio(Path("audio"), "ok.wav") == (root / "ok.wav").resolve()

#!/usr/bin/env python3
"""Pure tests for analyze_expressive proxies (synthetic signals, no pack audio).

Run by explicit path:  python3 -m pytest -q reviews/20261228_cont/expressive/test_expressive.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analyze_expressive as ax  # noqa: E402


def _tone_burst(seconds, amp=0.3, freq=120.0):
    t = np.arange(int(seconds * ax.SR)) / ax.SR
    return amp * np.sin(2 * np.pi * freq * t)


def test_pause_and_span_on_synthetic():
    y = np.concatenate([_tone_burst(0.5), np.zeros(int(0.4 * ax.SR)),
                        _tone_burst(0.5), np.zeros(int(0.3 * ax.SR))])
    db, times = ax.frame_rms_db(y)
    span, pauses = ax.span_and_pauses(db, times)
    assert span["speech_found"] is True
    assert pauses["n_pauses_ge120ms_proxy"] == 1
    assert pauses["pause_max_proxy_s"] >= 0.3
    assert 0.0 < pauses["longest_pause_centre_fraction_proxy"] < 1.0
    assert span["speech_span_proxy_s"] > 1.2


def test_no_pause_when_continuous():
    y = _tone_burst(1.5)
    db, times = ax.frame_rms_db(y)
    _, pauses = ax.span_and_pauses(db, times)
    assert pauses["n_pauses_ge120ms_proxy"] == 0
    assert pauses["pause_max_proxy_s"] == 0.0
    assert pauses["longest_pause_centre_fraction_proxy"] is None


def test_semitone_ratio_guards():
    assert ax.semitone_ratio(200.0, 100.0) == 12.0
    assert ax.semitone_ratio(None, 100.0) is None
    assert ax.semitone_ratio(200.0, 0.0) is None


def test_missing_file_is_explicit_null_never_zero(tmp_path):
    rec = ax.analyze_audio(tmp_path / "does_not_exist.wav", n_words=5)
    assert rec["status"] == "missing_file"
    assert rec["f0_median_hz_proxy"] is None
    assert rec["duration_s"] is None
    assert rec["n_pauses_ge120ms_proxy"] is None


def test_pearson_insufficient_n():
    out = ax.pearson([1.0, 2.0], [1.0, 2.0])
    assert out["r"] is None and out["n_pairs"] == 2


def test_silence_has_no_speech():
    db, times = ax.frame_rms_db(np.zeros(ax.SR))
    span, pauses = ax.span_and_pauses(db, times)
    assert span["speech_found"] is False
    assert pauses["n_pauses_ge120ms_proxy"] is None

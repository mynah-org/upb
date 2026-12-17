#!/usr/bin/env python3
"""Pure tests for acoustic_lenition frame/window features on synthetic waveforms (numpy only)."""
import numpy as np

import acoustic_lenition as al


def _sine(sr, dur, freq=120.0, amp=0.5):
    t = np.arange(int(dur * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def test_stop_closure_vs_continuant():
    sr = 16000
    cont = _sine(sr, 0.40)  # voiced continuant: no energy dip
    stop = np.concatenate([_sine(sr, 0.15), np.zeros(int(0.12 * sr)), _sine(sr, 0.13)])  # closure gap
    fc = al.window_features(al.frame_features(cont, sr), 0.05, 0.35)
    fs = al.window_features(al.frame_features(stop, sr), 0.05, 0.35)
    assert fs["closure_share"] > fc["closure_share"] + 0.15
    assert fs["neg_closure_share"] < fc["neg_closure_share"]  # marked continuant scores higher
    assert fs["dip_db"] > fc["dip_db"] + 10.0


def test_empty_window_none():
    sr = 16000
    feat = al.frame_features(_sine(sr, 0.1), sr)
    assert al.window_features(feat, 5.0, 6.0) is None


def test_short_signal_no_frames():
    feat = al.frame_features(np.zeros(10), 16000)
    assert len(feat["db"]) == 0
    assert al.window_features(feat, 0.0, 0.1) is None

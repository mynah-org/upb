"""The loader's optional end trim (pure numpy: no model is loaded)."""
import importlib.util
import pathlib

import numpy as np

spec = importlib.util.spec_from_file_location("upb_tts", pathlib.Path(__file__).resolve().parents[1] / "inference" / "upb_tts.py")
tts = importlib.util.module_from_spec(spec); spec.loader.exec_module(tts)
SR = 24000


def tone(seconds, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_trailing_silence_is_cut_and_a_short_tail_is_kept():
    wav = np.concatenate([tone(2.0), np.zeros(int(3.0 * SR), np.float32)])
    out = tts.trim_end(wav, SR)
    assert abs(len(out) / SR - 2.3) < 0.03 and np.array_equal(out, wav[:len(out)])


def test_low_noise_after_the_speech_counts_as_non_speech_and_speech_is_never_cut():
    rng = np.random.default_rng(0)
    wav = np.concatenate([tone(1.0), (1e-4 * rng.standard_normal(2 * SR)).astype(np.float32)])
    assert abs(len(tts.trim_end(wav, SR)) / SR - 1.3) < 0.03
    quiet_then_loud = np.concatenate([tone(1.0, 0.02), np.zeros(SR, np.float32), tone(1.0, 0.3)])     # a pause inside the speech stays
    assert len(tts.trim_end(quiet_then_loud, SR)) == len(quiet_then_loud)
    assert abs(len(tts.trim_end(np.concatenate([tone(1.0, 0.3), tone(1.0, 0.02), np.zeros(SR, np.float32)]), SR)) / SR - 2.3) < 0.03   # quiet speech (24 dB down) is kept


def test_audio_without_sound_or_shorter_than_a_window_is_returned_unchanged():
    z = np.zeros(SR, np.float32)
    assert len(tts.trim_end(z, SR)) == SR
    assert len(tts.trim_end(np.ones(10, np.float32), SR)) == 10
    assert len(tts.trim_end(tone(1.0), SR)) == SR                                 # nothing to cut
    assert len(tts.trim_end(np.zeros(0, np.float32), SR)) == 0

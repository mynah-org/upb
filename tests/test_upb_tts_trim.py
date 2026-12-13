"""The loader's helpers that need no model: the optional end trim, the file check, the warnings (pure Python + numpy)."""
import hashlib
import json

import pytest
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


def release(tmp_path, tamper=None):
    rel = tmp_path / "rel"; fnd = tmp_path / "fnd"; rel.mkdir(parents=True); fnd.mkdir(parents=True)
    files = {rel / "model.safetensors": b"weights", rel / "cpe_config.json": b"{}", fnd / "model.safetensors": b"codec", fnd / "tokenizer.json": b"tok"}
    for f, b in files.items():
        f.write_bytes(b)
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    man = {"inference_export": {"files": {"model.safetensors": {"sha256": sha(rel / "model.safetensors")}, "cpe_config.json": {"sha256": sha(rel / "cpe_config.json")}, "model.yaml": {"sha256": "0" * 64}}},
           "training": {"model_sha256": sha(fnd / "model.safetensors"), "tokenizer_sha256": sha(fnd / "tokenizer.json")}}
    (rel / "RELEASE.json").write_text(json.dumps(man))
    return rel, fnd


def test_the_file_check_accepts_the_manifests_files_and_rejects_others(tmp_path):
    rel, fnd = release(tmp_path)
    assert set(tts.verify_files(rel, fnd)) == {"release/model.safetensors", "release/cpe_config.json", "foundation/model.safetensors", "foundation/tokenizer.json"}
    (fnd / "tokenizer.json").write_bytes(b"another revision")
    with pytest.raises(ValueError, match="tokenizer.json"):
        tts.verify_files(rel, fnd)
    rel, fnd = release(tmp_path / "b"); (rel / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="model.safetensors"):
        tts.verify_files(rel, fnd)
    rel, fnd = release(tmp_path / "c"); (fnd / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        tts.verify_files(rel, fnd)
    rel, fnd = release(tmp_path / "d"); (rel / "RELEASE.json").unlink()
    assert tts.verify_files(rel, fnd) == {}                                       # nothing to compare with: stated by the empty answer


def test_warnings_name_what_a_caller_must_not_miss():
    ok = {"frames": 60, "segments": 20, "unknown_symbols": 0, "hit_max_frames": False}
    assert tts.warnings_of(ok, "it") == []
    assert any("null language" in w for w in tts.warnings_of(ok, None))
    assert any("does not know" in w for w in tts.warnings_of({**ok, "unknown_symbols": 2}, "it"))
    assert any("frame cap" in w for w in tts.warnings_of({**ok, "hit_max_frames": True}, "it"))
    assert any("no audio frame" in w for w in tts.warnings_of({**ok, "frames": 0}, "it"))

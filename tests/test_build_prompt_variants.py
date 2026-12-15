"""Pure deterministic-contract tests for prompt diagnostic panels."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from experiments.prosody.build_prompt_variants import build


def _write(path: Path, leading: float, active: float, trailing: float, sr: int = 16_000) -> None:
    n = int(sr * (leading + active + trailing))
    x = np.zeros(n, dtype=np.float32)
    a = int(sr * leading)
    b = int(sr * (leading + active))
    x[a:b] = 0.2 * np.sin(2 * np.pi * 220 * np.arange(b - a) / sr)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, sr, subtype="PCM_16")


def test_build_preserves_target_and_builds_trim_and_language_swap(tmp_path: Path):
    p1, p2, target = tmp_path / "p1.wav", tmp_path / "p2.wav", tmp_path / "target.wav"
    _write(p1, 0.5, 3.5, 0.4)
    _write(p2, 0.1, 3.5, 0.2)
    _write(target, 0.0, 0.7, 0.1)
    source = tmp_path / "panel.jsonl"
    rows = [
        {"filename": "a", "language": "it", "speaker": "s1", "audio": str(target), "prompt_audio": str(p1), "prompt_ipa": "p1", "ipa": "a b"},
        {"filename": "b", "language": "it", "speaker": "s2", "audio": str(target), "prompt_audio": str(p2), "prompt_ipa": "p2", "ipa": "c d"},
    ]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    receipt = build(source, tmp_path / "out", safety_s=0.25)
    assert receipt["status"] == "EXPLORATORY"
    trim = [json.loads(x) for x in (tmp_path / "out/trim/manifest.jsonl").read_text().splitlines()]
    swap = [json.loads(x) for x in (tmp_path / "out/swap/manifest.jsonl").read_text().splitlines()]
    assert [r["audio"] for r in trim] == [str(target), str(target)]
    assert [r["ipa"] for r in trim] == ["a b", "c d"]
    assert trim[0]["prompt_audio"] != str(p1)
    assert swap[0]["prompt_audio"] == str(p2)
    assert "prompt_ipa" not in swap[0]
    assert receipt["variants"]["swap"]["speaker_confounded"] == 1
    assert all(not row.get("self_prompt") for row in trim)
    trim_meta = [json.loads(x) for x in (tmp_path / "out/trim/metadata.jsonl").read_text().splitlines()]
    trim_audio, trim_sr = sf.read(trim[0]["prompt_audio"], always_2d=True)
    assert len(trim_audio) == trim_meta[0]["output_samples"]
    assert trim_sr == 16_000
    assert trim_meta[0]["output_subtype"] == "PCM_16"
    swap_meta = [json.loads(x) for x in (tmp_path / "out/swap/metadata.jsonl").read_text().splitlines()]
    assert swap_meta[0]["speaker_relation"] == "changed"
    assert len(swap) == 1
    from scripts.eval_upb_native import assign_prompts
    for emitted in (trim, swap):
        kept, skipped = assign_prompts(emitted, pool=emitted)
        assert len(kept) == len(emitted)
        assert skipped == {}


def test_untrimmed_prompt_is_byte_identical_and_singleton_swap_is_skipped(tmp_path: Path):
    p, target = tmp_path / "p.wav", tmp_path / "target.wav"
    _write(p, 0.0, 0.8, 0.0)
    _write(target, 0.0, 0.7, 0.1)
    source = tmp_path / "panel.jsonl"
    source.write_text(json.dumps({"filename": "only", "language": "yo", "speaker": None,
                                  "audio": str(target), "prompt_audio": str(p), "ipa": "a"}) + "\n")
    receipt = build(source, tmp_path / "out", safety_s=0.25)
    trim = json.loads((tmp_path / "out/trim/manifest.jsonl").read_text())
    metadata = json.loads((tmp_path / "out/trim/metadata.jsonl").read_text())
    assert Path(trim["prompt_audio"]).read_bytes() == p.read_bytes()
    assert metadata["trimmed"] is False
    swap_lines = (tmp_path / "out/swap/manifest.jsonl").read_text().splitlines()
    swap_meta = json.loads((tmp_path / "out/swap/metadata.jsonl").read_text())
    assert swap_lines == []
    assert swap_meta["speaker_relation"] == "not_applicable"
    assert swap_meta["speaker_confounded"] is None
    assert receipt["variants"]["swap"]["eligible"] == 0


@pytest.mark.parametrize("subtype,dtype", [("PCM_16", "int16"), ("PCM_24", "int32")])
def test_flac_prompt_is_preserved_losslessly_with_flac_output_suffix(tmp_path: Path, subtype: str, dtype: str):
    prompt, target = tmp_path / "prompt.flac", tmp_path / "target.wav"
    sr = 16_000
    audio = np.zeros(int(sr * 4.0), dtype=np.float32)
    audio[int(sr * 0.5):int(sr * 3.5)] = 0.2 * np.sin(
        2 * np.pi * 220 * np.arange(int(sr * 3.0)) / sr
    )
    sf.write(prompt, audio, sr, format="FLAC", subtype=subtype)
    _write(target, 0.0, 0.7, 0.1, sr=sr)
    source = tmp_path / "panel.jsonl"
    source.write_text(json.dumps({"filename": "flac", "language": "it", "speaker": "s1",
                                  "audio": str(target), "prompt_audio": str(prompt), "ipa": "a"}) + "\n")

    receipt = build(source, tmp_path / "out", safety_s=0.25)
    row = json.loads((tmp_path / "out/trim/manifest.jsonl").read_text())
    metadata = json.loads((tmp_path / "out/trim/metadata.jsonl").read_text())
    output = Path(row["prompt_audio"])
    assert output.suffix == ".flac"
    assert sf.info(str(output)).format == "FLAC"
    assert sf.info(str(output)).subtype == subtype
    assert sf.info(str(output)).samplerate == sr
    assert metadata["trimmed"] is True
    assert receipt["variants"]["trim"]["trimmed"] == 1
    assert metadata["source_format"] == "FLAC"
    assert metadata["output_format"] == "FLAC"
    assert metadata["output_subtype"] == subtype
    source_pcm, source_sr = sf.read(str(prompt), dtype=dtype, always_2d=True)
    output_pcm, output_sr = sf.read(str(output), dtype=dtype, always_2d=True)
    assert source_sr == output_sr == sr
    assert metadata["output_samples"] < metadata["source_samples"]
    assert np.array_equal(output_pcm, source_pcm[metadata["start_sample"]:metadata["stop_sample"]])
    assert receipt["variants"]["trim"]["rows"] == 1


def test_untrimmed_flac_prompt_is_byte_identical(tmp_path: Path):
    prompt, target = tmp_path / "prompt.flac", tmp_path / "target.wav"
    _write(prompt, 0.0, 0.8, 0.0)
    # This target is irrelevant to prompt trimming but keeps the source row valid.
    _write(target, 0.0, 0.7, 0.1)
    source = tmp_path / "panel.jsonl"
    source.write_text(json.dumps({"filename": "flac-raw", "language": "it", "speaker": "s1",
                                  "audio": str(target), "prompt_audio": str(prompt), "ipa": "a"}) + "\n")

    receipt = build(source, tmp_path / "out", safety_s=0.25)
    row = json.loads((tmp_path / "out/trim/manifest.jsonl").read_text())
    metadata = json.loads((tmp_path / "out/trim/metadata.jsonl").read_text())
    output = Path(row["prompt_audio"])
    assert output.suffix == ".flac"
    assert metadata["trimmed"] is False
    assert output.read_bytes() == prompt.read_bytes()
    assert receipt["variants"]["trim"]["trimmed"] == 0


def test_path_traversal_and_partial_failure_leave_no_output(tmp_path: Path):
    p, target = tmp_path / "p.wav", tmp_path / "target.wav"
    _write(p, 0.1, 0.5, 0.1)
    _write(target, 0.0, 0.7, 0.1)
    bad_name = tmp_path / "bad.jsonl"
    bad_name.write_text(json.dumps({"filename": "../evil", "language": "it", "speaker": "s1", "audio": str(target),
                                    "prompt_audio": str(p), "ipa": "a"}) + "\n")
    try:
        build(bad_name, tmp_path / "bad-out")
    except ValueError as exc:
        assert "unsafe filename" in str(exc)
    else:
        raise AssertionError("unsafe filename must be rejected")
    missing = tmp_path / "missing.jsonl"
    missing.write_text("\n".join([
        json.dumps({"filename": "a", "language": "it", "speaker": "s1", "audio": str(target), "prompt_audio": str(p), "ipa": "a"}),
        json.dumps({"filename": "b", "language": "it", "speaker": "s2", "audio": str(target), "prompt_audio": str(tmp_path / "no.wav"), "ipa": "b"}),
    ]) + "\n")
    out = tmp_path / "missing-out"
    try:
        build(missing, out)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing prompt must fail")
    assert not out.exists()

    missing_speaker = tmp_path / "missing-speaker.jsonl"
    missing_speaker.write_text(json.dumps({"filename": "a", "language": "it", "audio": str(target),
                                           "prompt_audio": str(p), "ipa": "a"}) + "\n")
    try:
        build(missing_speaker, tmp_path / "missing-speaker-out")
    except ValueError as exc:
        assert "missing speaker" in str(exc)
    else:
        raise AssertionError("missing speaker must be rejected")


def test_source_prompt_target_alias_is_rejected(tmp_path: Path):
    p = tmp_path / "p.wav"
    _write(p, 0.1, 0.5, 0.1)
    source = tmp_path / "alias.jsonl"
    source.write_text(json.dumps({"filename": "a", "language": "it", "speaker": "s1", "audio": str(p),
                                  "prompt_audio": str(p), "ipa": "a"}) + "\n")
    try:
        build(source, tmp_path / "out")
    except ValueError:
        pass
    else:
        raise AssertionError("prompt/target alias must be rejected")


def test_same_speaker_clean_donor_is_prioritised(tmp_path: Path):
    target = tmp_path / "target.wav"
    p_same, p_other, p_cross = tmp_path / "same.wav", tmp_path / "other.wav", tmp_path / "cross.wav"
    _write(target, 0.0, 0.7, 0.1)
    _write(p_same, 0.0, 3.5, 0.0)
    _write(p_other, 0.0, 3.5, 0.0)
    _write(p_cross, 0.0, 3.5, 0.0)
    source = tmp_path / "panel.jsonl"
    rows = [
        {"filename": "a", "language": "sw", "speaker": "s1", "audio": str(target), "prompt_audio": str(p_same), "ipa": "a"},
        {"filename": "b", "language": "sw", "speaker": "s1", "audio": str(target), "prompt_audio": str(p_other), "ipa": "b"},
        {"filename": "c", "language": "sw", "speaker": "s2", "audio": str(target), "prompt_audio": str(p_cross), "ipa": "c"},
    ]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    build(source, tmp_path / "out")
    emitted = [json.loads(x) for x in (tmp_path / "out/swap/manifest.jsonl").read_text().splitlines()]
    meta = [json.loads(x) for x in (tmp_path / "out/swap/metadata.jsonl").read_text().splitlines()]
    by_name = {r["filename"]: r for r in emitted}
    assert by_name["a"]["prompt_audio"] == str(p_other)
    assert meta[0]["speaker_relation"] == "same"


def test_self_split_metadata_is_cleared_and_recorded(tmp_path: Path):
    p, p2, target = tmp_path / "p.wav", tmp_path / "p2.wav", tmp_path / "target.wav"
    _write(p, 0.1, 3.5, 0.1)
    _write(p2, 0.0, 3.5, 0.0)
    _write(target, 0.0, 0.7, 0.1)
    source = tmp_path / "panel.jsonl"
    rows = [
        {"filename": "a", "language": "it", "speaker": "s1", "audio": str(target), "prompt_audio": str(p),
         "ipa": "a", "prompt_ipa": "p", "prompt_text": "old", "prompt_duration": 4.0,
         "self_prompt": True, "split": {"prompt_s": 1.0, "target_start_s": 1.2}},
        {"filename": "b", "language": "it", "speaker": "s2", "audio": str(target), "prompt_audio": str(p2), "ipa": "b"},
    ]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    build(source, tmp_path / "out")
    trim = json.loads((tmp_path / "out/trim/manifest.jsonl").read_text().splitlines()[0])
    swap = json.loads((tmp_path / "out/swap/manifest.jsonl").read_text().splitlines()[0])
    trim_meta = json.loads((tmp_path / "out/trim/metadata.jsonl").read_text().splitlines()[0])
    assert trim["self_prompt"] is False and "split" not in trim and "prompt_duration" not in trim
    assert trim["prompt_text"] == "old"
    assert trim_meta["original_self_prompt"] is True
    assert trim_meta["original_split"] == {"prompt_s": 1.0, "target_start_s": 1.2}
    assert swap["self_prompt"] is False and "split" not in swap
    assert "prompt_ipa" not in swap and "prompt_text" not in swap and "prompt_duration" not in swap


def test_build_refuses_existing_output(tmp_path: Path):
    p = tmp_path / "p.wav"
    _write(p, 0.1, 0.5, 0.1)
    source = tmp_path / "panel.jsonl"
    source.write_text(json.dumps({"filename": "a", "language": "it", "audio": str(p), "prompt_audio": str(p), "ipa": "a"}) + "\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "sentinel").write_text("keep")
    try:
        build(source, out)
    except FileExistsError:
        pass
    else:
        raise AssertionError("non-empty output must be refused")

"""Pure regression tests for the exploratory stage-0 manifest reader."""

import json

from experiments.prosody import stage0_audio


def test_stage0_accepts_historical_string_split(tmp_path, monkeypatch):
    audio = tmp_path / "x.wav"
    audio.write_bytes(b"not decoded in this parser test")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"filename": "x", "language": "fr", "audio": str(audio), "split": "eval"}) + "\n")
    monkeypatch.setattr(stage0_audio, "measure", lambda _: {"total_s": 1.0, "active_s_est": 0.8,
                                                               "leading_s_est": 0.0, "trailing_s_est": 0.2,
                                                               "internal_pause_s_est": 0.0,
                                                               "internal_pause_count_est": 0, "valid": True})
    out = tmp_path / "out.json"
    assert stage0_audio.main(["--manifest", str(manifest), "--out", str(out)]) == 0
    row = json.loads(out.read_text())["records"][0]
    assert row["prompt_s"] is None and row["target_start_s"] is None
    assert row["split_format"] == "legacy_string" and row["split_label"] == "eval"


def test_stage0_preserves_structured_split_and_unknown_self_prompt(tmp_path, monkeypatch):
    audio = tmp_path / "x.wav"
    audio.write_bytes(b"not decoded in this parser test")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"filename": "x", "language": "fr", "audio": str(audio),
                                    "split": {"prompt_s": 1.25, "target_start_s": 1.30}}) + "\n")
    monkeypatch.setattr(stage0_audio, "measure", lambda _: {"total_s": 1.0, "active_s_est": 0.8,
                                                               "leading_s_est": 0.0, "trailing_s_est": 0.2,
                                                               "internal_pause_s_est": 0.0,
                                                               "internal_pause_count_est": 0, "valid": True})
    out = tmp_path / "out.json"
    assert stage0_audio.main(["--manifest", str(manifest), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    row = data["records"][0]
    assert row["prompt_s"] == 1.25 and row["target_start_s"] == 1.30
    assert row["split_format"] == "structured" and row["self_prompt"] is None
    assert data["self_prompt_known_rows"] == 0 and data["self_prompt_fraction"] is None


def test_stage0_fails_closed_on_malformed_split_and_metadata(tmp_path, monkeypatch):
    audio = tmp_path / "x.wav"
    audio.write_bytes(b"not decoded in this parser test")
    monkeypatch.setattr(stage0_audio, "measure", lambda _: {"total_s": 1.0, "active_s_est": 0.8,
                                                               "leading_s_est": 0.0, "trailing_s_est": 0.2,
                                                               "internal_pause_s_est": 0.0,
                                                               "internal_pause_count_est": 0, "valid": True})
    for key, value in (("split", ["eval"]), ("self_prompt", "false"), ("self_prompt", 1),
                       ("boundary_events", "comma"), ("boundary_events", [None])):
        manifest = tmp_path / f"{key}.jsonl"
        manifest.write_text(json.dumps({"filename": "x", "language": "fr", "audio": str(audio), key: value}) + "\n")
        out = tmp_path / f"{key}.json"
        try:
            stage0_audio.main(["--manifest", str(manifest), "--out", str(out)])
        except ValueError:
            pass
        else:
            raise AssertionError(f"{key} did not fail closed")


def test_stage0_mixed_metadata_counts_known_values_and_resolves_relative_audio(tmp_path, monkeypatch):
    audio = tmp_path / "x.wav"
    audio.write_bytes(b"not decoded in this parser test")
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"filename": "a", "language": "fr", "audio": audio.name, "split": {"prompt_s": 1},
         "self_prompt": True, "boundary_events": ["minor"]},
        {"filename": "b", "language": "fr", "audio": audio.name, "split": "eval", "self_prompt": False},
        {"filename": "c", "language": "fr", "audio": audio.name},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    seen = []
    def fake_measure(path):
        seen.append(path)
        return {"total_s": 1.0, "active_s_est": 0.8, "leading_s_est": 0.0, "trailing_s_est": 0.2,
                "internal_pause_s_est": 0.0, "internal_pause_count_est": 0, "valid": True}
    monkeypatch.setattr(stage0_audio, "measure", fake_measure)
    out = tmp_path / "out.json"
    assert stage0_audio.main(["--manifest", str(manifest), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["split_formats"] == {"legacy_string": 1, "missing": 1, "structured": 1}
    assert data["self_prompt_rows"] == 1 and data["self_prompt_known_rows"] == 2
    assert data["self_prompt_fraction"] == 0.5 and data["boundary_events_known_rows"] == 1
    assert seen == [str(audio)] * 3

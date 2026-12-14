from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.prosody.build_causal_variants import build


def source(tmp_path: Path) -> Path:
    rows = [
        {"filename": "a", "ipa": "a b c d", "audio": "a.wav", "prompt_audio": "p.wav",
         "language": "en", "speaker": "s", "duration": 1.0,
         "boundary_events": [None, "minor", None, "major"], "boundary_known": [True, True, True, True]},
        {"filename": "b", "ipa": "d e f", "audio": "b.wav", "prompt_audio": "q.wav",
         "language": "en", "speaker": "t", "duration": 1.0,
         "boundary_events": [None, None, "major"], "boundary_known": [True, True, True]},
        {"filename": "c", "ipa": "g h", "audio": "c.wav", "prompt_audio": "r.wav",
         "language": "en", "speaker": "u", "duration": 1.0,
         "boundary_events": [None, None], "boundary_known": [True, True]},
        {"filename": "d", "ipa": "i j k", "audio": "d.wav", "prompt_audio": "s.wav",
         "language": "en", "speaker": "v", "duration": 1.0,
         "boundary_events": ["minor", None, "major"], "boundary_known": [True, False, True]},
        {"filename": "e", "ipa": "l m n o", "audio": "e.wav", "prompt_audio": "t.wav",
         "language": "en", "speaker": "w", "duration": 1.0,
         "boundary_events": ["minor", "major", None, "major"], "boundary_known": [True, True, True, True]},
    ]
    path = tmp_path / "panel.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    return path


def rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_variants_preserve_rows_and_transform_only_declared_boundary_state(tmp_path):
    result = build(source(tmp_path), tmp_path / "out")
    original = rows(source(tmp_path))
    shifted = rows(tmp_path / "out/shifted_position.jsonl")
    swapped = rows(tmp_path / "out/type_swap.jsonl")
    unknown = rows(tmp_path / "out/unknown_boundary.jsonl")
    null_known = rows(tmp_path / "out/null_known_true.jsonl")
    for variant in (shifted, swapped, unknown, null_known):
        assert [(x["filename"], x["ipa"], x["audio"], x["prompt_audio"]) for x in variant] == [(x["filename"], x["ipa"], x["audio"], x["prompt_audio"]) for x in original]
        assert all(set(x) == set(original[0]) for x in variant)
    assert shifted[0]["boundary_events"] == [None, None, "minor", "major"]
    assert shifted[1]["boundary_events"] == [None, None, "major"]
    assert shifted[3]["boundary_events"] == original[3]["boundary_events"]  # mixed known is held
    assert shifted[4]["boundary_events"] == [None, "minor", "major", "major"]  # adjacent events preserved
    assert sum(x is not None for x in shifted[4]["boundary_events"]) == sum(x is not None for x in original[4]["boundary_events"])
    assert swapped[0]["boundary_events"] == [None, "major", None, "minor"]
    assert unknown[2]["boundary_events"] == [None, None]
    assert unknown[2]["boundary_known"] == [False, False]
    assert unknown[0]["boundary_events"] == [None, None, None, None]
    assert unknown[0]["boundary_known"] == [False, False, False, False]
    assert unknown[1]["boundary_events"] == original[1]["boundary_events"]  # final-only sentinel restored
    assert unknown[1]["boundary_known"] == original[1]["boundary_known"]
    assert null_known[0]["boundary_events"] == [None, None, None, None]
    assert null_known[0]["boundary_known"] == original[0]["boundary_known"]
    assert null_known[1]["boundary_events"] == original[1]["boundary_events"]
    assert null_known[1]["boundary_known"] == original[1]["boundary_known"]
    assert null_known[2]["boundary_events"] == original[2]["boundary_events"]
    assert null_known[2]["boundary_known"] == original[2]["boundary_known"]
    assert null_known[3]["boundary_known"] == original[3]["boundary_known"]
    assert unknown[3]["boundary_known"] == [False, False, False]
    assert result["source"]["rows"] == 5
    assert "/home/" not in (tmp_path / "out/receipt.json").read_text()
    metadata = [json.loads(line) for line in (tmp_path / "out/unknown_boundary.metadata.jsonl").read_text().splitlines()]
    assert metadata[1]["sentinel_excluded"] is True
    assert metadata[0]["events_after"] == [None, None, None, None]


def test_no_event_rows_are_exactly_unchanged_in_position_and_type_arms(tmp_path):
    build(source(tmp_path), tmp_path / "out")
    original = rows(source(tmp_path))[2]
    for name in ("shifted_position", "type_swap"):
        assert rows(tmp_path / f"out/{name}.jsonl")[2] == original


def test_build_is_deterministic_and_fail_closed_on_existing_outputs(tmp_path):
    panel = source(tmp_path)
    build(panel, tmp_path / "out1")
    build(panel, tmp_path / "out2")
    for name in ("shifted_position", "shifted_position.metadata", "type_swap", "type_swap.metadata", "unknown_boundary", "unknown_boundary.metadata", "null_known_true", "null_known_true.metadata"):
        assert (tmp_path / f"out1/{name}.jsonl").read_bytes() == (tmp_path / f"out2/{name}.jsonl").read_bytes()
    assert (tmp_path / "out1/receipt.json").read_bytes() == (tmp_path / "out2/receipt.json").read_bytes()
    with pytest.raises(FileExistsError):
        build(panel, tmp_path / "out1")


def test_invalid_inputs_are_rejected(tmp_path):
    panel = source(tmp_path)
    data = rows(panel)
    data[0]["boundary_events"][1] = "question"
    panel.write_text("".join(json.dumps(x) + "\n" for x in data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown boundary"):
        build(panel, tmp_path / "out")
    data[0]["boundary_events"][1] = "minor"
    data[0]["ipa"] = None
    panel.write_text("".join(json.dumps(x) + "\n" for x in data), encoding="utf-8")
    with pytest.raises(ValueError, match="IPA"):
        build(panel, tmp_path / "out2")

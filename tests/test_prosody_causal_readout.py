from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from experiments.prosody.run_causal_readout import (
    expected_internal,
    identity,
    local_pause,
    localization_delta,
    mean_delta,
    measure,
    pair_summary,
    seed_variation,
    sidecar,
    direct_unknown_known_summary,
    validate_matched_contract,
)


def record(frames: int, duration: float = 1.0, valid: bool = True):
    metric = {"valid": valid, "duration_s": duration, "active_s_est": duration * .7,
              "trail_s_est": .2, "pause_count_40ms": 1, "pause_count_160ms": 1,
              "max_pause_s": .2, "pause_centres_160_active": [.5]}
    return {"record": {"frames": frames}, "metric": metric,
            "eval": {"ipa": "a b", "boundary_events": [None, "major"],
                     "boundary_known": [True, True], "language": "en", "prompt_audio": "p.wav",
                     "speaker": "s", "audio": "a.wav", "duration": 1.0, "split": "dev"}}


def test_mean_delta_does_not_turn_abstentions_into_zeroes():
    a, b = record(10, 2.0), record(10, 1.0)
    missing, base = record(0, 0.0, False), record(10, 1.0)
    out = mean_delta([(a, b), (missing, base)], "duration_s")
    assert out == {"attempted": 2, "valid": 1, "abstained": 1,
                   "mean_arm_minus_baseline": 1.0, "median_arm_minus_baseline": 1.0,
                   "mean_abs_delta": 1.0, "median_abs_delta": 1.0}


def test_active_internal_boundaries_exclude_final_boundary():
    row = {"ipa": "a b c", "boundary_events": [None, "minor", "major"]}
    assert expected_internal(row) == [(1, "minor", 2 / 3)]


def test_local_pause_is_active_span_heuristic():
    row = {"eval": {"ipa": "a b c", "boundary_events": [None, "minor", "major"]},
           "metric": {"valid": True, "pause_centres_160_active": [2 / 3]}}
    result = local_pause(row)
    assert result["expected_internal_boundaries"] == 1
    assert result["matched_boundary_hits"] == 1


def test_seed_variation_pairs_each_seed_against_seed_11():
    baseline = {("x", 11): {"record": {"frames": 10}, "metric": {"valid": True, "duration_s": 1.0,
                         "active_s_est": 1.0, "trail_s_est": .1, "pause_count_40ms": 0,
                         "pause_count_160ms": 0, "max_pause_s": 0.0},
                         "eval": {"ipa": "a b", "boundary_events": [None, "major"],
                                  "boundary_known": [True, True], "language": "en", "prompt_audio": "p.wav",
                                  "speaker": "s", "audio": "a.wav", "duration": 1.0, "split": "dev"}}}
    rows = {}
    for seed, duration in ((29, 1.25), (47, .75)):
        rows[("x", seed)] = {"record": {"frames": 10}, "metric": {"valid": True, "duration_s": duration,
                         "active_s_est": 1.0, "trail_s_est": .1, "pause_count_40ms": 0,
                         "pause_count_160ms": 0, "max_pause_s": 0.0},
                         "eval": {"ipa": "a b", "boundary_events": [None, "major"],
                                  "boundary_known": [True, True], "language": "en", "prompt_audio": "p.wav",
                                  "speaker": "s", "audio": "a.wav", "duration": 1.0, "split": "dev"}}
    out = seed_variation(rows, baseline)
    assert out["29"]["deltas"]["duration_s"]["mean_arm_minus_baseline"] == .25
    assert out["47"]["deltas"]["duration_s"]["mean_arm_minus_baseline"] == -.25


def test_sidecar_rejects_duplicate_filename(tmp_path: Path):
    path = tmp_path / "m.jsonl"
    row = {"filename": "x", "source_row_index": 0}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    try:
        sidecar(path)
    except RuntimeError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate sidecar filename was accepted")


def test_localization_excludes_shift_noop_and_reports_pause_denominators():
    arm = record(10)
    base = record(10)
    arm["eval"] = {**arm["eval"], "ipa": "a b c", "boundary_events": [None, "major", "major"]}
    base["eval"] = {**base["eval"], "ipa": "a b c", "boundary_events": [None, "major", "major"]}
    meta = {"source_stratum": "internal_and_final", "shift_applied": False,
            "events_after": [None, "major", "major"], "known_after": [True, True]}
    result = localization_delta([(arm, base, meta)], "shifted_position")
    assert result["target_rows"] == 1
    assert result["effect_rows"] == 0
    assert result["shift_noop_internal_rows_excluded"] == 1
    assert result["attempted_boundaries"] == 1
    assert result["effect_boundaries"] == 0
    assert result["shift_noop_internal_boundaries_excluded"] == 1
    assert result["paired_pause_boundaries"] == 0
    assert result["abstained_boundaries"] == 0


def test_localization_uses_word_index_for_forward_and_wrap_shift():
    def one(events, shifted, base_center, arm_center, expected_sign):
        arm = record(10); base = record(10)
        base["eval"] = {**base["eval"], "ipa": "a b c d", "boundary_events": events,
                         "boundary_known": [True, True, True, True]}
        arm["eval"] = {**base["eval"], "boundary_events": shifted}
        base["metric"]["pause_centres_160_active"] = [base_center]
        arm["metric"]["pause_centres_160_active"] = [arm_center]
        result = localization_delta([(arm, base, {"source_stratum": "internal_and_final", "shift_applied": True,
                                                   "events_after": shifted, "known_after": [True, True, True, True]})],
                                    "shifted_position")
        assert result["direction_aligned_boundary_count"] == 1
        assert result["position_2x2_interaction"] == pytest.approx(2.0)
        assert result["position_2x2_distance_interaction"] == pytest.approx(-.5 if expected_sign > 0 else -1.0)
        assert result["paired_distance_rows"] == 1

    one(["major", None, None, "major"], [None, "major", None, "major"], .25, .5, +1)  # word 0 -> 1
    one([None, None, "major", "major"], ["major", None, None, "major"], .75, .25, -1)  # word 2 -> 0


def test_distance_interaction_excludes_arm_only_pause_rows():
    arm = record(10); base = record(10)
    events = ["major", None, "major"]
    arm["eval"] = {**arm["eval"], "ipa": "a b c", "boundary_events": events,
                    "boundary_known": [True, True, True]}
    base["eval"] = {**arm["eval"]}
    arm["metric"]["pause_centres_160_active"] = [.5]
    base["metric"]["pause_centres_160_active"] = []
    result = localization_delta([(arm, base, {"source_stratum": "internal_and_final", "shift_applied": True,
                                               "events_after": [None, "major", "major"],
                                               "known_after": [True, True, True]})], "shifted_position")
    assert result["paired_distance_rows"] == 0
    assert result["arm_only_pause_rows"] == 1
    assert result["position_2x2_distance_interaction"] is None


def test_measure_reports_valid_audio_and_local_rms(tmp_path: Path):
    path = tmp_path / "x.wav"
    audio = np.concatenate([np.zeros(1600), np.ones(3200, dtype=np.float32) * .2, np.zeros(1600)])
    sf.write(path, audio, 16000)
    result = measure(path)
    assert result["valid"] is True
    assert result["duration_s"] == pytest.approx(.4)
    assert result["trail_s_est"] > 0


def test_identity_shape_mismatch_is_not_reported_as_zero(tmp_path: Path):
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir(); b_dir.mkdir()
    sf.write(a_dir / "x.wav", np.ones(1600, dtype=np.float32), 16000)
    sf.write(b_dir / "x.wav", np.ones(800, dtype=np.float32), 16000)
    a = {"record": {"_run_dir": str(a_dir), "wav_file": "x.wav"}}
    b = {"record": {"_run_dir": str(b_dir), "wav_file": "x.wav"}}
    result = identity(a, b)
    assert result == {"identical": False, "max_abs_diff": None}


def test_pair_summary_does_not_vacuously_pass_without_identity_controls(tmp_path: Path):
    baseline = record(10)
    arm = record(10)
    baseline["eval"] = {**baseline["eval"], "boundary_events": [None, "major"]}
    arm["eval"] = {**arm["eval"], "boundary_events": [None, "minor"]}
    metadata = tmp_path / "type_swap.metadata.jsonl"
    metadata.write_text(json.dumps({"filename": "x", "source_stratum": "final_only",
                                    "event_types_before": ["major"], "events_before": [None, "major"],
                                    "known_before": [True, True], "events_after": [None, "minor"],
                                    "known_after": [True, True], "sentinel_excluded": False}) + "\n", encoding="utf-8")
    result = pair_summary("type_swap", {("x", 11): arm}, {("x", 11): baseline}, metadata)
    assert result["sample_identity_control"]["n"] == 0
    assert result["sample_identity_control_pass"] is False


def test_unknown_known_direct_comparison_is_paired_by_stratum(tmp_path: Path):
    unknown = record(10); known = record(10)
    unknown["eval"] = {**unknown["eval"], "boundary_events": [None, None], "boundary_known": [False, False]}
    known["eval"] = {**known["eval"], "boundary_events": [None, None], "boundary_known": [True, True]}
    metadata = tmp_path / "unknown.metadata.jsonl"
    metadata.write_text(json.dumps({"filename": "x", "source_stratum": "no_event",
                                    "events_before": [None, None], "known_before": [True, True],
                                    "events_after": [None, None], "known_after": [False, False],
                                    "sentinel_excluded": False}) + "\n", encoding="utf-8")
    result = direct_unknown_known_summary({("x", 11): unknown}, {("x", 11): known}, metadata)
    assert result["by_stratum"]["no_event"]["n"] == 1


def test_seed_variation_rejects_manifest_mismatch():
    baseline = {("x", 11): record(10)}
    arm = record(10)
    arm["eval"] = {**arm["eval"], "language": "it"}
    with pytest.raises(RuntimeError, match="manifest mismatch"):
        seed_variation({("x", 29): arm}, baseline)


def test_matched_contract_requires_ema_typed_and_equal_decoder():
    def result(weights="ema", mode="typed", cfg=2.0):
        return {"contract": {"checkpoint": {"sha256": "a" * 64, "weights": weights},
                             "boundary": {"mode": mode, "receipt_sha256": "b" * 64}},
                "effective_config": {"cfg": cfg, "temp": .3, "eos_threshold": -1.,
                                     "eos_countdown": 1, "max_frames": 240, "voice_sec": 5., "n_steps": 1,
                                     "lang_modes": ["true"]}}
    assert validate_matched_contract(result(), result(), "arm")["checkpoint_sha256"] == "a" * 64
    with pytest.raises(RuntimeError, match="not an EMA"):
        validate_matched_contract(result(), result(weights="raw"), "arm")

"""Prompt-contract regression cases for the full-checkpoint evaluator (pure Python, no torch)."""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("eval_upb_native", Path(__file__).parents[1] / "scripts" / "eval_upb_native.py")
ev = importlib.util.module_from_spec(spec)
sys.modules["eval_upb_native"] = ev
spec.loader.exec_module(ev)


def row(name, audio, ipa, speaker="s1", **kw):
    return {"filename": name, "audio": audio, "ipa": ipa, "language": "hi", "speaker": speaker, **kw}


def test_intervention_pair_never_prompts_itself():
    # 2026-12-06 defect: base / replace rows share one recording; the old mate rule (different filename only)
    # fed the target recording as the voice prompt.
    rows = [row("u__base", "/d/u.wav", "a ɖ a"), row("u__replace", "/d/u.wav", "a d a")]
    kept, skipped = ev.assign_prompts(rows)
    assert kept == [] and skipped == {"no_independent_mate": 2}


def test_explicit_prompt_equal_to_target_is_rejected():
    kept, skipped = ev.assign_prompts([row("u", "/d/u.wav", "a", prompt_audio="/d/u.wav")])
    assert kept == [] and skipped == {"prompt_is_target_recording": 1}


def test_self_split_must_not_overlap():
    ok = row("u", "/d/t/u.wav", "a", prompt_audio="/d/p/u.wav", self_prompt=True,
             split={"prompt_s": 4.0, "target_start_s": 4.3})
    bad = row("v", "/d/t/v.wav", "a", prompt_audio="/d/p/v.wav", self_prompt=True,
              split={"prompt_s": 4.0, "target_start_s": 3.0})
    kept, skipped = ev.assign_prompts([ok, bad])
    assert [k["prompt_policy"] for k in kept] == ["self_split"] and skipped == {"self_prompt_overlaps_target": 1}


def test_mate_needs_other_recording_and_other_text():
    rows = [row("a", "/d/a.wav", "x y"), row("b", "/d/b.wav", "x y"), row("c", "/d/c.wav", "z")]
    kept, _ = ev.assign_prompts(rows)
    by = {k["filename"]: k for k in kept}
    assert by["a"]["prompt_audio"] == "/d/c.wav" and by["b"]["prompt_audio"] == "/d/c.wav"
    assert by["c"]["prompt_audio"] in ("/d/a.wav", "/d/b.wav")
    assert all(k["prompt_policy"] == "speaker_mate" for k in kept)


def test_prompt_with_same_text_is_rejected():
    kept, skipped = ev.assign_prompts([row("u", "/d/u.wav", "a b", prompt_audio="/d/w.wav", prompt_ipa="a b")])
    assert kept == [] and skipped == {"prompt_shares_target_text": 1}


def test_choose_rows_is_deterministic_and_bounded():
    rows = [row(f"r{i}", f"/d/{i}.wav", "a", duration=3.0 + i % 3) for i in range(20)] + [row("long", "/d/l.wav", "a", duration=40.0)]
    a = ev.choose_rows(rows, {"hi"}, 5, 1.5, 14.0)
    assert len(a) == 5 and a == ev.choose_rows(list(reversed(rows)), {"hi"}, 5, 1.5, 14.0)
    assert all(r["filename"] != "long" for r in ev.choose_rows(rows, set(), 0, 1.5, 14.0))


def test_mates_come_from_the_whole_pool():
    # smoke 2026-12-09: with 2 rows per language every multi-speaker row was skipped, because mates were
    # searched only among the selected rows.
    pool = [row("a", "/d/a.wav", "x"), row("b", "/d/b.wav", "y")]
    kept, skipped = ev.assign_prompts(pool[:1], pool=pool)
    assert kept[0]["prompt_audio"] == "/d/b.wav" and skipped == {}


def test_legacy_featurizer_is_not_passed_boundary_keyword_when_absent():
    class Legacy:
        def featurize_texts(self, texts, languages=None):
            return (texts, languages)
        def encode_texts(self, texts, languages=None):
            return (texts, languages)

    assert ev.featurize_for_generation(Legacy(), "a", "en") == (["a"], ["en"])
    assert ev.encode_for_generation(Legacy(), "a", "en") == (["a"], ["en"])


def test_typed_featurizer_forwards_events_and_known_state():
    class Native:
        def featurize_texts(self, texts, languages=None, boundary_events=None, boundary_known=None):
            return {"texts": texts, "events": boundary_events, "known": boundary_known}
        def encode_texts(self, texts, languages=None, boundary_events=None, boundary_known=None):
            return (texts, boundary_events, boundary_known)

    native = Native()
    events, known = [None, "minor"], [True, True]
    assert ev.featurize_for_generation(native, "a b", "en", events, known)["known"] == [known]
    assert ev.encode_for_generation(native, "a b", "en", events, known)[2] == [known]


def test_partial_boundary_arguments_fail_closed():
    class Native:
        def featurize_texts(self, *args, **kwargs):
            raise AssertionError("must reject before calling the encoder")
        def encode_texts(self, *args, **kwargs):
            raise AssertionError("must reject before calling the encoder")

    import pytest
    with pytest.raises(ValueError, match="supplied together"):
        ev.featurize_for_generation(Native(), "a", "en", [None], None)
    with pytest.raises(ValueError, match="supplied together"):
        ev.encode_for_generation(Native(), "a", "en", None, [False])


def test_typed_panel_validation_fails_before_a_late_row_can_generate():
    class Native:
        def featurize_texts(self, texts, languages=None, boundary_events=None, boundary_known=None):
            if boundary_events[0][1] == "bad":
                raise ValueError("bad event")
            return {"stats": {}}

    rows = [{"filename": "ok", "ipa": "a b", "boundary_events": [None, "minor"],
             "boundary_known": [True, True]},
            {"filename": "late", "ipa": "a b", "boundary_events": None, "boundary_known": None}]
    import pytest
    with pytest.raises(ev.ContractViolation, match="late"):
        ev.validate_typed_panel(Native(), rows)


def test_typed_panel_runs_the_encoder_probe_on_punctuation_only_boundary():
    class Native:
        def featurize_texts(self, texts, languages=None, boundary_events=None, boundary_known=None):
            if texts[0] == "a ,":
                raise ValueError("no phonetic word-final token")
            return {"stats": {}}

    import pytest
    rows = [{"filename": "punct", "ipa": "a ,", "boundary_events": [None, "minor"],
             "boundary_known": [True, True]}]
    with pytest.raises(ev.ContractViolation, match="punct"):
        ev.validate_typed_panel(Native(), rows)


def test_typed_panel_rejects_empty_and_all_null_panels():
    class Native:
        def featurize_texts(self, texts, languages=None, boundary_events=None, boundary_known=None):
            return {"stats": {}}

    import pytest
    with pytest.raises(ev.ContractViolation, match="no non-null"):
        ev.validate_typed_panel(Native(), [])
    with pytest.raises(ev.ContractViolation, match="no non-null"):
        ev.validate_typed_panel(Native(), [{"filename": "a", "ipa": "a", "boundary_events": [None],
                                           "boundary_known": [False]}])
    with pytest.raises(ev.ContractViolation, match="empty IPA"):
        ev.validate_typed_panel(Native(), [{"filename": "a", "ipa": None, "boundary_events": ["minor"],
                                           "boundary_known": [True]}])


# --- journalled resume and lane yield (2026-12-09: a readout was killed by its time limit while generating) ---

def _journal(tmp_path, fp, entries):
    import hashlib
    import json
    (tmp_path / "wav").mkdir(exist_ok=True)
    lines = [json.dumps({"fingerprint": fp}), json.dumps({"session": 1})]
    for cond, name, seed, payload in entries:
        rel = f"wav/{cond}__{name}__s{seed}.wav"
        (tmp_path / rel).write_bytes(payload)
        lines.append(json.dumps({"record": {"condition": cond, "filename": name, "seed": seed, "wav_file": rel},
                                 "trace": None, "wav_sha256": hashlib.sha256(payload).hexdigest()}))
    j = tmp_path / "records.partial.jsonl"
    j.write_text("\n".join(lines) + "\n")
    return j


def test_journal_reuses_only_verified_audio(tmp_path):
    fp = {"a": 1}
    j = _journal(tmp_path, fp, [("upb_true_cfg2", "x.wav", 11, b"one"), ("upb_true_cfg2", "y.wav", 11, b"two")])
    (tmp_path / "wav/upb_true_cfg2__y.wav__s11.wav").write_bytes(b"altered")
    with j.open("a") as f:
        f.write('{"record": {"condition": "upb_true_cfg2", "filena')          # torn last line of a killed run
    done, sessions = ev.load_journal(j, fp, tmp_path)
    assert sorted(done) == [("upb_true_cfg2", "x.wav", 11)] and sessions == 1


def test_journal_of_other_settings_is_refused(tmp_path):
    import pytest
    j = _journal(tmp_path, {"temp": 0.3}, [("upb_true_cfg2", "x.wav", 11, b"one")])
    with pytest.raises(SystemExit, match="different settings"):
        ev.load_journal(j, {"temp": 0.7}, tmp_path)


def test_lane_busy_needs_fresh_running_matching_entry(tmp_path):
    import json
    import os
    hb = tmp_path / "heartbeat.json"
    hb.write_text(json.dumps({"state": "RUNNING", "entry": "R9b-W2-FLAT-EVAL-FINAL-RAW"}))
    assert ev.lane_busy([hb], r"-EVAL-|SELECT")
    assert not ev.lane_busy([hb], r"SELECT")
    hb.write_text(json.dumps({"state": "IDLE", "entry": "R9b-W2-FLAT-EVAL-FINAL-RAW"}))
    assert not ev.lane_busy([hb], r"-EVAL-")
    hb.write_text(json.dumps({"state": "RUNNING", "entry": "R9b-W2-FLAT-EVAL-FINAL-RAW"}))
    os.utime(hb, (0, 0))                                                         # a dead worker must not block
    assert not ev.lane_busy([hb], r"-EVAL-")
    assert not ev.lane_busy([tmp_path / "missing.json"], r".")

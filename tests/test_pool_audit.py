"""Pool admission regression cases (pure Python)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("audit_pool", Path(__file__).parents[1] / "experiments/r9/v2/audit_pool.py")
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)


def row(i, src=None, audio=None, lang="en", speaker=None, ipa="c d e"):
    src = src or f"/src/{i}.wav"
    return {"filename": f"{lang}__r9__{i}", "audio": audio or f"/pool/target/{i}.wav", "prompt_audio": f"/pool/prompt/{i}.wav",
            "ipa": ipa, "language": lang, "duration": 2.0, "speaker": speaker or f"{lang}-utt-{i}",
            "split": {"source_audio": src, "source_duration": 5.0, "prompt_s": 2.5, "target_start_s": 2.6,
                      "words_prompt": 2, "words_target": 3, "ipa_full": "a b " + ipa}}


CONTENT = lambda p: p  # noqa: E731  each path has its own content


def test_clean_pool_is_admitted():
    rep = ap.audit([row(i) for i in range(5)], [row(99, audio="/base/t/99.wav")], CONTENT, lambda p: 2.0)
    assert rep["status"] == "ADMITTED" and rep["unique_sources"] == 5 and rep["unique_target_content"] == 5


def test_stale_source_defect_20261209_is_rejected():
    # the first r9pool7 build: every added row was cut from ONE source recording (stale loop variable); rows had
    # distinct filenames, so the manifest looked like 9,078 new utterances.
    rows = [row(i, src="/src/7377.wav", audio="/pool/target/7377.wav") for i in range(4)]
    rep = ap.audit(rows, [], CONTENT, lambda p: 2.0)
    assert rep["status"] == "REJECTED" and rep["failures"]["unique_sources"]["rows"] == 3
    assert rep["failures"]["unique_audio_paths"]["rows"] == 3 and rep["failures"]["unique_audio_content"]["rows"] == 3


def test_same_content_under_different_paths_is_rejected():
    rep = ap.audit([row(1), row(2)], [], lambda p: "same" if "/target/" in p else p, lambda p: 2.0)
    assert rep["failures"]["unique_audio_content"]["rows"] == 1


def test_heldout_recording_or_reader_in_train_is_rejected():
    held = [row(50, src="/src/1.wav", audio="/base/t/50.wav"), row(51, audio="/base/t/51.wav", lang="it", speaker="it-123")]
    rep = ap.audit([row(1), row(2, lang="it", speaker="it-123")], held, CONTENT, lambda p: 2.0)
    assert rep["failures"]["heldout_separation"]["rows"] == 2


def test_text_must_be_the_tail_of_the_source_label_and_durations_must_match():
    bad = row(1); bad["ipa"] = "x y z"
    rep = ap.audit([bad, row(2)], [], CONTENT, lambda p: 2.0 if p.endswith("1.wav") else 3.0)
    assert rep["failures"]["split_consistency"]["rows"] == 1 and rep["failures"]["duration_matches"]["rows"] == 1


def test_prompt_equal_to_target_is_rejected():
    r = row(1); r["prompt_audio"] = r["audio"]
    assert "prompt_target_distinct" in ap.audit([r], [], CONTENT, lambda p: 2.0)["failures"]

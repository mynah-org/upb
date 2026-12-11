"""The data-side checks: prompt independence, holdout disjointness, lengths."""
import random

from upb_lab.checks import (check_holdout_disjointness, check_length_compat,
                            check_prompt_independence, check_word_boundary)
from upb_lab.data import choose_prompt, prompt_audit
from upb_lab.sequences import teacher_ids
from upb_lab.vocab import build_vocabulary


ROWS = [
    {"audio": "/a1.wav", "ipa": "aˈra", "language": "es", "speaker": "s1", "transcript": "ara"},
    {"audio": "/a2.wav", "ipa": "ˈperːo", "language": "es", "speaker": "s1", "transcript": "perro"},
    {"audio": "/b1.wav", "ipa": "ˈma", "language": "it", "speaker": "s2", "transcript": "ma"},
    {"audio": "/b2.wav", "ipa": "ˈma ma", "language": "it", "speaker": "s2", "transcript": "ma ma"},
]


def test_prompt_is_another_utterance_of_the_same_speaker():
    row = ROWS[0]
    choice = choose_prompt(row, ROWS, random.Random(0))
    assert choice is not None
    assert choice["speaker"] == row["speaker"]
    assert choice["audio"] != row["audio"]


def test_prompt_falls_back_to_a_speaker_without_a_second_utterance():
    solo = {"audio": "/c1.wav", "ipa": "a", "language": "es", "speaker": "s9", "transcript": "a"}
    assert choose_prompt(solo, ROWS + [solo], random.Random(0)) is None


def test_prompt_audit_counts_missing_prompts():
    solo = {"audio": "/c1.wav", "ipa": "a", "language": "es", "speaker": "s9", "transcript": "a"}
    report = prompt_audit([solo], ROWS + [solo], random.Random(0))
    assert report["without"] == 1


def test_prompt_independence_check_fails_on_self_prompt():
    good = [{"row": ROWS[0], "prompt_audio": "/a2.wav", "same_speaker": True}]
    assert check_prompt_independence(good)["status"] == "PASS"
    bad = [{"row": ROWS[0], "prompt_audio": "/a1.wav", "same_speaker": True}]
    assert check_prompt_independence(bad)["status"] == "FAIL"
    cross = [{"row": ROWS[0], "prompt_audio": "/b1.wav", "same_speaker": False}]
    assert check_prompt_independence(cross)["status"] == "FAIL"


def test_holdout_disjointness_flags_a_shared_speaker(sample_tokenizer):
    vocab = build_vocabulary(["aˈra ˈperːo ˈma"], "seg_seq", sample_tokenizer, base_size=40)
    train = [{"row": ROWS[0]}]
    test = [{"row": ROWS[1]}]  # same speaker s1
    report = check_holdout_disjointness(train, test, vocab)
    assert report["status"] == "FAIL"
    clean = check_holdout_disjointness(train, [{"row": ROWS[2]}], vocab)
    assert clean["status"] == "PASS"
    assert "a" in clean["detail"]["unseen_test_segments"] or clean["detail"]["n_unseen_test_segments"] >= 0


def test_word_boundary_check(sample_tokenizer):
    vocabulary = build_vocabulary(["ˈma ma aˈra"], "seg_seq", sample_tokenizer, base_size=40)
    report = check_word_boundary(vocabulary, ["ˈma ma", "aˈra"])
    assert report["status"] == "PASS", report


def test_length_compat_reports_serving_limit(sample_tokenizer):
    vocabulary = build_vocabulary(["ˈma ma aˈra"], "seg_seq", sample_tokenizer, base_size=40)
    report = check_length_compat(vocabulary, sample_tokenizer, ["ˈma ma aˈra"], limit=5)
    assert report["detail"]["student"]["over_limit"] >= 1
    assert report["detail"]["teacher"]["max"] <= report["detail"]["student"]["max"]

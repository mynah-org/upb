"""Run: python3 -m pytest -q reviews/20261228_cont/eosfix/test_splits.py"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splits as sp


def groups():
    out = []
    for utt, spk in [("u1", "S1"), ("u2", "S1"), ("u3", "S2"),
                     ("u4", "S2"), ("u5", "S3"), ("u6", "S3")]:
        out.append(sp.UtteranceGroup(
            utt, spk, n_frames=4,
            frame_ids=tuple(f"{utt}:{i}" for i in range(4))))
    return out


def test_held_out_expands_by_speaker_and_keeps_all_frames_together():
    r = sp.split_by_held_out(groups(), test_utterance_ids=["u3"])
    assert set(r.test_utterance_ids) == {"u3", "u4"}  # speaker S2 expansion
    assert set(r.train_utterance_ids) == {"u1", "u2", "u5", "u6"}
    assert not (set(r.train_speaker_ids) & set(r.test_speaker_ids))
    # every frame of a held-out utterance is on the test side only
    test_frames = {f for g in r.test for f in g.frame_ids}
    train_frames = {f for g in r.train for f in g.frame_ids}
    assert not (test_frames & train_frames)
    assert {f"u3:{i}" for i in range(4)} <= test_frames


def test_deterministic_split_reproducible_and_disjoint():
    a = sp.deterministic_group_split(groups(), test_fraction=0.17, seed=11)
    b = sp.deterministic_group_split(groups(), test_fraction=0.17, seed=11)
    assert a.test_utterance_ids == b.test_utterance_ids
    assert a.train_utterance_ids == b.train_utterance_ids
    sp.assert_disjoint(a.train, a.test)  # must not raise
    # speaker-first selection (Neon round-3): fraction 0.34 takes whole
    # speakers until >=3 test utterances (2 speakers, 4 utts here) and
    # must NOT empty the train side; a fraction consuming every
    # speaker (0.9 -> target 6 of 6) fails closed instead.
    r = sp.deterministic_group_split(groups(), test_fraction=0.34, seed=11)
    assert len(r.test_speaker_ids) == 2 and len(r.train_speaker_ids) == 1
    sp.assert_disjoint(r.train, r.test)
    with pytest.raises(sp.SplitError):
        sp.deterministic_group_split(groups(), test_fraction=0.9, seed=11)


def test_interleaved_frame_split_impossible_and_detected():
    public = [n for n in dir(sp) if not n.startswith("_")]
    assert not any("interleav" in n or "frame_split" in n for n in public)
    # hand-built even/odd frame split of ONE utterance (the old defect):
    train = [sp.UtteranceGroup("u1", "S1", n_frames=2, frame_ids=("u1:0", "u1:2"))]
    test = [sp.UtteranceGroup("u1", "S1", n_frames=2, frame_ids=("u1:1", "u1:3"))]
    with pytest.raises(sp.SplitError):
        sp.assert_disjoint(train, test)
    # speaker overlap across different utterances is also rejected:
    with pytest.raises(sp.SplitError):
        sp.assert_disjoint([sp.UtteranceGroup("u1", "S1", 1, ("u1:0",))],
                           [sp.UtteranceGroup("u2", "S1", 1, ("u2:0",))])


def test_speaker_first_split_avoids_birthday_collapse():
    # Neon round-3 regression: 20 speakers x 10 utts at fraction 0.2 used
    # to nominate 40 utterances first, expand to ~87-100% of speakers,
    # and crash/degenerate. Speaker-first picks ~4 speakers (40 utts).
    many = [sp.UtteranceGroup(f"u{s}_{i}", f"S{s}")
            for s in range(20) for i in range(10)]
    r = sp.deterministic_group_split(many, test_fraction=0.2, seed=3)
    assert 1 <= len(r.test_speaker_ids) <= 8
    assert 0.15 <= len(r.test) / len(many) <= 0.30
    sp.assert_disjoint(r.train, r.test)


def test_text_id_overlap_rejected():
    train = [sp.UtteranceGroup("u1", "S1", text_id="txtA")]
    test = [sp.UtteranceGroup("u2", "S2", text_id="txtA")]
    with pytest.raises(sp.SplitError):
        sp.assert_disjoint(train, test)


def test_unknown_and_duplicate_inputs_fail_closed():
    with pytest.raises(sp.SplitError):
        sp.split_by_held_out(groups(), test_utterance_ids=["nope"])
    with pytest.raises(sp.SplitError):
        sp.split_by_held_out(groups() + [groups()[0]], test_speaker_ids=["S1"])
    with pytest.raises(sp.SplitError):
        sp.UtteranceGroup("uX", "", n_frames=1)
    with pytest.raises(sp.SplitError):
        sp.split_by_held_out(groups())  # nothing held out

"""Run: python3 -m pytest -q reviews/20261228_cont/eosfix/test_causal_labels.py

Regression core: the offline whole-file speech_bounds-style A label
(built here in the test, from the FINAL speech end) differs from the
causal A label exactly on the long internal pause -- the offline form
leaks C into A. The causal builder must never use a global end.
"""
import inspect
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import causal_labels as cl

# speech, speech, 4-frame internal pause, speech, speech, terminal silence
ENERGY = np.array([1., 1., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0.])
SEGMENTS = [(0, 2, 0), (6, 8, 1)]  # unit0, pause, unit1 completes at frame 7


def labels():
    return cl.build_causal_end_labels(ENERGY, energy_threshold=0.5, tail_k=3,
                                      segments=SEGMENTS, n_target=2)


def offline_speech_bounds_a(energy, thr, tail_k):
    """Whole-file offline form (test-only, DO NOT USE for training):
    A counted only after the FINAL speech frame of the whole file."""
    speech = energy > thr
    final_end = int(np.max(np.where(speech)[0])) + 1  # global lookahead
    age = np.zeros(len(energy), dtype=int)
    for t in range(final_end, len(energy)):
        if not speech[t]:
            age[t] = age[t - 1] + 1 if t > final_end else 1
    return age >= tail_k


def test_causal_a_fires_in_internal_pause_and_terminal_silence():
    lab = labels()
    assert lab["silence_age"].tolist() == [0, 0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 4]
    assert lab["A"].tolist() == [False] * 4 + [True, True] + [False] * 4 + [True, True]
    assert lab["C"].tolist() == [False] * 7 + [True] * 5
    assert lab["END"].tolist() == [False] * 10 + [True, True]


def test_offline_final_end_a_leaks_c_and_differs():
    lab = labels()
    off = offline_speech_bounds_a(ENERGY, 0.5, 3)
    assert off.tolist() == [False] * 10 + [True, True]
    assert not np.array_equal(off, lab["A"])
    # differs exactly on the internal-pause tail frames 4,5 (C=0 there)
    assert np.where(off != lab["A"])[0].tolist() == [4, 5]
    # offline A implies C (leak); causal A has genuine C=0,A=1 frames
    assert np.all(lab["C"][off])
    assert np.any(lab["A"] & ~lab["C"])


def test_causal_labels_invariant_to_future_truncation():
    full = labels()
    # A (energy-only) is invariant at every prefix length
    for t in range(1, len(ENERGY) + 1):
        pre_a = cl.causal_a_label(ENERGY[:t], energy_threshold=0.5, tail_k=3)
        assert np.array_equal(pre_a, full["A"][:t])
    # C is invariant once its segments lie inside the prefix (t>=8);
    # shorter prefixes reject out-of-range segments (fail closed above)
    for t in range(8, len(ENERGY) + 1):
        pre = cl.build_causal_end_labels(ENERGY[:t], energy_threshold=0.5,
                                         tail_k=3, segments=SEGMENTS, n_target=2)
        assert np.array_equal(pre["A"], full["A"][:t])
        assert np.array_equal(pre["C"], full["C"][:t])


def test_builder_rejects_global_end_of_speech_by_construction():
    for fn in (cl.build_causal_end_labels, cl.causal_a_label, cl.silence_age):
        names = list(inspect.signature(fn).parameters)
        assert not any(any(k in n for k in ("global", "final", "bounds", "whole"))
                       for n in names), (fn.__name__, names)
    with pytest.raises(TypeError):
        cl.build_causal_end_labels(ENERGY, energy_threshold=0.5, tail_k=3,
                                   segments=SEGMENTS, n_target=2,
                                   final_speech_frame=7)


def test_threshold_explicit_and_boundary_is_silent():
    with pytest.raises(TypeError):
        cl.silence_age(ENERGY)  # energy_threshold is required
    assert cl.silence_age(np.array([0.5, 0.6, 0.5]), energy_threshold=0.5).tolist() == [1, 0, 1]
    assert cl.silence_age(np.array([0., 0., 1.]), energy_threshold=0.5).tolist() == [1, 2, 0]


def test_c_credits_on_completion_frame_only_and_in_order():
    lab = labels()
    assert not lab["C"][6] and lab["C"][7]  # mid final segment: not yet
    # repeat of unit0 and a wrong (None) segment credit nothing
    C = cl.c_label_from_segments(8, [(0, 2, 0), (2, 4, 0), (4, 6, None), (6, 8, 1)],
                                 n_target=2)
    assert C.tolist() == [False] * 7 + [True]
    # out-of-order unit1 before unit0 credits nothing until replayed in order
    C2 = cl.c_label_from_segments(6, [(0, 2, 1), (2, 4, 0), (4, 6, 1)], n_target=2)
    assert C2.tolist() == [False] * 5 + [True]


def test_validation_fails_closed():
    with pytest.raises(ValueError):
        cl.causal_a_label(np.array([1., -1.]), energy_threshold=0.5, tail_k=1)
    with pytest.raises(ValueError):
        cl.c_label_from_segments(4, [(0, 3, 0), (2, 4, 1)], n_target=2)  # overlap
    with pytest.raises(ValueError):
        cl.causal_a_label(ENERGY, energy_threshold=0.5, tail_k=0)
    with pytest.raises(ValueError):
        cl.causal_a_label(np.array([[1., 0.]]), energy_threshold=0.5, tail_k=1)


def test_leading_silence_never_fires_a():
    # Neon round-3: silence_age counts leading silence, but A requires a
    # prior speech frame (leading silence is prompt padding, not ending).
    e = np.array([0., 0., 0., 1., 0., 0.])
    A = cl.causal_a_label(e, energy_threshold=0.5, tail_k=2)
    assert A.tolist() == [False, False, False, False, False, True]
    assert cl.silence_age(e, energy_threshold=0.5).tolist() == [1, 2, 3, 0, 1, 2]


def test_deleted_unit_fails_closed_unless_allow_skips():
    # Neon round-3: unit 1 dropped by the aligner must not silently stall
    # the cursor into an all-False C.
    segs = [(0, 2, 0), (2, 4, 2)]
    with pytest.raises(ValueError):
        cl.c_label_from_segments(4, segs, n_target=3)
    C = cl.c_label_from_segments(4, segs, n_target=3, allow_skips=True)
    assert C.tolist() == [False, False, False, True]

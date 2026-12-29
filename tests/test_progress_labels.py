"""Pure tests for the C2 progress-label core (upbn/progress_labels.py)."""
import numpy as np
import pytest

from upbn.progress_labels import consumed_counts, remaining_fraction, word_remaining


def test_basic_consumption_and_blanks():
    # 8 CTC frames = 2 latent frames at ratio 4; phones 0..2, blanks inherit.
    st = [-1, -1, 0, 0, 1, -1, 2, -1]
    np.testing.assert_array_equal(consumed_counts(st, 3), [1, 3])
    # frame-start semantics: frame 0 has consumed nothing yet, frame 1 starts with 1 consumed
    np.testing.assert_allclose(remaining_fraction(st, 3), [1.0, 2 / 3])


def test_silence_consumes_nothing():
    st = [-1] * 8 + [0, 1]
    np.testing.assert_array_equal(consumed_counts(st, 2), [0, 0, 2])


def test_incomplete_alignment_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        consumed_counts([0, 1, -1], 3)


def test_out_of_range_rejected():
    with pytest.raises(ValueError, match="out of range"):
        consumed_counts([0, 3], 3)
    with pytest.raises(ValueError, match="out of range"):
        consumed_counts([-2, 0], 2)


def test_empty_and_bad_args_rejected():
    with pytest.raises(ValueError, match="empty"):
        consumed_counts([], 2)
    with pytest.raises(ValueError, match="positive"):
        consumed_counts([0], 0)
    with pytest.raises(ValueError, match="positive"):
        consumed_counts([0], 1, ratio=0)


def test_ratio_variants():
    st = [0, 0, 1, 1]
    np.testing.assert_array_equal(consumed_counts(st, 2, ratio=2), [1, 2])
    np.testing.assert_array_equal(consumed_counts(st, 2, ratio=1), [1, 1, 2, 2])
    # ceil division: trailing partial latent frame still emitted
    np.testing.assert_array_equal(consumed_counts([0, 1, 1], 2, ratio=4), [2])


def test_word_remaining():
    # phones: w0=[0,1], w1=[2], w2=[3,4]
    pw = [0, 0, 1, 2, 2]
    st = [0, 1, 2, 3, 4] + [-1] * 15  # 20 CTC frames = 5 latent at ratio 4
    r = word_remaining(st, pw)
    assert r[0] == 1.0  # frame-start semantics: nothing consumed before frame 0
    assert r[1] == 0.0  # by frame 1 every word has started (all phones in frame 0's span)
    assert np.all(np.diff(r) <= 0)
    # slower alignment: word boundaries land one per latent frame (start-of-frame labels)
    st2 = [0, 1] * 2 + [2] * 4 + [3, 4] * 2
    np.testing.assert_allclose(word_remaining(st2, pw, ratio=4), [1.0, 2 / 3, 1 / 3])


def test_word_remaining_bad_map_rejected():
    with pytest.raises(ValueError, match="non-decreasing"):
        word_remaining([0, 1], [1, 0])
    with pytest.raises(ValueError, match="non-decreasing"):
        word_remaining([0, 1], [1, 1])

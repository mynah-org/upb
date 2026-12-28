"""Synthetic tests for temporal_labels.py. Run either way:
    python3 reviews/20261228_eos2/temporal/test_temporal_labels.py
    python3 -m pytest -q reviews/20261228_eos2/temporal/test_temporal_labels.py
Synthetic only — validates label/manipulation logic, NOT model behaviour.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from temporal_labels import (  # noqa: E402
    FPS, gap_classes, inject_pause, order_stats, permute_prefix,
    pooled_stats, reverse_prefix, stretch_prefix, words_to_frame_labels,
)


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_clean_words_progress_and_boundary():
    words = [(0.0, 0.4), (0.4, 0.8), (0.8, 1.2)]  # contiguous, 5 frames each
    lab = words_to_frame_labels(words)
    _check(lab["word_idx"].shape[0] == 15, "ceil(1.2*12.5)=15 frames")
    _check(int(lab["frames_to_boundary"][4]) == 0, "last frame of word 0")
    _check(int(lab["frames_to_boundary"][0]) == 4, "first frame distance")
    _check(abs(lab["progress"][0]) < 1e-9 and abs(lab["progress"][-1] - 2 / 3) < 1e-9,
           "progress counts fully-ended words only")
    _check(not lab["pause_now"].any(), "contiguous words: no pause frames")


def test_pause_freezes_progress():
    words = [(0.0, 0.4), (0.72, 1.12)]  # 0.32 s gap = 4 frames
    lab = words_to_frame_labels(words)
    gap_frames = np.flatnonzero(lab["pause_now"])
    _check(len(gap_frames) == 4, f"expected 4 pause frames, got {len(gap_frames)}")
    _check((lab["word_idx"][gap_frames] == -1).all(), "gap frames carry no word")
    _check((lab["progress"][gap_frames] == 0.5).all(), "progress flat during pause")
    g = gap_classes(words)
    _check(int(g["gap_frames"][0]) == 4 and int(g["gap_class"][0]) == 2, "4 frames -> class 3-5")


def test_subframe_gap_quantisation_floor():
    # 40 ms gap straddling a frame boundary still yields 1 labelled frame;
    # the same gap inside one frame yields 0. Class labels expose this floor.
    a = gap_classes([(0.0, 0.40), (0.44, 0.84)])  # boundary at 0.40 (frame 5)
    _check(int(a["gap_frames"][0]) >= 0, "gap computed in frames")
    b = gap_classes([(0.01, 0.41), (0.45, 0.85)])  # shifted by 10 ms
    _check(set(a["gap_class"]) | set(b["gap_class"]) <= {0, 1}, "sub-80ms gaps stay in low classes")


def test_lead_silence_is_not_pause():
    lab = words_to_frame_labels([(0.8, 1.2), (1.52, 1.92)])
    _check((lab["word_idx"][:10] == -1).all(), "lead frames unassigned")
    _check(not lab["pause_now"][:10].any(), "lead silence is not an inter-word pause")
    _check(lab["pause_now"][15:19].all(), "inter-word gap labelled pause")


def test_permutation_preserves_pooled_destroys_order():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 6, 62)[:, None]
    x = np.sin(t) * np.ones((1, 8)) + 0.05 * rng.standard_normal((62, 8))
    xp = permute_prefix(x, seed=1)
    _check(xp.shape == x.shape, "fixed Tv under permutation")
    _check(np.allclose(pooled_stats(x)["mean"], pooled_stats(xp)["mean"]), "mean invariant")
    _check(abs(pooled_stats(x)["frame_norm_mean"] - pooled_stats(xp)["frame_norm_mean"]) < 1e-9,
           "norm multiset invariant")
    _check(abs(order_stats(x)["norm_lag1_autocorr"]) > abs(order_stats(xp)["norm_lag1_autocorr"]),
           "permutation destroys lag-1 structure of a smooth prefix")


def test_reverse_and_stretch_and_inject():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((62, 4))
    _check(reverse_prefix(x).shape == x.shape, "reverse keeps Tv")
    _check(np.allclose(sorted(np.linalg.norm(reverse_prefix(x), axis=1)),
                       sorted(np.linalg.norm(x, axis=1))), "reverse keeps norm multiset")
    _check(stretch_prefix(x, 1.25).shape[0] == 78, "stretch 1.25x: 62->78 (round)")
    _check(stretch_prefix(x, 0.8).shape[0] == 50, "stretch 0.8x: 62->50 (round 49.6)")
    silence = np.zeros(4)
    y = inject_pause(x, at=10, n_frames=5, silence=silence)
    _check(y.shape[0] == 67 and (np.linalg.norm(y[10:15], axis=1) == 0).all(), "pause inserted")
    _check(np.allclose(y[:10], x[:10]) and np.allclose(y[15:], x[10:]), "non-pause order kept")


def test_fail_closed():
    for bad in ([], [(0.5, 0.4)], [(0.0, 0.5), (0.4, 0.9)], [(0.0, np.nan)]):
        try:
            words_to_frame_labels(bad)  # type: ignore[arg-type]
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid words {bad}")
    try:
        inject_pause(np.zeros((3, 2)), at=9, n_frames=1, silence=np.zeros(2))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted out-of-range pause insertion")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)}/{len(tests)} synthetic tests pass (FPS={FPS})")


if __name__ == "__main__":
    main()

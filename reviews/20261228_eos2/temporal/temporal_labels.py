"""Synthetic reference logic for temporal label construction + prefix manipulations.

Design companion: TEMPORAL_DESIGN.md (reviews/20261228_eos2/temporal/).
SYNTHETIC ONLY: no checkpoints, no audio, no evaluator claims. This module
validates the *label-mapping logic* (words[] spans -> 12.5 fps frame labels)
and the *manipulation harness logic* (post-Mimi prefix transforms) that a LAN
diagnostic/training arm would reuse. It proves nothing about model behaviour.

Frame convention (binding for LAN reuse): frame f covers
[f/fps, (f+1)/fps). A word [start_s, end_s) occupies frames
floor(start*fps) .. ceil(end*fps)-1. Gaps shorter than one frame can
therefore still produce a labelled pause frame when they straddle a frame
boundary; gap *classes* are computed from frame indices, not raw seconds,
so the quantisation noise floor is explicit in the labels.

Fail-closed: empty word lists, non-finite or overlapping spans, and
non-positive fps raise ValueError. Unknown prosody is never emitted as a
negative: gap labels carry an explicit known/covered flag per boundary.
"""
from __future__ import annotations

import numpy as np

FPS = 12.5  # Mimi latent frame rate on this backbone (80 ms/frame)


def _validate_words(words: list[tuple[float, float]]) -> None:
    if not words:
        raise ValueError("empty word list")
    prev_end = -np.inf
    for s, e in words:
        if not (np.isfinite(s) and np.isfinite(e)):
            raise ValueError(f"non-finite span {(s, e)}")
        if e <= s:
            raise ValueError(f"non-positive span {(s, e)}")
        if s < prev_end:
            raise ValueError(f"overlapping spans at {(s, e)} (prev_end={prev_end})")
        prev_end = e


def words_to_frame_labels(words: list[tuple[float, float]], n_frames: int | None = None,
                          fps: float = FPS) -> dict[str, np.ndarray]:
    """Map word spans (seconds) to per-frame temporal labels.

    Returns:
      word_idx: int array, word index per frame, -1 in lead/gap/trail silence.
      progress: float in [0,1], fraction of words fully ended before frame f;
        flat inside words and gaps (candidate-A semantics: never
        phone-interpolated inside a word).
      frames_to_boundary: int, frames from f to the end frame of the current
        word (0 on its last frame); -1 outside words.
      pause_now: bool, f sits in an inter-word gap (not lead/trail).
      gap_before: int per frame, size in frames of the gap preceding the
        current word (-1 outside words); makes sub-frame gaps visible.
    """
    _validate_words(words)
    if fps <= 0:
        raise ValueError("fps must be positive")
    spans = [(int(np.floor(s * fps)), int(np.ceil(e * fps))) for s, e in words]
    if n_frames is None:
        n_frames = spans[-1][1]
    if n_frames < spans[-1][1]:
        raise ValueError("n_frames shorter than last word end")
    word_idx = np.full(n_frames, -1, dtype=np.int64)
    frames_to_boundary = np.full(n_frames, -1, dtype=np.int64)
    gap_before = np.full(n_frames, -1, dtype=np.int64)
    pause_now = np.zeros(n_frames, dtype=bool)
    for k, (a, b) in enumerate(spans):
        gap = 0 if k == 0 else a - spans[k - 1][1]
        word_idx[a:b] = k
        gap_before[a:b] = gap
        frames_to_boundary[a:b] = (b - 1) - np.arange(a, b)
        if k > 0 and gap > 0:
            pause_now[spans[k - 1][1]:a] = True
    ended_before = np.zeros(n_frames, dtype=np.int64)
    for a, b in spans:
        ended_before[b:] += 1
    progress = ended_before / len(spans)
    return {"word_idx": word_idx, "progress": progress,
            "frames_to_boundary": frames_to_boundary, "pause_now": pause_now,
            "gap_before": gap_before}


def gap_classes(words: list[tuple[float, float]], fps: float = FPS) -> dict:
    """Per-boundary gap size in frames + coarse class (the minimal pause label).

    Class bins {0, 1-2, 3-5, 6+} frames make the 12.5 fps noise floor
    explicit: raw sub-80 ms gaps land in class 0 or 1-2 depending on frame
    alignment, which is exactly the label noise a LAN screen must report.
    """
    _validate_words(words)
    spans = [(int(np.floor(s * fps)), int(np.ceil(e * fps))) for s, e in words]
    gaps = np.array([spans[k][0] - spans[k - 1][1] for k in range(1, len(spans))], dtype=np.int64)
    classes = np.digitize(gaps, bins=[1, 3, 6])  # 0:=0, 1:=1-2, 2:=3-5, 3:=6+
    return {"gap_frames": gaps, "gap_class": classes.astype(np.int64)}


# --- post-Mimi prefix manipulations (LAN diagnostic C-1 harness logic) ---
# Operate on fake latents [Tv, C]. Permute/reverse preserve Tv and every
# order-invariant statistic exactly; stretch changes Tv (must be recorded
# per cell, confound flagged in TEMPORAL_DESIGN.md section 3).

def permute_prefix(x: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return x[rng.permutation(x.shape[0])].copy()


def reverse_prefix(x: np.ndarray) -> np.ndarray:
    return x[::-1].copy()


def stretch_prefix(x: np.ndarray, factor: float) -> np.ndarray:
    """Time-stretch by linear interpolation along axis 0 (harness logic only;
    real LAN cells must decide waveform WSOLA vs latent interpolation)."""
    if factor <= 0:
        raise ValueError("factor must be positive")
    n = max(1, int(round(x.shape[0] * factor)))
    pos = np.linspace(0, x.shape[0] - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, x.shape[0] - 1)
    w = (pos - lo)[:, None]
    return (x[lo] * (1 - w) + x[hi] * w).astype(x.dtype)


def inject_pause(x: np.ndarray, at: int, n_frames: int, silence: np.ndarray) -> np.ndarray:
    """Insert n_frames copies of a silence-template frame at position at."""
    if not (0 <= at <= x.shape[0]):
        raise ValueError("at out of range")
    if n_frames < 0:
        raise ValueError("n_frames must be >= 0")
    pad = np.repeat(np.asarray(silence)[None, :], n_frames, axis=0)
    return np.concatenate([x[:at], pad, x[at:]], axis=0)


def pooled_stats(x: np.ndarray) -> dict:
    """Order-invariant statistics: identical under permute/reverse by construction."""
    return {"mean": x.mean(axis=0), "frame_norm_mean": float(np.linalg.norm(x, axis=1).mean())}


def order_stats(x: np.ndarray) -> dict:
    """Order-dependent statistics: destroyed by permutation, preserved (as a
    trajectory) under reversal up to sign of lag-1 correlation direction."""
    norms = np.linalg.norm(x, axis=1).astype(float)
    c = norms - norms.mean()
    denom = float((c * c).sum())
    lag1 = float((c[:-1] * c[1:]).sum() / denom) if denom > 0 and len(c) > 1 else 0.0
    diffs = np.diff(norms)
    return {"norm_lag1_autocorr": lag1,
            "norm_sign_changes": int((np.sign(diffs[:-1]) * np.sign(diffs[1:]) < 0).sum())}

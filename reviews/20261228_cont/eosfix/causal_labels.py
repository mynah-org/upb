"""Causal A (acoustic ending) and C (completion) label builders.

Neon round-2 correction: A must be *causal* -- consecutive locally
silent frames since the most recent local speech frame. Defining A
from a whole-file offline ``speech_bounds`` final speech end leaks C
into A (A then fires only in terminal silence, never in a long
internal pause) and collapses the C x A|C factorisation.

This module therefore has, by construction, no global/final
end-of-speech input anywhere:

- ``silence_age`` / ``causal_a_label`` take only a per-frame energy
  (or per-frame speech boolean) array and an explicit energy
  threshold. Label at frame t depends only on frames <= t; truncating
  or altering the future cannot change earlier labels (tested).
- ``build_causal_end_labels`` combines causal A with C built from
  segment boundaries. No whole-file statistic is computed.

Conventions (matching the synthetic prototype's silence_age):
speech frame: energy > energy_threshold (energy == threshold is
silent -- the boundary belongs to silence by definition here);
silence_age[t] = silence_age[t-1]+1 if silent else 0, so the first
silent frame has age 1 and leading silence counts from frame 0 in
silence_age itself. A[t] additionally requires at least one speech
frame at or before t (Neon round-3): leading silence before any
speech is prompt padding, not an acoustic ending, so A stays False
there even when silence_age >= tail_k.
Threshold contract (Neon round-3): energy_threshold must be a fixed
corpus constant or a strictly causal (prefix/prompt-calibrated)
value. A whole-file statistic (e.g. file peak) leaks future frames
into earlier A labels; no function here computes one, and LAN
callers must not supply one.
C[t] credits a target unit only on
the LAST frame of a segment that evidences the next expected unit;
C[t] is True from that completion frame onward.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "silence_age_from_speech", "silence_age", "causal_a_label",
    "c_label_from_segments", "build_causal_end_labels",
]


def _as_1d_float(name: str, x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D per-frame array, got shape {a.shape}")
    if len(a) == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _check_threshold(energy_threshold) -> float:
    t = float(energy_threshold)
    if not np.isfinite(t) or t < 0:
        raise ValueError("energy_threshold must be finite and >= 0 (pass it explicitly)")
    return t


def _check_tail_k(tail_k) -> int:
    if isinstance(tail_k, bool) or not isinstance(tail_k, (int, np.integer)):
        raise ValueError("tail_k must be an int")
    tail_k = int(tail_k)
    if tail_k < 1:
        raise ValueError(f"tail_k must be >= 1, got {tail_k}")
    return tail_k


def silence_age_from_speech(is_speech) -> np.ndarray:
    """Consecutive silent frames up to and including t (0 on speech).

    is_speech: 1-D bool (or 0/1) per frame. Purely causal/online.
    """
    a = np.asarray(is_speech)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError("is_speech must be a non-empty 1-D array")
    if a.dtype == bool:
        speech = a
    else:
        af = _as_1d_float("is_speech", a)
        if not np.all(np.isin(af, [0.0, 1.0])):
            raise ValueError("is_speech numeric values must be in {0,1}")
        speech = af.astype(bool)
    age = np.zeros(len(speech), dtype=np.int64)
    run = 0
    for t, sp in enumerate(speech):
        run = 0 if sp else run + 1
        age[t] = run
    return age


def silence_age(energy, *, energy_threshold) -> np.ndarray:
    """silence_age from frame energy. Threshold is a required keyword:
    speech <=> energy > energy_threshold (equality is silent)."""
    thr = _check_threshold(energy_threshold)
    e = _as_1d_float("energy", energy)
    if np.any(e < 0):
        raise ValueError("energy must be >= 0")
    return silence_age_from_speech(e > thr)


def _seen_speech(is_speech: np.ndarray) -> np.ndarray:
    """seen[t] = any speech frame at or before t (causal cummax)."""
    return np.maximum.accumulate(is_speech.astype(np.int64)).astype(bool)


def causal_a_label(energy, *, energy_threshold, tail_k) -> np.ndarray:
    """A[t]: at least tail_k consecutive locally silent frames ending
    at t, counted since the most recent local speech frame. Fires in
    long internal pauses as well as terminal silence -- by design.
    False before the first speech frame (leading silence is not an
    acoustic ending)."""
    tail_k = _check_tail_k(tail_k)
    thr = _check_threshold(energy_threshold)
    e = _as_1d_float("energy", energy)
    if np.any(e < 0):
        raise ValueError("energy must be >= 0")
    is_speech = e > thr
    age = silence_age_from_speech(is_speech)
    return (age >= tail_k) & _seen_speech(is_speech)


def c_label_from_segments(n_frames, segments, *, n_target,
                            allow_skips: bool = False) -> np.ndarray:
    """C[t] from segment boundaries.

    segments: sequence of (start, end_exclusive, unit) with unit the
    target-unit index the segment evidences, or None (silence / wrong
    class / repeat evidence). Segments must be sorted, non-overlapping,
    and inside [0, n_frames]. Unit j is credited only when a segment
    with unit == next_expected completes; credit lands on its last
    frame (end_exclusive-1), never earlier inside the segment.
    Segments evidencing any other unit credit nothing.

    Deletion handling (Neon round-3): with allow_skips=False
    (default) an alignment that evidences a later unit but never
    completes an earlier one (a dropped phoneme stalls the cursor)
    raises ValueError at the end instead of silently returning an
    all-False C. allow_skips=True credits the gap (cursor jumps to
    the evidenced unit) and is only for callers that accept
    deletion-tolerant crediting explicitly.
    """
    if isinstance(n_frames, bool) or not isinstance(n_frames, (int, np.integer)):
        raise ValueError("n_frames must be an int")
    n_frames = int(n_frames)
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if isinstance(n_target, bool) or not isinstance(n_target, (int, np.integer)):
        raise ValueError("n_target must be an int")
    n_target = int(n_target)
    if n_target < 1:
        raise ValueError("n_target must be >= 1")
    C = np.zeros(n_frames, dtype=bool)
    cursor = 0
    prev_end = 0
    seen_units = set()
    for seg in segments:
        try:
            start, end, unit = seg
        except (TypeError, ValueError) as exc:
            raise ValueError(f"segment must be (start, end_exclusive, unit), got {seg!r}") from exc
        for nm, val in (("start", start), ("end", end)):
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError(f"segment {nm} must be an int, got {val!r}")
        start, end = int(start), int(end)
        if not (0 <= start < end <= n_frames):
            raise ValueError(f"segment {(start, end)} outside [0,{n_frames}] or empty")
        if start < prev_end:
            raise ValueError("segments must be sorted and non-overlapping")
        prev_end = end
        if unit is not None:
            if isinstance(unit, bool) or not isinstance(unit, (int, np.integer)):
                raise ValueError(f"segment unit must be int or None, got {unit!r}")
            unit = int(unit)
            if not (0 <= unit < n_target):
                raise ValueError(f"segment unit {unit} outside [0,{n_target})")
        if unit is not None:
            seen_units.add(unit)
        if unit is not None and cursor < n_target and unit > cursor and allow_skips:
            cursor = unit  # explicit deletion-tolerant crediting
        if unit is not None and cursor < n_target and unit == cursor:
            cursor += 1
            if cursor == n_target:
                C[end - 1:] = True
    if not allow_skips and cursor < n_target and seen_units and max(seen_units) >= cursor:
        raise ValueError(
            f"C crediting stalled at unit {cursor}/{n_target} while "
            f"segments evidenced units up to {max(seen_units)}: an "
            "earlier unit was never evidenced in order (deletion or "
            "aligner drop). Refusing a silently all-False C; pass "
            "allow_skips=True only with a deletion-tolerant aligner.")
    return C


def build_causal_end_labels(energy, *, energy_threshold, tail_k,
                            segments, n_target) -> dict:
    """All labels in one call. Returns dict with is_speech,
    silence_age, A, C, END (= C and A) as numpy arrays.

    Deliberately no parameter for any whole-file speech bound, final
    speech end, or file-global statistic: passing one raises TypeError
    (unknown keyword), which is the structural rejection tested in
    test_causal_labels.py.
    """
    thr = _check_threshold(energy_threshold)
    tail_k = _check_tail_k(tail_k)
    e = _as_1d_float("energy", energy)
    if np.any(e < 0):
        raise ValueError("energy must be >= 0")
    is_speech = e > thr
    age = silence_age_from_speech(is_speech)
    A = (age >= tail_k) & _seen_speech(is_speech)
    C = c_label_from_segments(len(e), segments, n_target=n_target)
    return {"is_speech": is_speech, "silence_age": age, "A": A, "C": C,
            "END": C & A}

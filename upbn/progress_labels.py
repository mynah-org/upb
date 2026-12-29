"""C2 shootout progress labels (pure): CTC alignment states -> per-latent-frame
remaining-content fraction.

Input states come from STIT `ctc_tail.viterbi_states`: one label index per CTC
frame (index into the target token list, -1 for blank frames). The backbone
runs at 12.5 latent fps against the recogniser's 50 CTC fps, so each latent
frame covers `ratio` CTC frames (default 4). "Consumed" at a latent frame is
the number of distinct target phones started up to the end of that frame's
CTC span; blanks inherit the count so far (silence consumes nothing).

Fail-closed contract: an alignment is rejected (ValueError) when it is empty,
non-monotone, never reaches the last phone, or starts consuming before/at a
negative index. Incomplete alignments must be excluded upstream, never
silently renormalized.
"""
import numpy as np


def consumed_counts(states, n_targets: int, ratio: int = 4) -> np.ndarray:
    """Per-latent-frame consumed-phone counts from CTC states.

    states: sequence of ints (target index or -1 for blank), len = n_ctc_frames.
    Returns int array of len ceil(n_ctc_frames / ratio).
    """
    st = [int(s) for s in states]
    if n_targets <= 0:
        raise ValueError("n_targets must be positive")
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    if not st:
        raise ValueError("empty alignment")
    if min(st) < -1 or max(st) >= n_targets:
        raise ValueError(f"state index out of range for {n_targets} targets")
    n_lat = -(-len(st) // ratio)
    out = np.zeros(n_lat, dtype=np.int64)
    cur = 0
    seen_max = -1
    for i in range(n_lat):
        for s in st[i * ratio:(i + 1) * ratio]:
            if s > seen_max:
                seen_max = s
                cur = s + 1
        out[i] = cur
    if np.any(np.diff(out) < 0):
        raise ValueError("non-monotone consumed counts")
    if out[-1] != n_targets:
        raise ValueError(f"alignment consumed {out[-1]} of {n_targets} phones (incomplete)")
    return out


def remaining_fraction(states, n_targets: int, ratio: int = 4) -> np.ndarray:
    """Per-latent-frame remaining-content fraction in [0, 1] at frame START:
    frame t's label counts only phones consumed in frames < t, matching the
    causal backbone state z[t] (which predicts frame t from history < t).
    Shifted one frame vs consumed_counts (which is through-frame)."""
    c = consumed_counts(states, n_targets, ratio)
    before = np.concatenate([[0], c[:-1]]) if len(c) > 1 else np.zeros(1, dtype=np.int64)
    return 1.0 - before / float(n_targets)


def capped_remaining(states, n_targets: int, k_cap: int = 12, ratio: int = 4) -> np.ndarray:
    """Per-latent-frame capped remaining-phone fraction at frame START
    (M-R2 Tier-1 label, Helium/Neon architecture round 2026-12-29):
    min(L - consumed_before_t, k_cap) / k_cap. Constant 1/k_cap resolution
    per phone near utterance end regardless of total length L (fixes the
    fractional label's length-scaling flaw: eps=0.05 meant 0.6 phones at
    L=12 but 10 phones at L=200). Frame-start semantics identical to
    remaining_fraction. Saturates at 1.0 while >k_cap phones remain —
    pair with remaining_fraction (r_frac head) for whole-utterance
    divergence checks; never use alone for mid-utterance monitoring."""
    if k_cap <= 0:
        raise ValueError("k_cap must be positive")
    c = consumed_counts(states, n_targets, ratio)
    before = np.concatenate([[0], c[:-1]]) if len(c) > 1 else np.zeros(1, dtype=np.int64)
    return np.clip(n_targets - before, 0, k_cap) / float(k_cap)


def word_remaining(states, phone_word: list, ratio: int = 4) -> np.ndarray:
    """Per-latent-frame remaining-WORD fraction: a word counts as consumed
    once its first phone has started. phone_word[i] = word index of phone i
    (non-decreasing, starting at 0)."""
    pw = [int(w) for w in phone_word]
    if not pw:
        raise ValueError("empty phone_word")
    n_words = max(pw) + 1
    if pw != sorted(pw) or pw[0] != 0:
        raise ValueError("phone_word must be non-decreasing and start at word 0")
    consumed = consumed_counts(states, len(pw), ratio)
    # frame-start semantics (see remaining_fraction): shift consumed by one frame
    before = np.concatenate([[0], consumed[:-1]]) if len(consumed) > 1 else np.zeros(1, dtype=np.int64)
    # phones consumed before frame t -> words started: word of the last consumed phone
    idx = np.clip(before - 1, 0, len(pw) - 1)
    words_started = np.where(before > 0, np.array(pw, dtype=np.int64)[idx] + 1, 0)
    return 1.0 - words_started / float(n_words)

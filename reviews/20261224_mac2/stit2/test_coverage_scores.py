"""Synthetic falsifier tests for coverage_scores prototype (pure numpy).

Generator plants peaky CTC logp for a known token sequence, then applies
defects. Assertions encode the ES-V4 failure modes:
- p_complete-style prefix posterior stays high under internal omission and
  append (reproduces blindness), while occupancy/tail measures catch them.
- truncation and drop-last are caught by terminal occupancy.
- metamorphic: frame-stretch preserves occupancy RATIOS; trailing silence
  does not create tail residual.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage_scores as cs  # noqa: E402

BLANK = 0
V = 8
rng_global = np.random.default_rng(7)


def emit_frame(tok, peak=0.92):
    p = np.full(V, (1 - peak) / (V - 1))
    p[tok] = peak
    return np.log(p)


def build_logp(seq, frames_per=3, blank_frames=2, peak=0.92):
    rows = []
    for tok in seq:
        rows.append(emit_frame(BLANK, 0.85))
        for _ in range(frames_per):
            rows.append(emit_frame(tok, peak))
    rows.append(emit_frame(BLANK, 0.85))
    return np.array(rows)


def prefix_posterior_last(logp, targets):
    """p_complete analogue via coverage_scores forward_backward loglik vs
    prefix logliks: use gamma end-state mass as a stand-in check instead:
    fraction of posterior in final extended states at last frame."""
    _, _, gamma, _ = cs.forward_backward(logp, targets, BLANK)
    last = np.exp(gamma[-1])
    return float(last[-1] + (last[-2] if len(last) > 1 else 0.0))


TARGETS = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5]


def measures(logp, targets=TARGETS):
    _, _, gamma, _ = cs.forward_backward(logp, targets, BLANK)
    occ = cs.token_occupancy(gamma, len(targets))
    path = cs.viterbi_path(logp, targets, BLANK)
    tres, _ = cs.tail_residual(logp, path, BLANK)
    wdef, _ = cs.window_deficit(logp, path, targets, BLANK, win=15)
    return {"occ": occ, "occ_min_ratio": float(occ.min() / max(np.median(occ), 1e-9)),
            "occ_mid_min_ratio": float(occ[3:-3].min() / max(np.median(occ), 1e-9)),
            "tail_resid": tres, "win_deficit": wdef,
            "term_mass": cs.terminal_mass(gamma, len(targets), 20),
            "post_last": prefix_posterior_last(logp, targets)}


def test_forward_backward_matches_brute_force():
    """Independent probability-domain DP enumeration on a tiny case."""
    rng = np.random.default_rng(3)
    p = rng.random((6, 3)); p /= p.sum(axis=1, keepdims=True)
    logp = np.log(p); targets = [1, 2, 1]
    _, _, gamma, ll = cs.forward_backward(logp, targets, BLANK)
    ext, skip = cs.extended(targets, BLANK)
    T, S = 6, len(ext)
    alpha = np.zeros((T, S))
    alpha[0, 0] = p[0, ext[0]]; alpha[0, 1] = p[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            tot = 0.0
            for ps, ok in ((s, True), (s - 1, s >= 1), (s - 2, s >= 2 and skip[s])):
                if ok and 0 <= ps < S:
                    tot += alpha[t - 1, ps]
            alpha[t, s] = tot * p[t, ext[s]]
    bfs_ll = alpha[-1, S - 1] + alpha[-1, S - 2]
    assert abs(ll - np.log(bfs_ll)) < 1e-12
    beta = np.zeros((T, S)); beta[-1, S - 1] = 1.0; beta[-1, S - 2] = 1.0
    for t in range(T - 2, -1, -1):
        for s in range(S):
            beta[t, s] = sum(beta[t + 1, ns] * p[t + 1, ext[ns]]
                             for ns in (s, s + 1, s + 2)
                             if ns < S and (ns == s or ns == s + 1 or skip[ns]))
    g2 = alpha * beta / bfs_ll
    assert np.abs(np.exp(gamma) - g2).max() < 1e-12


def test_forward_backward_rows_sum_to_one():
    logp = build_logp(TARGETS)
    _, _, gamma, ll = cs.forward_backward(logp, TARGETS, BLANK)
    rows = np.exp(gamma).sum(axis=1)
    assert np.allclose(rows, 1.0, atol=1e-6)
    assert np.isfinite(ll)


def test_complete_clean():
    m = measures(build_logp(TARGETS))
    assert m["occ_mid_min_ratio"] > 0.5
    assert m["tail_resid"] < 2.0


def test_internal_omission_caught_by_occupancy_not_prefix():
    # remove frames of tokens 5,6 (indices 4,5 in TARGETS): splice build
    seq = TARGETS[:4] + TARGETS[6:]
    m = measures(build_logp(seq))
    # prefix-end posterior analogue stays substantial (blindness reproduced)
    assert m["post_last"] > 0.3
    # occupancy of omitted middle tokens collapses
    assert m["occ_mid_min_ratio"] < 0.45


def test_append_babble_caught_by_tail_residual():
    extra = build_logp([3, 4, 3, 2])
    logp = np.vstack([build_logp(TARGETS), extra])
    m = measures(logp)
    assert m["post_last"] > 0.3  # prefix posterior blind to appended content
    assert m["tail_resid"] > 8.0


def test_truncation_terminal_occupancy():
    full = build_logp(TARGETS)
    cut = full[: int(0.7 * len(full))]
    m = measures(cut)
    assert m["occ"][-1] < 0.45 * np.median(m["occ"])


def test_drop_last_terminal_mass():
    m = measures(build_logp(TARGETS[:-1]))
    assert m["occ"][-1] < 0.45 * np.median(m["occ"])


def test_repeat_tail_deficit_or_residual():
    full = build_logp(TARGETS)
    rep = np.vstack([full, build_logp(TARGETS[-2:])])
    m = measures(rep)
    assert m["tail_resid"] > 5.0 or m["win_deficit"] > 8.0


def test_metamorphic_stretch_ratios_invariant():
    base = build_logp(TARGETS)
    stretched = np.repeat(base, 2, axis=0)
    m1, m2 = measures(base), measures(stretched)
    assert abs(m1["occ_mid_min_ratio"] - m2["occ_mid_min_ratio"]) < 0.25


def test_metamorphic_trailing_silence_no_residual():
    base = build_logp(TARGETS)
    padded = np.vstack([base, np.tile(emit_frame(BLANK, 0.97), (30, 1))])
    m = measures(padded)
    assert m["tail_resid"] < 2.0

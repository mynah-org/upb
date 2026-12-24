"""Prototype multi-measure completeness scores from CTC log-posteriors (pure numpy).

Design context: ES V4 battery showed stit.ctc_tail.verify p_complete
(prefix-end posterior) is structurally blind to INTERNAL omissions and
APPENDED content (false-complete 0.90+/0.91+), because post[L] only asks
whether the full prefix was emitted somewhere. The measures below keep
p_complete as one component and add, from the SAME logp matrix (no new
recognizer, no new training):

- token_occupancy: forward-backward posterior expected frames per target
  token. An internally omitted token gets near-zero occupancy while its
  neighbours stay high (truncation instead shows a monotone tail drop).
- terminal_mass: posterior mass of the last token's states in the final
  W frames (terminal-unit verification).
- tail_residual: confident non-blank free-path gain AFTER the Viterbi
  completion frame of the last token (appended babble / repeat tail).
- window_deficit: per-frame (free best - constrained path) logp deficit,
  summarised max-window; localises unexplained audio (insertions).
- end_entropy: entropy of the prefix-end posterior (abstention signal).

Reference implementation patterns (_lse/_shift/extended states) follow the
STIT pin ctc_tail.py; this module is an isolated prototype, not yet STIT API.
"""
from __future__ import annotations

import numpy as np

NEG = -np.inf


def _lse(*xs):
    m = np.maximum.reduce(xs)
    fin = np.isfinite(m)
    safe = np.where(fin, m, 0.0)
    acc = sum(np.exp(x - safe) for x in xs)
    with np.errstate(divide="ignore"):
        return np.where(fin, safe + np.log(acc), NEG)


def _shift(a, n):
    return np.concatenate([np.full(min(n, len(a)), NEG), a[:len(a) - n]]) if n < len(a) else np.full(len(a), NEG)


def extended(targets, blank):
    tg = [int(x) for x in targets]
    ext = np.array([blank if s % 2 == 0 else tg[s // 2] for s in range(2 * len(tg) + 1)])
    skip = np.zeros(len(ext), dtype=bool)
    for s in range(3, len(ext), 2):
        skip[s] = ext[s] != ext[s - 2]
    return ext, skip


def forward_backward(logp, targets, blank):
    """Full forward-backward over extended CTC states (log space).

    Returns (alpha, beta, gamma, loglik): alpha/beta/gamma are [T, S] log
    arrays; gamma is the posterior state occupancy; loglik = log P(audio |
    targets) (full sequence)."""
    lp = np.asarray(logp, dtype=np.float64)
    T = lp.shape[0]
    ext, skip = extended(targets, blank)
    S = len(ext)
    emit = lp[:, ext]  # [T, S]
    alpha = np.full((T, S), NEG)
    alpha[0, 0] = emit[0, 0]
    if S > 1:
        alpha[0, 1] = emit[0, 1]
    for t in range(1, T):
        a = alpha[t - 1]
        pred = _lse(a, _shift(a, 1), np.where(skip, _shift(a, 2), NEG))
        alpha[t] = pred + emit[t]
    loglik = _lse(alpha[-1, S - 1], alpha[-1, S - 2]) if S > 1 else alpha[-1, 0]
    beta = np.full((T, S), NEG)
    beta[-1, S - 1] = 0.0
    if S > 1:
        beta[-1, S - 2] = 0.0
    for t in range(T - 2, -1, -1):
        b_next = beta[t + 1] + emit[t + 1]
        # beta[t][s] = logsumexp over s' in {s, s+1, s+2(skip)} of b_next[s']
        c0 = b_next
        c1 = _shift(b_next[::-1], 1)[::-1]  # c1[s] = b_next[s+1]
        c1[-1] = NEG
        c2 = np.full(S, NEG)
        idx = np.arange(S)
        src = idx + 2
        ok = (src < S) & skip[np.minimum(src, S - 1)] & (src < S)
        c2[ok] = b_next[src[ok]]
        beta[t] = _lse(c0, c1, c2)
    with np.errstate(invalid="ignore"):
        gamma = alpha + beta - loglik
    gamma = np.where(np.isfinite(gamma), gamma, NEG)
    return alpha, beta, gamma, float(loglik)


def token_occupancy(gamma, n_targets):
    """Posterior expected frames per target token j: sum_t gamma over the
    token's two extended states (2j+1 label, 2j+2 following blank)."""
    occ = np.zeros(n_targets)
    for j in range(n_targets):
        cols = [2 * j + 1, 2 * j + 2]
        cols = [c for c in cols if c < gamma.shape[1]]
        occ[j] = float(np.exp(gamma[:, cols]).sum()) if cols else 0.0
    return occ


def terminal_mass(gamma, n_targets, window_frames):
    """Posterior mass of the LAST token's label state in the final W frames,
    normalised by that token's total occupancy (0 if never occupied)."""
    T = gamma.shape[1] and gamma.shape[0]
    s_last = 2 * (n_targets - 1) + 1
    if s_last >= gamma.shape[1] or T == 0:
        return 0.0
    tot = float(np.exp(gamma[:, s_last]).sum())
    if tot <= 0:
        return 0.0
    w = max(1, int(window_frames))
    return float(np.exp(gamma[-w:, s_last]).sum() / tot)


def viterbi_path(logp, targets, blank):
    """Best-path label positions per frame (target index or -1 blank);
    mirrors stit.ctc_tail.viterbi_states semantics."""
    lp = np.asarray(logp, dtype=np.float64)
    tg = [int(x) for x in targets]
    T, L = lp.shape[0], len(tg)
    if T == 0:
        return None
    ext, skip = extended(tg, blank)
    S = len(ext)
    d = np.full(S, NEG)
    d[0] = lp[0, ext[0]]
    if S > 1:
        d[1] = lp[0, ext[1]]
    bp = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        c = np.stack([d, _shift(d, 1), np.where(skip, _shift(d, 2), NEG)])
        b = c.argmax(axis=0)
        bp[t] = b
        d = c[b, np.arange(S)] + lp[t, ext]
    s = S - 1 if S == 1 or d[S - 1] >= d[S - 2] else S - 2
    if not np.isfinite(d[s]):
        return None
    path = [s]
    for t in range(T - 1, 0, -1):
        s -= int(bp[t, s])
        path.append(s)
    return [(-1 if s % 2 == 0 else s // 2) for s in path[::-1]]


def tail_residual(logp, path, blank):
    """Free-path gain after the Viterbi completion frame of the last token.

    Sum over frames after the last emission of the final target of
    (max_v logp - logp[blank]): confident non-blank audio the constrained
    explanation leaves unexplained (appended babble / repeat). Silence
    scores ~0 because blank dominates there."""
    lp = np.asarray(logp, dtype=np.float64)
    if path is None or not path:
        return 0.0, 0
    L = max(path) + 1
    comp = [t for t, s in enumerate(path) if s == L - 1]
    if not comp:
        return 0.0, 0
    t_end = comp[-1]
    gain = lp.max(axis=1) - lp[:, blank]
    return float(gain[t_end + 1:].sum()), int(len(lp) - t_end - 1)


def window_deficit(logp, path, targets, blank, win=25):
    """Max windowed sum of (free best - constrained state) logp deficit.

    Localises unexplained audio (insertions/repeats) the reference cannot
    explain. Returns (max_window_deficit, argmax_start)."""
    lp = np.asarray(logp, dtype=np.float64)
    if path is None:
        return 0.0, -1
    ext, _ = extended(targets, blank)
    state_of = []
    # map label position -> an extended state id emitting it (label state 2j+1;
    # blank frames on the path may be any even state: use the blank id directly)
    for s in path:
        state_of.append(blank if s < 0 else int(ext[2 * s + 1]))
    state_of = np.array(state_of)
    cons = lp[np.arange(len(lp)), state_of]
    deficit = lp.max(axis=1) - cons
    w = max(1, min(int(win), len(deficit)))
    csum = np.concatenate([[0.0], np.cumsum(deficit)])
    vals = csum[w:] - csum[:-w]
    k = int(np.argmax(vals))
    return float(vals[k]), k


def end_entropy(prefix_logp):
    """Entropy (nats) of the prefix-end posterior; high = abstain candidate."""
    p = np.asarray(prefix_logp, dtype=np.float64)
    if not np.isfinite(p).any():
        return 0.0
    m = p[np.isfinite(p)].max()
    w = np.where(np.isfinite(p), np.exp(p - m), 0.0)
    w = w / w.sum()
    nz = w[w > 0]
    return float(-(nz * np.log(nz)).sum())

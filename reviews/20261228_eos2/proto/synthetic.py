"""Shared synthetic scenario generator (CPU, numpy only).

One latent frame table per scenario drives BOTH the P0 attention-cursor
stream (attn, hidden) and the P1 head features (feats), so the two
prototypes are always evaluated on the same ground truth.

Ground-truth definitions (binding for every module in this directory):

- ``target``: list of n unit classes the utterance is supposed to realise.
- ``realised_cursor[t]``: target units *acoustically evidenced* up to and
  including frame t, credited strictly in order and only on segment
  completion (a matched segment for target[j] credits unit j on its last
  frame; wrong-class or repeated-class segments credit nothing).
- ``C[t]`` (linguistic completion, CONTENT-based): realised_cursor == n.
- ``declared_pos[t]``: centre of the attention bump over prefix positions
  0..n (index n is the terminal sentinel). This is the DECLARED plan
  position only. It may jump to the terminal while content is missing
  (omission), advance over wrong content (wrong-suffix), or stall
  (repetition / pause). Declared position is NEVER used to compute C.
- ``A[t]`` (acoustic ending evidence): silence_age[t] >= TAIL_K, where
  silence_age counts consecutive silence frames up to t. A fires during
  long internal pauses too -- by design: A alone is not END.
- ``END[t] = C[t] and A[t]``.

Head features ``feats[t]`` (dim 6, noisy stand-ins for z-encoded cues;
NOT oracles available at LAN -- see README):
  f0 realised_cursor/n + N(0, 0.05)   content evidence (C signal)
  f1 min(silence_age,12)/12 + N(0,0.04) acoustic-ending evidence (A signal)
  f2 instantaneous speech energy (0.9 speech / 0.1 silence) + noise
  f3 trailing-3-frame mean energy + noise
  f4 elapsed fraction t/(T-1)         clock nuisance (rate-misleading)
  f5 pure nuisance N(0, 0.1)          no signal by construction
Declared position is deliberately NOT a head feature: heads must extract
content from realised evidence, exactly the separation P0+P1 test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIL = -1
TAIL_K = 3
N_CLASSES = 6
HIDDEN_DIM = 8
FEAT_DIM = 6

_rng_emb = np.random.default_rng(1234)
CLASS_EMB = _rng_emb.normal(size=(N_CLASSES, HIDDEN_DIM))
CLASS_EMB *= 2.0 / np.linalg.norm(CLASS_EMB, axis=1, keepdims=True)
SIL_EMB = _rng_emb.normal(size=HIDDEN_DIM)
SIL_EMB *= 2.0 / np.linalg.norm(SIL_EMB)


@dataclass
class Scenario:
    name: str
    target: list[int]
    attn: np.ndarray            # [T, L], L = n+1, last index = terminal
    hidden: np.ndarray          # [T, HIDDEN_DIM]
    feats: np.ndarray           # [T, FEAT_DIM]
    realised_class: np.ndarray  # [T] class id or SIL
    declared_pos: np.ndarray    # [T] float in [0, n]
    realised_cursor: np.ndarray # [T] int in [0, n]
    C: np.ndarray               # [T] bool linguistic completion (content)
    A: np.ndarray               # [T] bool acoustic ending evidence
    END: np.ndarray             # [T] bool C and A
    silence_age: np.ndarray     # [T] int


def _attn_row(mu: float, L: int, sigma: float = 0.6) -> np.ndarray:
    k = np.arange(L, dtype=np.float64)
    row = np.exp(-0.5 * ((k - mu) / sigma) ** 2) + 0.02
    return row / row.sum()


def _build(name, target, segments, rng):
    """segments: list of (realised_class_or_SIL, n_frames, declared_mu,
    credits_cursor_bool). Cursor credited on the LAST frame of a segment
    flagged credits_cursor (and only while cursor < n)."""
    n = len(target)
    L = n + 1
    attn_rows, hidden_rows, real_rows, decl_rows = [], [], [], []
    cursor_rows, age_rows = [], []
    cursor = 0
    age = 0
    for cls, nfr, mu, credits in segments:
        for i in range(nfr):
            attn_rows.append(_attn_row(mu, L))
            base = SIL_EMB if cls == SIL else CLASS_EMB[cls]
            hidden_rows.append(base + rng.normal(scale=0.35, size=HIDDEN_DIM))
            real_rows.append(cls)
            decl_rows.append(mu)
            age = age + 1 if cls == SIL else 0
            age_rows.append(age)
            if credits and i == nfr - 1 and cursor < n:
                cursor += 1
            cursor_rows.append(cursor)
    attn = np.array(attn_rows)
    hidden = np.array(hidden_rows)
    realised_class = np.array(real_rows)
    declared_pos = np.array(decl_rows, dtype=np.float64)
    realised_cursor = np.array(cursor_rows)
    silence_age = np.array(age_rows)
    C = realised_cursor == n
    A = silence_age >= TAIL_K
    END = C & A
    # --- head features (see module docstring for exact definitions) ---
    T = len(real_rows)
    energy = np.where(realised_class == SIL, 0.1, 0.9)
    trailing = np.array([energy[max(0, t - 2):t + 1].mean() for t in range(T)])
    feats = np.empty((T, FEAT_DIM))
    feats[:, 0] = realised_cursor / n + rng.normal(scale=0.05, size=T)
    feats[:, 1] = np.minimum(silence_age, 12) / 12.0 + rng.normal(scale=0.04, size=T)
    feats[:, 2] = energy + rng.normal(scale=0.08, size=T)
    feats[:, 3] = trailing + rng.normal(scale=0.05, size=T)
    feats[:, 4] = np.arange(T) / max(T - 1, 1)
    feats[:, 5] = rng.normal(scale=0.1, size=T)
    return Scenario(name=name, target=list(target), attn=attn, hidden=hidden,
                    feats=feats, realised_class=realised_class,
                    declared_pos=declared_pos, realised_cursor=realised_cursor,
                    C=C, A=A, END=END, silence_age=silence_age)


def _scaled(frames, rate):
    return max(1, int(round(frames * rate)))


def clean(target=(0, 1, 2, 1, 3), rate=1.0, tail=6, seed=0):
    rng = np.random.default_rng(seed)
    segs = [(c, _scaled(3, rate), float(j), True) for j, c in enumerate(target)]
    segs.append((SIL, tail, float(len(target)), False))
    return _build("clean", list(target), segs, rng)


def omission(target=(0, 1, 2, 1, 3), seed=1):
    """Final unit never realised; declared cursor jumps to terminal."""
    rng = np.random.default_rng(seed)
    n = len(target)
    segs = [(c, 3, float(j), True) for j, c in enumerate(target[:-1])]
    segs.append((SIL, 6, float(n), False))  # declared jumps n-2 -> n
    return _build("omission", list(target), segs, rng)


def repetition_loop(target=(0, 1, 2, 1, 3), seed=2):
    """Unit 1 repeats forever (declared stalls); stream caps into tail."""
    rng = np.random.default_rng(seed)
    segs = [(target[0], 3, 0.0, True)]
    segs += [(target[1], 3, 1.0, False)] * 4  # stall at declared 1, no credit after first
    segs.append((SIL, 6, 1.0, False))
    return _build("repetition_loop", list(target), segs, rng)


def repetition_then_complete(target=(0, 1, 2, 1, 3), seed=3):
    """Unit 1 repeated once (declared stalls), then completes normally."""
    rng = np.random.default_rng(seed)
    segs = [(target[0], 3, 0.0, True), (target[1], 3, 1.0, True),
            (target[1], 3, 1.0, False)]
    segs += [(c, 3, float(j), True) for j, c in enumerate(target[2:], start=2)]
    segs.append((SIL, 6, float(len(target)), False))
    return _build("repetition_then_complete", list(target), segs, rng)


def wrong_suffix(target=(0, 1, 2, 1, 3), seed=4):
    """Suffix realised with wrong classes; declared advances cleanly."""
    rng = np.random.default_rng(seed)
    n = len(target)
    wrong = [(c + 2) % N_CLASSES for c in target]
    segs = [(target[0], 3, 0.0, True), (target[1], 3, 1.0, True)]
    segs += [(wrong[j], 3, float(j), False) for j in range(2, n)]
    segs.append((SIL, 6, float(n), False))
    return _build("wrong_suffix", list(target), segs, rng)


def internal_pause(target=(0, 1, 2, 1, 3), pause_frames=8, seed=5):
    """Long mid-utterance pause: time passes, declared frozen, C=0.
    A fires late in the pause (silence_age>=TAIL_K) but END must not."""
    rng = np.random.default_rng(seed)
    segs = [(target[0], 3, 0.0, True), (target[1], 3, 1.0, True),
            (SIL, pause_frames, 1.0, False)]
    segs += [(c, 3, float(j), True) for j, c in enumerate(target[2:], start=2)]
    segs.append((SIL, 6, float(len(target)), False))
    return _build("internal_pause", list(target), segs, rng)


def rate_fast(target=(0, 1, 2, 1, 3), seed=6):
    return clean(target=target, rate=0.5, seed=seed)


def rate_slow(target=(0, 1, 2, 1, 3), seed=7):
    return clean(target=target, rate=2.0, seed=seed)


# Scenario constructors usable with random targets (head training data).
def make_random_target(rng, n=None):
    n = int(rng.integers(4, 9)) if n is None else n
    return [int(c) for c in rng.integers(0, N_CLASSES, size=n)]


SCENARIO_BUILDERS = {
    "clean": clean, "omission": omission, "repetition_loop": repetition_loop,
    "repetition_then_complete": repetition_then_complete,
    "wrong_suffix": wrong_suffix, "internal_pause": internal_pause,
    "rate_fast": rate_fast, "rate_slow": rate_slow,
}

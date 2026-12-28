"""P0 -- attention-cursor extraction interface (synthetic prototype).

P0 (Neon #6, PLAN section 13.41): read the *declared* reading cursor from
per-frame attention over the IPA prefix, and keep it strictly apart from
*realised* phonetic content decoded from hidden states.

THE conflation this API makes impossible to express silently:

- ``DeclaredCursor`` is a pure function of the attention matrix only.
  It may report "complete" (mass on the terminal sentinel, expected
  position at the end) while nothing was realised -- that is omission.
- ``RealisedContent`` is a pure function of hidden states only (via a
  centroid decoder fit on a separate calibration stream). It knows
  nothing about attention.
- ``CursorReport.verified_complete`` requires BOTH. No code path in
  this module derives completion from attention alone, and the
  swapped-stream tests in test_cursor.py fail if one is introduced
  (swap hidden streams between clean and omission with attention
  fixed: verdicts must follow the hidden stream, not the cursor).

Decodability readout: ridge probes (closed form, deterministic split)
from cursor features to (i) true declared progress and (ii) true
realised progress, plus a centroid content decoder accuracy. On clean
streams cursor->declared is high; under omission/wrong-suffix the
cursor->realised gap is the measurable signature of declared!=realised.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class CursorConfig:
    mass_terminal_thr: float = 0.25   # final-frame mass on terminal sentinel
    expected_norm_thr: float = 0.85   # final expected position / (L-1)
    stall_delta_eps: float = 0.05     # |delta expected| below this = stall
    backward_eps: float = 0.05        # delta below -eps counts as backward jump


@dataclass
class CursorFeatures:
    expected_pos: np.ndarray        # [T] sum_k k * attn[t,k]
    expected_norm: np.ndarray       # [T] expected_pos / (L-1)
    entropy: np.ndarray             # [T] -sum_k a log a
    mass_terminal: np.ndarray       # [T] attn[t, L-1]
    peak_pos: np.ndarray            # [T] argmax_k attn[t,k]
    peak_mass: np.ndarray           # [T] max_k attn[t,k]
    delta_expected: np.ndarray      # [T] diff with delta[0]=0
    backward_jump_total: float      # sum of -min(delta,0) over frames
    n_backward_jumps: int           # frames with delta < -backward_eps
    stall_fraction: float           # fraction frames |delta|<eps (t>=1)
    final_expected_norm: float
    max_expected_norm: float
    final_mass_terminal: float


def cursor_features(attn: np.ndarray, config: CursorConfig = CursorConfig()) -> CursorFeatures:
    """Pure attention-only features. Input attn: [T, L] rows summing to 1."""
    attn = np.asarray(attn, dtype=np.float64)
    if attn.ndim != 2 or attn.shape[1] < 2 or attn.shape[0] == 0:
        raise ValueError(f"attn must be [T>=1, L>=2], got {attn.shape}")
    if not np.all(np.isfinite(attn)) or np.any(attn < 0):
        raise ValueError("attn must be finite and non-negative")
    row_sum = attn.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0):
        raise ValueError("attn rows must have positive mass")
    attn = attn / row_sum
    T, L = attn.shape
    k = np.arange(L, dtype=np.float64)
    expected = attn @ k
    entropy = -np.sum(np.where(attn > 0, attn * np.log(attn + EPS), 0.0), axis=1)
    delta = np.zeros(T)
    if T > 1:
        delta[1:] = np.diff(expected)
    denom = max(L - 1, 1)
    return CursorFeatures(
        expected_pos=expected,
        expected_norm=expected / denom,
        entropy=entropy,
        mass_terminal=attn[:, -1].copy(),
        peak_pos=np.argmax(attn, axis=1).astype(np.float64),
        peak_mass=attn.max(axis=1),
        delta_expected=delta,
        backward_jump_total=float(np.sum(np.maximum(0.0, -delta))),
        n_backward_jumps=int(np.sum(delta < -config.backward_eps)),
        stall_fraction=float(np.mean(np.abs(delta[1:]) < config.stall_delta_eps)) if T > 1 else 1.0,
        final_expected_norm=float(expected[-1] / denom),
        max_expected_norm=float(np.max(expected) / denom),
        final_mass_terminal=float(attn[-1, -1]),
    )


@dataclass
class DeclaredCursor:
    """Attention-only reading of progress. Declared != realised."""
    features: CursorFeatures
    declared_complete: bool


def declared_cursor(attn, config: CursorConfig = CursorConfig()) -> DeclaredCursor:
    f = cursor_features(attn, config)
    complete = (f.final_mass_terminal >= config.mass_terminal_thr
                and f.final_expected_norm >= config.expected_norm_thr)
    return DeclaredCursor(features=f, declared_complete=bool(complete))


@dataclass
class ContentDecoder:
    """Centroid classifier over hidden states, fit on calibration only."""
    centroids: dict  # label -> centroid vector
    labels: list

    def predict(self, hidden: np.ndarray) -> np.ndarray:
        hidden = np.asarray(hidden, dtype=np.float64)
        C = np.stack([self.centroids[l] for l in self.labels])
        d = ((hidden[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d, axis=1)
        return np.array([self.labels[i] for i in idx])


def fit_content_decoder(hidden_cal, labels_cal) -> ContentDecoder:
    """labels_cal: realised class per calibration frame (SIL=-1 allowed)."""
    hidden_cal = np.asarray(hidden_cal, dtype=np.float64)
    labels_cal = np.asarray(labels_cal)
    centroids = {}
    for lab in sorted(set(labels_cal.tolist())):
        centroids[lab] = hidden_cal[labels_cal == lab].mean(axis=0)
    return ContentDecoder(centroids=centroids, labels=sorted(centroids))


@dataclass
class RealisedContent:
    """Hidden-state-only reading of what was acoustically realised."""
    decoded_class: np.ndarray       # [T] per-frame decoded class / SIL
    evidenced_units: list[int]      # decoded non-silence seq, dup-collapsed
    realised_complete: bool         # evidenced_units == target exactly


def _median3(labels: np.ndarray) -> np.ndarray:
    """Majority-of-3 smoothing (window 3, edges preserved): kills
    single-frame decoder flips without shifting segment boundaries."""
    if len(labels) < 3:
        return labels
    out = labels.copy()
    for i in range(1, len(labels) - 1):
        out[i] = np.median(labels[i - 1:i + 2])
    return out


def realised_content(hidden, target, decoder: ContentDecoder, sil: int = -1) -> RealisedContent:
    decoded = _median3(decoder.predict(hidden))
    seq: list[int] = []
    for c in decoded.tolist():
        if c == sil:
            continue
        if not seq or seq[-1] != c:
            seq.append(int(c))
    return RealisedContent(decoded_class=decoded, evidenced_units=seq,
                           realised_complete=(seq == list(target)))


@dataclass
class CursorReport:
    declared: DeclaredCursor
    realised: RealisedContent
    verdict: str
    flags: tuple = ()
    # BOTH required. Never set from the declared cursor alone.
    verified_complete: bool = False


def analyse(attn, hidden, target, decoder: ContentDecoder,
            config: CursorConfig = CursorConfig(), sil: int = -1) -> CursorReport:
    """Combine declared cursor + realised content into a verdict.

    Verdict precedence: COMPLETE_VERIFIED (both complete) >
    OMISSION_SUSPECTED / WRONG_SUFFIX_SUSPECTED (declared complete,
    realised not; prefix-match distinguishes omission from wrong
    suffix) > REPETITION_SUSPECTED (backward jumps or long stall while
    incomplete) > INCOMPLETE. Flags record pauses/repetition
    independently of the primary verdict.
    """
    decl = declared_cursor(attn, config)
    real = realised_content(hidden, target, decoder, sil=sil)
    f = decl.features
    flags = []
    if f.backward_jump_total > 0.5 or f.n_backward_jumps >= 2:
        flags.append("BACKWARD_JUMPS")
    if (f.stall_fraction >= 0.5 and not real.realised_complete
            and f.final_expected_norm < config.expected_norm_thr):
        flags.append("LONG_STALL")
    ev = real.evidenced_units
    is_prefix = ev == list(target)[:len(ev)]
    if decl.declared_complete and real.realised_complete:
        verdict, verified = "COMPLETE_VERIFIED", True
    elif decl.declared_complete and not real.realised_complete:
        verdict = "OMISSION_SUSPECTED" if is_prefix else "WRONG_SUFFIX_SUSPECTED"
        verified = False
    elif "BACKWARD_JUMPS" in flags or "LONG_STALL" in flags:
        verdict, verified = "REPETITION_SUSPECTED", False
    else:
        verdict, verified = "INCOMPLETE", False
    return CursorReport(declared=decl, realised=real, verdict=verdict,
                        flags=tuple(flags), verified_complete=verified)


# ---------------------------------------------------------------- decodability

@dataclass
class DecodabilityReport:
    cursor_to_declared_r2: float    # cursor feats -> true declared progress
    cursor_to_realised_r2: float    # cursor feats -> true realised progress
    content_frame_accuracy: float   # centroid decoder per-frame accuracy
    declared_realised_gap_r2: float  # to_declared - to_realised


def _ridge_fit(X, y, lam=1.0):
    Xb = np.column_stack([X, np.ones(len(X))])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    A[-1, -1] -= lam  # do not penalise bias
    return np.linalg.solve(A, Xb.T @ y)


def _ridge_r2(X, y):
    """Interleaved split (even frames train / odd frames test): measures
    cursor-feature decodability without temporal extrapolation. NaN if
    the test target has zero variance (e.g. stalled declared cursor)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    tr = np.arange(len(y)) % 2 == 0
    te = ~tr
    if tr.sum() < 2 or te.sum() < 2:
        return float("nan")
    w = _ridge_fit(X[tr], y[tr])
    Xb = np.column_stack([X[te], np.ones(int(te.sum()))])
    pred = Xb @ w
    ss_res = float(np.sum((y[te] - pred) ** 2))
    ss_tot = float(np.sum((y[te] - y[te].mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def decodability(attn, hidden, realised_class_true, declared_pos_true,
                 realised_cursor_true, n_units, decoder: ContentDecoder,
                 config: CursorConfig = CursorConfig()) -> DecodabilityReport:
    """Three separate readouts, never pooled into one score:
    cursor-features->declared-progress R2 (2nd half, ridge),
    cursor-features->realised-progress R2 (same probe form), and
    content-decoder frame accuracy. The gap between the first two is
    the declared!=realised signature (large under omission)."""
    f = cursor_features(attn, config)
    X = np.column_stack([f.expected_norm, f.entropy, f.mass_terminal,
                         f.peak_pos / max(attn.shape[1] - 1, 1)])
    r2_decl = _ridge_r2(X, np.asarray(declared_pos_true, float) / n_units)
    r2_real = _ridge_r2(X, np.asarray(realised_cursor_true, float) / n_units)
    pred = decoder.predict(hidden)
    acc = float(np.mean(pred == np.asarray(realised_class_true)))
    return DecodabilityReport(cursor_to_declared_r2=float(r2_decl),
                              cursor_to_realised_r2=float(r2_real),
                              content_frame_accuracy=acc,
                              declared_realised_gap_r2=float(r2_decl - r2_real))

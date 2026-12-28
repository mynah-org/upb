"""Causal evidence-gated monotonic DP tracker (synthetic prototype).

Reference logic for candidate C in ../EOS_CANDIDATE_MECHANISMS.md: a
forward-only cursor over target units that advances ONLY on acoustic
evidence (sustained log-margin for the next expected unit), freezes on
silence without consuming stall budget, never skips a unit, and
verifies completion only after the final unit is evidenced. Logic
prototype on synthetic posteriors -- NOT evidence about real Mimi
latents (emission quality is the open burden, evidence map SS2.8).

Input: logp [T, C+1] log-posteriors over C speech classes plus a final
silence column (index C). Target: sequence of speech-class ids.
No lookahead: frame t output depends only on rows <= t (tested).

States emitted per frame: NOT_STARTED, IN_PROGRESS, PAUSE_INTERNAL,
UNCERTAIN, SUSPECT_OMISSION (latched while stall budget is exhausted
at the current unit), TERMINAL_VERIFIED (latched at completion).
Final verdicts: COMPLETE, COMPLETE_WITH_EXTRA (speech after verified
completion), INCOMPLETE_PREFIX, STALLED_AT_<k>, CAP_TRUNCATED.
Fail-closed: empty target, width mismatch, or non-finite logp raise
ValueError.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NOT_STARTED = "NOT_STARTED"
IN_PROGRESS = "IN_PROGRESS"
PAUSE_INTERNAL = "PAUSE_INTERNAL"
UNCERTAIN = "UNCERTAIN"
SUSPECT_OMISSION = "SUSPECT_OMISSION"
TERMINAL_VERIFIED = "TERMINAL_VERIFIED"


@dataclass(frozen=True)
class TrackerConfig:
    advance_margin: float = 0.5   # min log-odds vs best rival speech class
    confirm_frames: int = 2       # sustained evidence frames to advance
    stall_budget: int = 8         # speech frames w/o advance before SUSPECT
    cap_frames: int | None = None # if set and len == cap while incomplete -> CAP_TRUNCATED


@dataclass
class TrackResult:
    states: list[str]
    cursor: list[int]              # cursor AFTER frame t (units evidenced)
    verdict: str
    verified_at: int | None        # first frame index latched TERMINAL_VERIFIED
    extra_speech_frames: int       # speech frames after verified completion
    stall_events: list[tuple[int, int]] = field(default_factory=list)  # (frame, unit)
    final_cursor: int = 0
    soft_completion: list[float] = field(default_factory=list)  # diagnostic alpha[n] per frame


def _validate(logp, target):
    logp = np.asarray(logp, dtype=np.float64)
    if logp.ndim != 2 or logp.shape[1] < 2:
        raise ValueError(f"logp must be [T, C+1] with C>=1, got shape {logp.shape}")
    if not np.all(np.isfinite(logp)):
        raise ValueError("logp contains non-finite values")
    target = [int(u) for u in target]
    if not target:
        raise ValueError("target must be non-empty")
    c = logp.shape[1] - 1
    if any(u < 0 or u >= c for u in target):
        raise ValueError(f"target units must be in [0,{c}), got {target}")
    return logp, target, c


def _soft_filter(logp, target, c_sil):
    """Forward-filtered cursor distribution (diagnostic only).

    alpha[k] = P(next unit to evidence is k) after frame t (k == n means
    done). Emission score for position k is logp[target_k]; silence
    frames freeze alpha. Verdicts never depend on this -- the hard
    evidence-gated cursor is the decision path.
    """
    n = len(target)
    T = logp.shape[0]
    alpha = np.zeros(n + 1)
    alpha[0] = 1.0
    out = []
    for t in range(T):
        row = logp[t]
        if int(np.argmax(row)) != c_sil:
            emit = np.array([row[target[k]] if k < n else 0.0 for k in range(n + 1)])
            emit -= emit.max()
            w = np.exp(emit)
            stay = alpha * w
            adv = np.zeros_like(alpha)
            adv[1:] = alpha[:-1] * w[1:] * 0.5
            alpha = stay + adv
            s = alpha.sum()
            if s > 0:
                alpha /= s
        out.append(float(alpha[n]))
    return out


def track(logp, target, config: TrackerConfig = TrackerConfig()) -> TrackResult:
    """Run the causal tracker. See module docstring for the contract."""
    logp, target, c = _validate(logp, target)
    sil = c  # silence column index
    n = len(target)
    T = logp.shape[0]
    soft = _soft_filter(logp, target, sil)

    states: list[str] = []
    cursor_hist: list[int] = []
    cursor = 0
    streak = 0          # sustained evidence frames for target[cursor]
    stall = 0           # speech frames since last advance
    suspect = False     # latched while stall budget exhausted at this unit
    verified_at: int | None = None
    extra = 0
    stall_events: list[tuple[int, int]] = []
    seen_speech = False

    for t in range(T):
        row = logp[t]
        top = int(np.argmax(row))
        if verified_at is not None:
            # Trailing frames of the final unit itself are tail, not extra.
            # Repeated-final-unit babble is indistinguishable at this
            # granularity (needs a duration model) -- documented limit.
            if top != sil and top != target[-1]:
                extra += 1
            states.append(TERMINAL_VERIFIED)
            cursor_hist.append(cursor)
            continue
        if top == sil:
            # Pause: freeze cursor/streak/stall; never advance, never suspect.
            states.append(PAUSE_INTERNAL if seen_speech else NOT_STARTED)
            cursor_hist.append(cursor)
            continue
        seen_speech = True
        cand = target[cursor]
        rival = max(row[j] for j in range(c) if j != cand) if c > 1 else -np.inf
        margin = float(row[cand] - rival)
        if margin >= config.advance_margin:
            streak += 1
        else:
            streak = 0
        stall += 1
        if streak >= config.confirm_frames:
            cursor += 1
            streak = 0
            stall = 0
            suspect = False
            if cursor == n:
                verified_at = t
                states.append(TERMINAL_VERIFIED)
                cursor_hist.append(cursor)
                continue
        if stall > config.stall_budget and not suspect:
            suspect = True
            stall_events.append((t, cursor))
        if suspect:
            states.append(SUSPECT_OMISSION)
        elif margin < config.advance_margin:
            states.append(UNCERTAIN)
        else:
            states.append(IN_PROGRESS)
        cursor_hist.append(cursor)

    if verified_at is not None:
        verdict = "COMPLETE_WITH_EXTRA" if extra > 0 else "COMPLETE"
    elif config.cap_frames is not None and T >= config.cap_frames:
        verdict = "CAP_TRUNCATED"
    elif suspect:
        verdict = f"STALLED_AT_{cursor}"
    else:
        verdict = "INCOMPLETE_PREFIX"
    return TrackResult(
        states=states, cursor=cursor_hist, verdict=verdict,
        verified_at=verified_at, extra_speech_frames=extra,
        stall_events=stall_events, final_cursor=cursor,
        soft_completion=soft,
    )

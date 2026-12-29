#!/usr/bin/env python3
"""C3 streaming stopping controller (2026-12-29, reviews/20261229_c3).

A small, pure-stdlib, deterministic state machine that decides, per latent
frame (12.5 fps in UPB), whether generation stops. It generalises the
Track-A zero-training controller (reviews/20261229_night/stage0/
controller_gen.py: winsorized causal-p90 decoded-RMS activity with hysteresis,
silence hangover 12f / min_active 8 / min_frames 16, optional native-EOS veto)
with the C2 learned heads (upbn/objective3.py C2 block): a progress head
predicting remaining-content fraction in [0, 1] (sigmoid on z_cond) and an
acoustic-ending head (logit on z_cond, frame >= speech_end), plus the native
EOS logit (out_eos on z).

Design rules (fail closed, mirroring AGENTS.md gate policy):
- Uncertain or incomplete is NEVER labelled success. Success reasons are only
  emitted when the preset's evidence actually fires; everything else ends in
  a FAILED_* reason.
- Every sequence terminates by max_frames (hard bound), whatever the signals.
- Any non-finite present signal (NaN/inf in eos/progress/ending/rms_db)
  terminates immediately as FAILED_NUMERICAL. Silence must therefore be
  encoded as a finite low rms_db (e.g. -70), not -inf.
- Missing progress where the preset requires it latches `uncertain` and
  suppresses all success stops (pause/recovery path instead).
- Sustained progress regression (increase > jump_eps over the running
  minimum, for jump_sustain consecutive frames) latches `uncertain` and
  suppresses all success stops. This is the repetition guard.
- RMS activity thresholds carry an absolute floor (rms_floor_db, default
  -60 dBFS): without it the causal-p90 estimator reactivates on constant
  silence once the buffer median collapses to the silence value, which
  breaks stall/pause accounting on long horizons. DEVIATION from Track A
  v1 (Neon review 2026-12-29): any absolute floor changes behaviour when
  speech p90 is soft (with -60 dBFS the exit threshold clamps only below
  p90 < -38 dBFS, the enter threshold below p90 < -46 dBFS); preset B is
  therefore "Track A v1 + floor/stall guard", not bit-exact v1. The
  winsorized-p90 median collapse on >50%-quiet histories is retained
  Track-A behaviour (parity), documented in _winsorized_p90.
- RMS silence stops are vetoed while progress_remaining > veto_eps (the
  learned analogue of Track A's EOS veto), so a genuine internal pause or a
  quiet final consonant cannot be cut while the progress head still reports
  content remaining.
- Sustained silence with incomplete/uncertain progress beyond pause_budget
  enters bounded RECOVERY windows (counted attempts); exhausting them ends
  as FAILED_UNCERTAIN_END. Silence from the very start (never any activity)
  ends as FAILED_STALLED. Progress incomplete at the hard bound ends as
  FAILED_BOUNDED, never as success.

Presets (signal subsets, for matched comparisons through one code path):
  A native-only        eos threshold + countdown (Track-A generator rule)
  B rms-only           Track A v1 exactly (winsorized causal p90, hangover 12,
                       min_active 8, min_frames 16) -> COMPLETE_RMS
  C progress-only      remaining < eps sustained -> COMPLETE_PROGRESS
  D progress+rms       progress complete + RMS hangover (progress-vetoed)
                       -> COMPLETE_PROGRESS_RMS
  E progress+ending+rms  D plus ending-head confirmation (babble can stop)
                       -> COMPLETE_PROGRESS_RMS
  F full               E plus native EOS as one vote / veto -> COMPLETE_FULL

ClockTracker is a drop-in replacement for the progress signal (remaining
estimated from elapsed frames vs a reference duration, as in the C2 clock
baseline clip(1 - t/t_ref, 0, 1)); feeding its output as
FrameSignals.progress_remaining runs the identical controller code path,
which is the matched control for the learned head.

Memory is bounded: the RMS history is a ring buffer of at most
config.rms_window values; all other state is O(1) counters. No model or
third-party imports; step() is a pure function of (config, signals so far).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum

__all__ = [
    "State",
    "TerminationReason",
    "FrameSignals",
    "StepResult",
    "ControllerConfig",
    "StreamingController",
    "ClockTracker",
    "clock_remaining",
    "preset_config",
    "PRESET_ALIASES",
]

FPS = 12.5  # UPB latent frame rate (frames per second); 12f hangover = 0.96 s


class State(Enum):
    STARTING = "STARTING"
    SPEAKING = "SPEAKING"
    INTERNAL_PAUSE = "INTERNAL_PAUSE"
    CONTENT_COMPLETE = "CONTENT_COMPLETE"
    FINALIZING = "FINALIZING"
    RECOVERY = "RECOVERY"
    FINISHED = "FINISHED"
    FAILED = "FAILED"


class TerminationReason(Enum):
    COMPLETE_NATIVE_EOS = "COMPLETE_NATIVE_EOS"
    COMPLETE_PROGRESS = "COMPLETE_PROGRESS"
    COMPLETE_PROGRESS_RMS = "COMPLETE_PROGRESS_RMS"
    COMPLETE_FULL = "COMPLETE_FULL"
    # Track-A v1 rms-only hangover stop (preset B). Kept distinct from
    # COMPLETE_PROGRESS_RMS so rms-only results are never read as
    # progress-confirmed.
    COMPLETE_RMS = "COMPLETE_RMS"
    # Tier-2 acoustic-verifier successes (G-50Hz-v2 design, 2026-12-29
    # architecture round): COMPLETE_VERIFIED requires in-inventory
    # acoustic confirmation; the PARTIAL_OOV label downgrades provenance
    # when OOV phones were wildcarded. Tier 1 never emits either.
    COMPLETE_VERIFIED = "COMPLETE_VERIFIED"
    COMPLETE_PARTIAL_OOV_VERIFIED = "COMPLETE_PARTIAL_OOV_VERIFIED"
    FAILED_OMISSION = "FAILED_OMISSION"      # verifier LLR collapse sustained
    FAILED_REPETITION = "FAILED_REPETITION"  # verifier shadow-track repeat
    FAILED_BOUNDED = "FAILED_BOUNDED"
    FAILED_BABBLE = "FAILED_BABBLE"  # sustained activity after content-complete
    FAILED_NUMERICAL = "FAILED_NUMERICAL"
    FAILED_STALLED = "FAILED_STALLED"
    FAILED_UNCERTAIN_END = "FAILED_UNCERTAIN_END"


@dataclass
class FrameSignals:
    """Per-frame inference signals read by the controller.

    eos_logit:           native EOS logit (out_eos on z), or None if absent.
    progress_remaining:  learned remaining-content fraction in [0, 1] with
                         frame-start semantics (value at the start of this
                         frame), or None if the head is unavailable/absent.
    ending_logit:        acoustic-ending head logit (high = acoustic done),
                         or None if absent.
    rms_db:              decoded-audio RMS of this frame in dBFS (finite;
                         use a low finite value such as -70 for silence).

    Serving contract (Neon review 2026-12-29 — wiring hazards):
    - progress_remaining MUST be post-sigmoid head output on z_cond.float()
      (the training-time input of the C2 progress head); ending_logit MUST
      be the raw (pre-sigmoid) ending-head logit on the same z_cond.float().
      Passing a raw progress logit instead of the sigmoid output fails
      closed (out-of-range -> FAILED_NUMERICAL), never silently clamps
      beyond a 1e-4 tolerance.
    - eos_logit under CFG is out_eos(z_guided) (the serving-loop value);
      document which branch a deployment feeds — the controller does not
      recompute it.
    - rms_db for frame t is available only AFTER sampling/decoding frame t,
      while progress/ending for frame t are computed from z before frame t
      is sampled. Callers must step() once per emitted frame in that order;
      StepResult.frame (inclusive index of the frame just consumed) is the
      stop index a serving loop should break on after emitting that frame.
    frame_index:         caller-supplied frame counter (the controller also
                         keeps its own count and uses the larger of the two
                         for the hard bound, so a stuck index still bounds).
    """

    eos_logit: float | None = None
    progress_remaining: float | None = None
    ending_logit: float | None = None
    rms_db: float = -80.0
    frame_index: int = 0
    # Tier-2 known-text verifier (G-50Hz-v2 DP state aggregated to this
    # 12.5 Hz frame; all None/absent = verifier unavailable -> fail closed
    # when use_verifier is set). ver_completed is the DP's monotonic
    # latch; ver_llr_win is the mean Viterbi-vs-Viterbi LLR delta over the
    # recent VAD-active window; ver_oov_frac is the per-utterance OOV
    # phone fraction (constant per utterance).
    ver_completed: bool | None = None
    ver_llr_ok: bool | None = None
    ver_llr_win: float | None = None
    ver_repeat: bool = False
    ver_oov_frac: float | None = None
    ver_vad_active: bool | None = None  # any-VAD subframe in this latent frame


@dataclass(frozen=True)
class StepResult:
    state: State
    should_stop: bool
    reason: TerminationReason | None = None
    frame: int = -1  # controller-effective index of the frame just consumed


def clock_remaining(frame_index: int, reference_frames: int) -> float:
    """Clock-baseline remaining fraction: clip(1 - t/t_ref, 0, 1).

    Same formula as the C2 free-running clock baseline (c2_auc.py)."""
    if reference_frames <= 0:
        raise ValueError(f"reference_frames must be > 0, got {reference_frames}")
    return min(1.0, max(0.0, 1.0 - frame_index / reference_frames))


class ClockTracker:
    """Drop-in progress-signal replacement estimated from elapsed frames.

    Stateless given the frame index: step(t) == clock_remaining(t, ref).
    Construct with reference_frames, or reference_seconds at FPS=12.5.
    Feed the output as FrameSignals.progress_remaining to run the identical
    controller code path with the clock instead of the learned head.
    """

    def __init__(self, reference_frames: int | None = None,
                 reference_seconds: float | None = None, fps: float = FPS):
        if reference_frames is None:
            if reference_seconds is None:
                raise ValueError("ClockTracker needs reference_frames or reference_seconds")
            reference_frames = max(1, int(round(reference_seconds * fps)))
        if reference_frames <= 0:
            raise ValueError(f"reference_frames must be > 0, got {reference_frames}")
        self.reference_frames = int(reference_frames)

    def step(self, frame_index: int) -> float:
        return clock_remaining(frame_index, self.reference_frames)

    __call__ = step

    def signals(self, base: FrameSignals) -> FrameSignals:
        """Return a copy of `base` with progress_remaining from the clock."""
        return replace(base, progress_remaining=self.step(base.frame_index))


def _median(sorted_vals: list[float]) -> float:
    n = len(sorted_vals)
    mid = n // 2
    if n % 2:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile (numpy default semantics), sorted input."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    rank = q * (n - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, n - 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _winsorized_p90(values) -> float:
    """Track-A winsorized causal p90: cap at 3*median, then 90th percentile."""
    svals = sorted(values)
    med = _median(svals)
    if med > 0:
        cap = 3.0 * med
        svals = [v if v < cap else cap for v in svals]
    return _percentile(svals, 0.90)


@dataclass
class ControllerConfig:
    """Configuration for StreamingController. Use preset_config(name) for the
    matched-comparison presets A-F, then override individual fields with
    dataclasses.replace as needed (e.g. a smaller max_frames in tests)."""

    name: str = "custom"
    # Signal subset actually used for decisions. Present-but-unused signals
    # are still finite-checked (fail closed); missing *unused* signals are
    # inert. Missing *required* progress latches `uncertain` (see module doc).
    use_eos: bool = False
    use_progress: bool = False
    use_ending: bool = False
    use_rms: bool = False
    # Hard bound: step() always terminates by this frame.
    max_frames: int = 750  # 60 s at 12.5 fps
    # Native EOS (preset A rule, replicated from controller_gen.py).
    eos_threshold: float = 0.0
    eos_countdown: int = 5
    # Track-A veto: rms hangover vote blocked while eos_logit <= eos_veto
    # (only when use_eos and eos_veto is not None; preset F sets -8.0).
    eos_veto: float | None = None
    # RMS activity (Track A v1 defaults).
    hangover: int = 12
    # M-R2 Tier-1 dual regime (preset R, 0 = disabled = legacy behavior):
    # once progress is complete, a SHORT hangover releases the stop;
    # sustained RMS activity after completion is FAILED_BABBLE (never
    # gated on the ending head — babble is loud, ending is a silence head).
    hangover_done: int = 0
    babble_guard_frames: int = 0
    # Tier-2 verifier (preset M2). When use_verifier and the utterance is
    # in-inventory (ver_oov_frac <= failover frac), Tier-1 successes are
    # suppressed: only the conjunctive Tier-2 latch may succeed. Above the
    # failover fraction Tier 1 remains available (downgraded provenance).
    use_verifier: bool = False
    verifier_oov_failover_frac: float = 0.25
    ver_llr_collapse_threshold: float = -1.0
    ver_llr_sustain: int = 3
    ver_post_latch_babble_frames: int = 6
    ver_tail_timeout_frames: int = 25  # latched-but-LLR-bad silence -> FAILED_OMISSION
    verifier_require_progress: bool = False  # ablation knob: conjoin r_cap
    min_active: int = 8
    min_frames: int = 16
    rms_window: int = 512       # ring-buffer bound for the p90 history
    rms_enter_ratio: float = 0.12   # inactive -> active above 0.12 * p90
    rms_exit_ratio: float = 0.05    # active -> inactive below 0.05 * p90
    rms_floor_db: float = -60.0     # absolute floor on both thresholds (deviation, see module doc)
    # Progress head.
    progress_eps: float = 0.05      # remaining <= eps counts as complete
    progress_sustain: int = 3       # consecutive frames <= eps required
    progress_warmup_frames: int = 3  # initial tracker frames excluded from min/jump stats
    veto_eps: float = 0.05          # rms stop vetoed while remaining > veto_eps
    # Ending head.
    ending_threshold: float = 0.0   # logit above this counts as acoustic done
    ending_sustain: int = 3
    # Pause / recovery / stall.
    pause_budget: int = 50          # 4.0 s of silence tolerated in a pause
    recovery_window: int = 25       # frames per recovery attempt (2.0 s)
    max_recovery_attempts: int = 2
    # Progress-regression (repetition) guard.
    jump_eps: float = 0.15
    jump_sustain: int = 5

    def __post_init__(self):
        if self.max_frames <= 0:
            raise ValueError("max_frames must be > 0")
        if self.hangover <= 0 or self.min_active < 0 or self.min_frames < 0:
            raise ValueError("hangover > 0 and min_active/min_frames >= 0 required")
        if self.hangover_done < 0 or self.babble_guard_frames < 0:
            raise ValueError("hangover_done/babble_guard_frames must be >= 0 (0 disables)")
        if not (0.0 <= self.verifier_oov_failover_frac <= 1.0):
            raise ValueError("verifier_oov_failover_frac must lie in [0, 1]")
        if not math.isfinite(self.ver_llr_collapse_threshold):
            raise ValueError("ver_llr_collapse_threshold must be finite")
        if self.ver_llr_sustain < 1 or self.ver_post_latch_babble_frames < 1:
            raise ValueError("ver_llr_sustain/ver_post_latch_babble_frames must be >= 1")
        if self.progress_sustain <= 0 or self.ending_sustain <= 0:
            raise ValueError("sustain counts must be > 0")
        if self.rms_window <= 0:
            raise ValueError("rms_window must be > 0")
        if self.pause_budget < 0 or self.recovery_window <= 0 or self.max_recovery_attempts < 0:
            raise ValueError("pause_budget >= 0, recovery_window > 0, attempts >= 0 required")
        if not (0.0 <= self.progress_eps <= 1.0 and 0.0 <= self.veto_eps <= 1.0):
            raise ValueError("progress_eps/veto_eps must lie in [0, 1]")
        if not (math.isfinite(self.jump_eps) and 0.0 < self.jump_eps <= 1.0):
            raise ValueError("jump_eps must be finite and in (0, 1]")
        if self.jump_sustain < 1 or self.progress_warmup_frames < 0:
            raise ValueError("jump_sustain >= 1 and progress_warmup_frames >= 0 required")
        if not math.isfinite(self.ending_threshold):
            raise ValueError("ending_threshold must be finite")
        if self.eos_veto is not None and not math.isfinite(self.eos_veto):
            raise ValueError("eos_veto must be finite or None")
        if not (math.isfinite(self.rms_enter_ratio) and math.isfinite(self.rms_exit_ratio)
                and 0.0 < self.rms_exit_ratio <= self.rms_enter_ratio):
            raise ValueError("rms ratios must be finite with 0 < exit <= enter")
        if not math.isfinite(self.rms_floor_db):
            raise ValueError("rms_floor_db must be finite")
        if not math.isfinite(self.eos_threshold) or self.eos_countdown < 0:
            raise ValueError("eos_threshold finite and eos_countdown >= 0 required")

    @classmethod
    def preset(cls, name: str) -> "ControllerConfig":
        return preset_config(name)


PRESET_ALIASES = {
    "a": "A", "native": "A", "native_only": "A", "native-only": "A",
    "b": "B", "rms": "B", "rms_only": "B", "rms-only": "B", "tracka": "B",
    "c": "C", "progress": "C", "progress_only": "C", "progress-only": "C",
    "d": "D", "progress_rms": "D", "progress+rms": "D",
    "e": "E", "progress_ending_rms": "E", "progress+ending+rms": "E",
    "f": "F", "full": "F",
    "r": "R", "rcap": "R", "r_cap": "R", "m_r2": "R", "mr2": "R",
    "m2": "M2", "tier2": "M2", "m_r2_t2": "M2",
}


def preset_config(name: str, **overrides) -> ControllerConfig:
    """Matched-comparison presets A-F (see module docstring for semantics)."""
    key = PRESET_ALIASES.get(str(name).strip().lower())
    if key is None:
        raise ValueError(f"unknown preset {name!r}; aliases: {sorted(PRESET_ALIASES)}")
    base = ControllerConfig(name=key)
    if key == "A":  # native-only: threshold + countdown, no other gates
        cfg = replace(base, use_eos=True, min_frames=0, min_active=0)
    elif key == "B":  # Track A v1 exactly
        cfg = replace(base, use_rms=True)  # hangover 12 / min_active 8 / min_frames 16 defaults
    elif key == "C":
        cfg = replace(base, use_progress=True)
    elif key == "D":
        cfg = replace(base, use_progress=True, use_rms=True)
    elif key == "E":
        cfg = replace(base, use_progress=True, use_ending=True, use_rms=True)
    elif key == "R":  # M-R2 Tier 1: progress signal carries r_cap semantics
        # (capped remaining phones, upbn/progress_labels.capped_remaining);
        # dual-regime hangover + babble guard; short pause budget while
        # incomplete (1.5 s — calibration item for Gate-0, see LAN_PLAN).
        cfg = replace(base, use_progress=True, use_rms=True,
                      hangover_done=4, babble_guard_frames=5, pause_budget=19)
    elif key == "M2":  # M-R2 integrated: Tier-1 R + conjunctive Tier-2 verifier
        cfg = replace(base, use_progress=True, use_rms=True, use_verifier=True,
                      hangover_done=4, babble_guard_frames=5, pause_budget=19)
    else:  # F: full, eos as one vote + Track-A-style veto (ONF used -8)
        cfg = replace(base, use_eos=True, use_progress=True, use_ending=True,
                      use_rms=True, eos_veto=-8.0)
    cfg.name = key
    return replace(cfg, **overrides) if overrides else cfg


def _progress_reason(cfg: ControllerConfig) -> TerminationReason:
    if cfg.use_eos and cfg.use_ending and cfg.use_rms:
        return TerminationReason.COMPLETE_FULL
    if cfg.use_rms or cfg.use_ending:
        return TerminationReason.COMPLETE_PROGRESS_RMS
    return TerminationReason.COMPLETE_PROGRESS


class StreamingController:
    """Streaming stopping controller. Feed one FrameSignals per frame via
    step(); it returns (state, should_stop, reason) as a StepResult tuple.

    Once terminal (FINISHED/FAILED) the result latches: further step() calls
    return the same terminal result unchanged. Counters are public read-only
    diagnostics (active_frames, silence_run, recovery_attempts, uncertain,
    last_active_frame, rms_buffer_len)."""

    def __init__(self, config: ControllerConfig):
        self.config = config
        self._seen = 0                      # internal frame count (next index)
        self._terminal: StepResult | None = None
        # RMS activity (Track A estimator, ring-buffered history).
        self._rms_hist: deque = deque(maxlen=config.rms_window)
        self._rms_active = False
        self.active_frames = 0
        self.silence_run = 0
        self.last_active_frame: int | None = None
        self._active_now = False
        # Progress tracking.
        self._progress_run = 0              # consecutive frames <= eps
        self._progress_min: float | None = None
        self._jump_run = 0
        self.uncertain = False              # latched; suppresses all success
        self._post_done_active_run = 0      # M-R2 babble guard counter
        # Tier-2 verifier state.
        self._ver_failover = False
        self._ver_completed_latest = False
        self._ver_collapse_run = 0
        self._ver_postlatch_active_run = 0
        self._ver_sil_run = 0
        self._ver_act_run = 0
        # Ending tracking.
        self._ending_run = 0
        # Native EOS countdown (Track A semantics; -1 = not armed).
        self._last_eos: float | None = None
        self._eos_cd = -1
        self._eos_expiries = 0  # diagnostic count of countdown completions
        # Recovery.
        self.recovery_attempts = 0
        self._recovery_active = False
        self._recovery_left = 0

    @property
    def rms_buffer_len(self) -> int:
        return len(self._rms_hist)

    @property
    def terminal(self) -> bool:
        return self._terminal is not None

    def _finish(self, state: State, reason: TerminationReason, frame: int = -1) -> StepResult:
        self._terminal = StepResult(state, True, reason, frame=frame)
        return self._terminal

    def _update_rms(self, rms_db: float, t: int) -> None:
        cfg = self.config
        lin = 10.0 ** (rms_db / 20.0)
        self._rms_hist.append(lin)
        p90 = _winsorized_p90(self._rms_hist)
        floor_lin = 10.0 ** (cfg.rms_floor_db / 20.0)
        if self._rms_active and lin < max(cfg.rms_exit_ratio * p90, floor_lin):
            self._rms_active = False
        elif not self._rms_active and lin > max(cfg.rms_enter_ratio * p90, floor_lin):
            self._rms_active = True
        self._active_now = self._rms_active
        if self._rms_active:
            self.active_frames += 1
            self.silence_run = 0
            self.last_active_frame = t
        else:
            self.silence_run += 1

    def _update_progress(self, prog: float | None, t: int = 0) -> None:
        cfg = self.config
        if prog is None:  # required signal missing -> uncertain, no success
            self.uncertain = True
            self._progress_run = 0
            self._jump_run = 0
            return
        if t < cfg.progress_warmup_frames:
            # Tracker warm-up: lead-in frames (often a saturated ~1.0) must
            # not poison the running minimum used by the jump guard.
            if prog <= cfg.progress_eps:
                self._progress_run += 1
            else:
                self._progress_run = 0
            return
        if self._progress_min is None or prog < self._progress_min:
            self._progress_min = prog
            self._jump_run = 0
        elif prog > self._progress_min + cfg.jump_eps:
            self._jump_run += 1
            if self._jump_run >= cfg.jump_sustain:
                self.uncertain = True
        else:
            self._jump_run = 0
        if prog <= cfg.progress_eps:
            self._progress_run += 1
        else:
            self._progress_run = 0

    def _update_ending(self, ending: float | None) -> None:
        cfg = self.config
        if ending is None:  # required signal missing -> uncertain (fail closed)
            self.uncertain = True
            self._ending_run = 0
            return
        if ending > cfg.ending_threshold:
            self._ending_run += 1
        else:
            self._ending_run = 0

    def _update_eos(self, eos: float | None) -> bool:
        """Track-A countdown (parity with controller_gen.py: arm on the first
        frame above threshold, decrement every frame, so countdown N fires
        at t_cross+N-1 and N=0 fires identically to N=1; a missing eos
        freezes the countdown — step() latches `uncertain` separately).
        Returns True on frames where the countdown has completed AND eos is
        currently above threshold. If eos drops at/below threshold while
        the countdown sits at 0, the expiry is voided and the countdown is
        re-armable (no sticky-0 reuse for preset F's eos vote)."""
        cfg = self.config
        if eos is None:
            return False
        if eos > cfg.eos_threshold and self._eos_cd < 0:
            self._eos_cd = cfg.eos_countdown
        if self._eos_cd > 0:
            self._eos_cd -= 1
        if self._eos_cd == 0:
            if eos <= cfg.eos_threshold:
                self._eos_cd = -1  # stale expiry voided; re-armable
                return False
            self._eos_expiries += 1
            return True
        return False

    def _progress_complete(self) -> bool:
        return self._progress_run >= self.config.progress_sustain

    def _update_recovery(self) -> TerminationReason | None:
        """Bounded recovery on sustained silence with incomplete/uncertain
        progress. Returns FAILED_UNCERTAIN_END when attempts are exhausted."""
        cfg = self.config
        incomplete = not self._progress_complete()
        if self._recovery_active:
            if self._active_now:
                self._recovery_active = False  # speech resumed; attempt counted
                self._recovery_left = 0
                return None
            self._recovery_left -= 1
            if self._recovery_left > 0:
                return None
            if self.recovery_attempts >= cfg.max_recovery_attempts:
                return TerminationReason.FAILED_UNCERTAIN_END
            self.recovery_attempts += 1
            self._recovery_left = cfg.recovery_window
            return None
        if (self.silence_run > cfg.pause_budget and self.active_frames > 0
                and (incomplete or self.uncertain or self._progress_complete())):
            if self.recovery_attempts >= cfg.max_recovery_attempts:
                return TerminationReason.FAILED_UNCERTAIN_END
            self.recovery_attempts += 1
            self._recovery_active = True
            self._recovery_left = cfg.recovery_window
        return None

    def _success_reason(self, t: int, prog: float | None,
                        eos_expired_now: bool) -> TerminationReason | None:
        cfg = self.config
        if self.uncertain:
            return None  # uncertain suppresses every success path (fail closed)
        min_ok = t >= cfg.min_frames
        if cfg.use_progress:
            if not min_ok:
                return None
            if cfg.use_rms and self.active_frames < cfg.min_active:
                return None
            eos_vetoed = (cfg.use_eos and cfg.eos_veto is not None
                          and self._last_eos is not None
                          and self._last_eos <= cfg.eos_veto)
            eff_hangover = (cfg.hangover_done if (cfg.hangover_done > 0
                                                  and self._progress_complete())
                            else cfg.hangover)
            hangover_met = (cfg.use_rms and self.silence_run >= eff_hangover
                            and not eos_vetoed)
            ending_met = cfg.use_ending and self._ending_run >= cfg.ending_sustain
            # EOS vote: countdown completed AND eos currently above threshold
            # (a stale latched expiry from an earlier spike does not confirm).
            eos_vote = (cfg.use_eos and self._eos_cd == 0
                        and self._last_eos is not None
                        and self._last_eos > cfg.eos_threshold)
            progress_only = not (cfg.use_rms or cfg.use_ending or cfg.use_eos)
            # Primary: learned content complete + at least one confirmation
            # (progress-only preset C needs no second signal).
            if self._progress_complete() and (progress_only or hangover_met
                                              or ending_met or eos_vote):
                return _progress_reason(cfg)
            # RMS path: hangover stop not vetoed by progress (remaining at or
            # below veto_eps), sustained for >= 2 frames so a single-frame
            # progress dip during a pause cannot bypass completeness. With
            # veto_eps == progress_eps this only fires ahead of the sustain
            # count; a looser veto_eps trades cut risk.
            if (hangover_met and prog is not None and prog <= cfg.veto_eps
                    and self._progress_run >= 2):
                return _progress_reason(cfg)
            return None
        if cfg.use_eos and eos_expired_now and min_ok:
            return TerminationReason.COMPLETE_NATIVE_EOS
        if (cfg.use_rms and self.silence_run >= cfg.hangover
                and self.active_frames >= cfg.min_active and min_ok):
            return TerminationReason.COMPLETE_RMS
        return None

    def _state(self) -> State:
        cfg = self.config
        if self._recovery_active:
            return State.RECOVERY
        if self.uncertain:
            # Never report completion states while uncertain (Neon review).
            if cfg.use_rms and self.silence_run > 0 and self.active_frames > 0:
                return State.INTERNAL_PAUSE
            return State.SPEAKING
        if cfg.use_verifier and self._ver_completed_latest and not self._ver_failover:
            return State.FINALIZING
        if cfg.use_progress and self._progress_complete():
            confirming = (self._ending_run > 0 or self._eos_cd > 0
                          or (cfg.use_rms and self.silence_run > 0))
            return State.FINALIZING if confirming else State.CONTENT_COMPLETE
        has_spoken = (self.active_frames > 0 if cfg.use_rms
                      else self._progress_min is not None and self._progress_min < 1.0)
        if cfg.use_rms and self.silence_run > 0 and self.active_frames > 0:
            return State.INTERNAL_PAUSE
        if not has_spoken and self._seen <= 1:
            return State.STARTING
        if not has_spoken and cfg.use_rms:
            return State.STARTING
        return State.SPEAKING

    def step(self, signals: FrameSignals) -> StepResult:
        if self._terminal is not None:
            return self._terminal
        cfg = self.config
        # Fail closed on any non-finite present signal, used or not.
        for val in (signals.eos_logit, signals.progress_remaining,
                    signals.ending_logit, signals.rms_db,
                    signals.ver_llr_win, signals.ver_oov_frac):
            if val is not None and not math.isfinite(val):
                return self._finish(State.FAILED, TerminationReason.FAILED_NUMERICAL,
                                    frame=self._seen)
        try:
            caller_idx = int(signals.frame_index)
        except (TypeError, ValueError, OverflowError):
            return self._finish(State.FAILED, TerminationReason.FAILED_NUMERICAL,
                                frame=self._seen)
        # Effective frame: caller's index, but never behind our own count.
        t = max(caller_idx, self._seen)
        self._seen = t + 1
        self._last_eos = signals.eos_logit
        prog = signals.progress_remaining
        if prog is not None:
            prog = float(prog)
            if prog < -1e-4 or prog > 1.0 + 1e-4:
                # Out-of-range by more than float noise: almost certainly a
                # raw logit wired where post-sigmoid output belongs. Fail
                # closed; never silently clamp a serving-contract violation.
                return self._finish(State.FAILED, TerminationReason.FAILED_NUMERICAL, frame=t)
            prog = min(1.0, max(0.0, prog))
        if cfg.use_rms:
            if signals.rms_db is None:
                return self._finish(State.FAILED, TerminationReason.FAILED_NUMERICAL, frame=t)
            rms_val = float(signals.rms_db)
            if rms_val < -200.0 or rms_val > 50.0:
                return self._finish(State.FAILED, TerminationReason.FAILED_NUMERICAL, frame=t)
            self._update_rms(rms_val, t)
        if cfg.use_eos and signals.eos_logit is None:
            self.uncertain = True  # required signal missing: no success path
        if cfg.use_progress:
            self._update_progress(prog, t)
        if cfg.use_ending:
            self._update_ending(signals.ending_logit)
        eos_expired_now = self._update_eos(signals.eos_logit) if cfg.use_eos else False
        # Tier-2 authority pre-ingestion (Helium Q5): failover/completion
        # known BEFORE Tier-1 babble guard and recovery, which must not
        # abort a healthy Tier-2 utterance on Tier-1 signals alone.
        tier2_authoritative = False
        if cfg.use_verifier and signals.ver_oov_frac is not None:
            if not (0.0 <= signals.ver_oov_frac <= 1.0):
                return self._finish(State.FAILED, TerminationReason.FAILED_NUMERICAL, frame=t)
            self._ver_failover = signals.ver_oov_frac > cfg.verifier_oov_failover_frac
            # Authoritative from frame 0 (in-inventory + signals present):
            # Tier-1 babble/recovery must not preempt Tier-2 verdicts.
            tier2_authoritative = not self._ver_failover
        # Never spoke + sustained silence: stalled, not a pause.
        if cfg.use_rms and self.active_frames == 0 and self.silence_run > cfg.pause_budget:
            return self._finish(State.FAILED, TerminationReason.FAILED_STALLED, frame=t)
        if cfg.use_rms and cfg.use_progress and not tier2_authoritative:
            failed = self._update_recovery()
            if failed is not None:
                return self._finish(State.FAILED, failed, frame=t)
        # M-R2 babble guard: sustained RMS activity AFTER content-complete
        # is failure, never success — and never conditioned on the ending
        # (silence) head, which cannot fire during loud babble. Uses the
        # RMS hysteresis state; quiet babble below rms_exit is a known
        # Tier-1 limitation (Tier-2 VAD territory), documented not hidden.
        if (cfg.babble_guard_frames > 0 and cfg.use_rms and cfg.use_progress
                and not tier2_authoritative):
            if (not self.uncertain and self._progress_complete() and self._active_now):
                self._post_done_active_run += 1
                if self._post_done_active_run >= cfg.babble_guard_frames:
                    return self._finish(State.FAILED, TerminationReason.FAILED_BABBLE, frame=t)
            elif not self._active_now:
                self._post_done_active_run = 0
        # --- Tier-2 known-text verifier (decoupled conjunctive auditor) ---
        ver_reason = None
        if cfg.use_verifier:
            if (signals.ver_completed is None or signals.ver_llr_ok is None
                    or signals.ver_llr_win is None or signals.ver_oov_frac is None
                    or not isinstance(signals.ver_repeat, bool)):
                self.uncertain = True  # required verifier signals missing
                self._ver_failover = False
                self._ver_completed_latest = False
            else:
                self._ver_failover = signals.ver_oov_frac > cfg.verifier_oov_failover_frac
                self._ver_completed_latest = bool(signals.ver_completed)
                # Tier-2 VAD counters (decoupled from RMS hysteresis when
                # the aggregator supplies ver_vad_active).
                if signals.ver_vad_active is not None:
                    if signals.ver_vad_active:
                        self._ver_act_run += 1
                        self._ver_sil_run = 0
                    else:
                        self._ver_sil_run += 1
                        self._ver_act_run = 0
                if not self._ver_failover:
                    if signals.ver_repeat:
                        return self._finish(State.FAILED, TerminationReason.FAILED_REPETITION, frame=t)
                    if not signals.ver_completed:
                        # Never-latch silence timeout (fault-injection
                        # finding 2026-12-29): speech stopped mid-utterance
                        # and the verifier never latched. Budget exceeds
                        # pause_budget so legitimate internal pauses (31f
                        # tested) never trip it; failure stays explicit.
                        neverlatch_sil = (self._ver_sil_run if signals.ver_vad_active is not None
                                          else self.silence_run)
                        if neverlatch_sil >= cfg.pause_budget + cfg.ver_tail_timeout_frames:
                            return self._finish(State.FAILED, TerminationReason.FAILED_OMISSION, frame=t)
                        if signals.ver_llr_win < cfg.ver_llr_collapse_threshold:
                            self._ver_collapse_run += 1
                            if self._ver_collapse_run >= cfg.ver_llr_sustain:
                                return self._finish(State.FAILED, TerminationReason.FAILED_OMISSION, frame=t)
                        else:
                            self._ver_collapse_run = 0
                    else:
                        self._ver_collapse_run = 0
                        postlatch_active = (self._ver_act_run > 0 if signals.ver_vad_active is not None
                                            else self._active_now)
                        if postlatch_active:
                            self._ver_postlatch_active_run += 1
                            if self._ver_postlatch_active_run >= cfg.ver_post_latch_babble_frames:
                                return self._finish(State.FAILED, TerminationReason.FAILED_BABBLE, frame=t)
                        else:
                            self._ver_postlatch_active_run = 0
                        # Latched but LLR-bad: bounded tail, never a hang.
                        tail_sil = (self._ver_sil_run if signals.ver_vad_active is not None
                                    else self.silence_run)
                        if not signals.ver_llr_ok and tail_sil >= cfg.ver_tail_timeout_frames:
                            return self._finish(State.FAILED, TerminationReason.FAILED_OMISSION, frame=t)
                        eff_sil_ok = (tail_sil >= (cfg.hangover_done or cfg.hangover)
                                      if signals.ver_vad_active is not None
                                      else (not cfg.use_rms or self.silence_run >= (cfg.hangover_done or cfg.hangover)))
                        if (signals.ver_llr_ok and not self.uncertain
                                and not self._ver_failover
                                and t >= cfg.min_frames
                                and (not cfg.verifier_require_progress or self._progress_complete())
                                and eff_sil_ok):
                            ver_reason = (TerminationReason.COMPLETE_VERIFIED
                                          if signals.ver_oov_frac == 0.0
                                          else TerminationReason.COMPLETE_PARTIAL_OOV_VERIFIED)
        if ver_reason is not None:
            return self._finish(State.FINISHED, ver_reason, frame=t)
        # Conjunctive Tier-2: in-inventory utterances may not succeed on
        # Tier-1 signals alone while the verifier is authoritative.
        reason = None
        if not (cfg.use_verifier and not self._ver_failover):
            reason = self._success_reason(t, prog, eos_expired_now)
        if reason is not None:
            return self._finish(State.FINISHED, reason, frame=t)
        if t >= cfg.max_frames - 1:  # hard bound; incomplete here is failure
            return self._finish(State.FAILED, TerminationReason.FAILED_BOUNDED, frame=t)
        return StepResult(self._state(), False, None, frame=t)

You are an independent reviewer for a new inference-time generation controller (C3) for UPB TTS. Read-only: do not edit, execute, launch jobs, access credentials, or grant GO.
First line MUST confirm the END OF INPUT marker and the number of FILE sections received. Classify findings CONFIRMED / RISK / QUESTION with file evidence. End with a clear verdict (ACCEPT / ACCEPT WITH FIXES / REJECT) and blocking items.

Context (measured): latent frame rate 12.5 fps; CFG=2 serving; native EOS logit is broken on long silences and pauses (stays < -4 to -13 in both); Track A RMS-only controller was falsified as a release gate (torture: served trail>2s 0/616 but p95 1.04s and 11/616 adjudicated content cuts). A C2 progress head trained on z_cond tracks remaining content free-running with MAE 0.039 vs clock 0.144 (same-pipeline CTC labels both sides — circularity flagged by forensic audit). C3 gives that head termination authority via presets A-F (signal subsets) plus a clock replacement control.

Verify in the actual code:
1. Invariants: bounded termination always; never success on silence/elapsed time alone; missing/invalid signals fail closed; NaN handling per signal; recovery bounded and counted; uncertain never labeled success.
2. Preset semantics: A replicates native threshold+countdown; B replicates Track A v1 (winsorized causal p90, hangover 12, min_active 8, min_frames 16) — check the -48 dBFS absolute floor deviation and 512-frame ring vs unbounded history.
3. Progress veto logic and regression/uncertainty latch correctness; frame-index hard bound robustness (stuck caller index).
4. Replay harness causality (no future peeking), equivalence of input forms.
5. Tests: do synthetic cases actually pin the semantics (exact stop frames), or could mutations survive (e.g. veto removed, latch removed, floor removed)?
6. Serving-integration risks when wired into a real generate loop (per-frame cost, dtype/device, z_cond vs z_guided choice — controller consumes progress_remaining computed by caller; is the contract clear about frame-start semantics?).

Files follow. END OF INPUT after the last file.

===== FILE: reviews/20261229_c3/controller.py =====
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
  -48 dBFS): without it the causal-p90 estimator reactivates on constant
  silence once the buffer median collapses to the silence value, which
  breaks stall/pause accounting on long horizons. The floor is below the
  Track-A ratio thresholds whenever normal speech sets the p90, so preset B
  behaviour on speech-led sequences is unchanged.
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
    FAILED_BOUNDED = "FAILED_BOUNDED"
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
    frame_index:         caller-supplied frame counter (the controller also
                         keeps its own count and uses the larger of the two
                         for the hard bound, so a stuck index still bounds).
    """

    eos_logit: float | None = None
    progress_remaining: float | None = None
    ending_logit: float | None = None
    rms_db: float = -80.0
    frame_index: int = 0


@dataclass(frozen=True)
class StepResult:
    state: State
    should_stop: bool
    reason: TerminationReason | None = None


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
    min_active: int = 8
    min_frames: int = 16
    rms_window: int = 512       # ring-buffer bound for the p90 history
    rms_enter_ratio: float = 0.12   # inactive -> active above 0.12 * p90
    rms_exit_ratio: float = 0.05    # active -> inactive below 0.05 * p90
    rms_floor_db: float = -48.0     # absolute floor on both thresholds (see doc)
    # Progress head.
    progress_eps: float = 0.05      # remaining <= eps counts as complete
    progress_sustain: int = 3       # consecutive frames <= eps required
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
        if self.progress_sustain <= 0 or self.ending_sustain <= 0:
            raise ValueError("sustain counts must be > 0")
        if self.rms_window <= 0:
            raise ValueError("rms_window must be > 0")
        if self.pause_budget < 0 or self.recovery_window <= 0 or self.max_recovery_attempts < 0:
            raise ValueError("pause_budget >= 0, recovery_window > 0, attempts >= 0 required")
        if not (0.0 <= self.progress_eps <= 1.0 and 0.0 <= self.veto_eps <= 1.0):
            raise ValueError("progress_eps/veto_eps must lie in [0, 1]")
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
        # Ending tracking.
        self._ending_run = 0
        # Native EOS countdown (Track A semantics; -1 = not armed).
        self._last_eos: float | None = None
        self._eos_cd = -1
        self._eos_expired_ever = False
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

    def _finish(self, state: State, reason: TerminationReason) -> StepResult:
        self._terminal = StepResult(state, True, reason)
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

    def _update_progress(self, prog: float | None) -> None:
        cfg = self.config
        if prog is None:  # required signal missing -> uncertain, no success
            self.uncertain = True
            self._progress_run = 0
            self._jump_run = 0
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
        if ending is not None and ending > cfg.ending_threshold:
            self._ending_run += 1
        else:
            self._ending_run = 0

    def _update_eos(self, eos: float | None) -> bool:
        """Track-A countdown. Returns True on the frame the countdown hits 0.
        A missing eos freezes the countdown (no trigger, no decrement)."""
        cfg = self.config
        if eos is None:
            return False
        if eos > cfg.eos_threshold and self._eos_cd < 0:
            self._eos_cd = cfg.eos_countdown
        if self._eos_cd > 0:
            self._eos_cd -= 1
        if self._eos_cd == 0:
            self._eos_expired_ever = True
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
                and (incomplete or self.uncertain)):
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
            hangover_met = (cfg.use_rms and self.silence_run >= cfg.hangover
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
            # below veto_eps). With veto_eps == progress_eps this only fires
            # ahead of the sustain count; a looser veto_eps trades cut risk.
            if hangover_met and prog is not None and prog <= cfg.veto_eps:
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
                    signals.ending_logit, signals.rms_db):
            if val is not None and not math.isfinite(val):
                return self._finish(State.FAILED, TerminationReason.FAILED_NUMERICAL)
        # Effective frame: caller's index, but never behind our own count.
        t = max(int(signals.frame_index), self._seen)
        self._seen = t + 1
        self._last_eos = signals.eos_logit
        prog = signals.progress_remaining
        if prog is not None:
            prog = min(1.0, max(0.0, float(prog)))  # clamp head/clock output
        if cfg.use_rms:
            self._update_rms(float(signals.rms_db), t)
        if cfg.use_progress:
            self._update_progress(prog)
        if cfg.use_ending:
            self._update_ending(signals.ending_logit)
        eos_expired_now = self._update_eos(signals.eos_logit) if cfg.use_eos else False
        # Never spoke + sustained silence: stalled, not a pause.
        if cfg.use_rms and self.active_frames == 0 and self.silence_run > cfg.pause_budget:
            return self._finish(State.FAILED, TerminationReason.FAILED_STALLED)
        if cfg.use_rms and cfg.use_progress:
            failed = self._update_recovery()
            if failed is not None:
                return self._finish(State.FAILED, failed)
        reason = self._success_reason(t, prog, eos_expired_now)
        if reason is not None:
            return self._finish(State.FINISHED, reason)
        if t >= cfg.max_frames - 1:  # hard bound; incomplete here is failure
            return self._finish(State.FAILED, TerminationReason.FAILED_BOUNDED)
        return StepResult(self._state(), False, None)

===== FILE: reviews/20261229_c3/replay.py =====
#!/usr/bin/env python3
"""Offline causal replay harness for the C3 controller (2026-12-29).

Pure functions over recorded per-frame signals: no model imports, no numpy
requirement (any sequence type works; numpy arrays are read elementwise).
Feed the same signal sequences a serving loop would produce (eos logit,
progress remaining, ending logit, rms_db per frame) through a fresh
StreamingController and get the stop frame, termination reason, per-frame
state trajectory, and an estimate of served trail frames (frames served
after the last RMS-active frame up to the stop frame; None when the preset
does not use RMS or nothing was ever active).

Input forms accepted by coerce_signals():
  - list[FrameSignals]
  - list[dict] with any of eos/eos_logit, progress/progress_remaining,
    ending/ending_logit, rms_db/rms, frame_index (missing -> None / -80 dB)
  - dict of sequences {eos: [...], progress: [...], ending: [...],
    rms_db: [...]} (all provided sequences must share one length)

usage (self-demo): python3 reviews/20261229_c3/replay.py
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Load the sibling controller module by path (robust to sys.path contents).
_spec = importlib.util.spec_from_file_location(
    "c3_controller", Path(__file__).resolve().with_name("controller.py"))
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)

ControllerConfig = _mod.ControllerConfig
FrameSignals = _mod.FrameSignals
State = _mod.State
StreamingController = _mod.StreamingController
TerminationReason = _mod.TerminationReason
preset_config = _mod.preset_config

__all__ = ["ReplayResult", "coerce_signals", "replay"]


@dataclass
class ReplayResult:
    stop_frame: int | None          # frame_index where the controller stopped
    reason: TerminationReason | None
    state: State                    # final state (non-terminal if data ran out)
    terminated: bool
    frames_fed: int
    served_trail_frames: int | None  # stop_frame - last_active_frame (RMS presets)
    last_active_frame: int | None
    states: list = field(default_factory=list)  # per-frame states fed


def _as_float_or_none(v):
    return None if v is None else float(v)


def coerce_signals(data) -> list:
    """Normalise any accepted input form to a list[FrameSignals]."""
    if isinstance(data, dict):
        keys = {}
        for canon, aliases in (("eos_logit", ("eos", "eos_logit")),
                               ("progress_remaining", ("progress", "progress_remaining")),
                               ("ending_logit", ("ending", "ending_logit")),
                               ("rms_db", ("rms_db", "rms"))):
            for a in aliases:
                if a in data:
                    keys[canon] = data[a]
                    break
        lengths = {len(v) for v in keys.values()}
        if len(lengths) > 1:
            raise ValueError(f"signal sequences differ in length: {sorted(lengths)}")
        n = lengths.pop() if lengths else 0
        out = []
        for t in range(n):
            out.append(FrameSignals(
                eos_logit=_as_float_or_none(keys["eos_logit"][t]) if "eos_logit" in keys else None,
                progress_remaining=_as_float_or_none(keys["progress_remaining"][t])
                if "progress_remaining" in keys else None,
                ending_logit=_as_float_or_none(keys["ending_logit"][t]) if "ending_logit" in keys else None,
                rms_db=float(keys["rms_db"][t]) if "rms_db" in keys else -80.0,
                frame_index=t))
        return out
    out = []
    for t, item in enumerate(data):
        if isinstance(item, FrameSignals):
            out.append(item)
        elif isinstance(item, dict):
            def pick(*names, default=None):
                for nm in names:
                    if nm in item:
                        return item[nm]
                return default
            out.append(FrameSignals(
                eos_logit=_as_float_or_none(pick("eos", "eos_logit")),
                progress_remaining=_as_float_or_none(pick("progress", "progress_remaining")),
                ending_logit=_as_float_or_none(pick("ending", "ending_logit")),
                rms_db=float(pick("rms_db", "rms", default=-80.0)),
                frame_index=int(pick("frame_index", default=t))))
        else:
            raise TypeError(f"unsupported per-frame item type: {type(item)!r}")
    return out


def replay(data, config: ControllerConfig) -> ReplayResult:
    """Run one fresh controller over `data` until it stops or data ends."""
    ctrl = StreamingController(config)
    signals = coerce_signals(data)
    states = []
    stop_frame = None
    reason = None
    final_state = State.STARTING
    fed = 0
    for sig in signals:
        result = ctrl.step(sig)
        fed += 1
        states.append(result.state)
        final_state = result.state
        if result.should_stop:
            # Controller's effective frame is max(caller index, internal
            # 0-based count); fed-1 is the internal index of this frame.
            stop_frame = max(int(sig.frame_index), fed - 1)
            reason = result.reason
            break
    trail = None
    if stop_frame is not None and ctrl.last_active_frame is not None:
        trail = stop_frame - ctrl.last_active_frame
    return ReplayResult(stop_frame=stop_frame, reason=reason, state=final_state,
                        terminated=stop_frame is not None, frames_fed=fed,
                        served_trail_frames=trail,
                        last_active_frame=ctrl.last_active_frame, states=states)


def _demo() -> int:
    n = 120
    progress = [min(1.0, max(0.0, 1.0 - t / 36.0)) for t in range(n)]
    rms_db = [-20.0] * 30 + [-70.0] * (n - 30)
    data = {"progress": progress, "rms_db": rms_db,
            "eos": [-2.0] * n, "ending": [-3.0] * n}
    for preset in ("B", "C", "D", "E", "F"):
        r = replay(data, preset_config(preset))
        print(f"preset {preset}: stop={r.stop_frame} reason={r.reason.value if r.reason else None} "
              f"trail={r.served_trail_frames}f")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())

===== FILE: tests/test_c3_controller.py =====
"""Synthetic adversarial tests for the C3 streaming controller.

Deterministic (seeded where randomness is used). Signals are built per
segment: (n_frames, rms_db, prog_start, prog_end) with frame-start linear
progress interpolation at 12.5 fps (12f = 0.96 s). Loud = -20 dBFS,
quiet final consonant = -50 dBFS, silence = -70 dBFS (finite, per contract).
"""
import dataclasses
import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C3_DIR = ROOT / "reviews" / "20261229_c3"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


replay_mod = _load("c3_replay", C3_DIR / "replay.py")
ctrl = sys.modules["c3_controller"]  # registered by replay.py's sibling load

FrameSignals = ctrl.FrameSignals
State = ctrl.State
Reason = ctrl.TerminationReason
preset_config = ctrl.preset_config
ClockTracker = ctrl.ClockTracker
StreamingController = ctrl.StreamingController
replay = replay_mod.replay

LOUD, QUIET, SIL = -20.0, -50.0, -70.0
SUCCESS = {Reason.COMPLETE_NATIVE_EOS, Reason.COMPLETE_PROGRESS,
           Reason.COMPLETE_PROGRESS_RMS, Reason.COMPLETE_FULL, Reason.COMPLETE_RMS}


def _series(spec, n, t):
    if spec is None:
        return None
    if callable(spec):
        return spec(t)
    if isinstance(spec, (list, tuple)):
        return spec[t]
    return float(spec)


def build(n, segments, eos=None, ending=None):
    """segments: list of (count, rms_db, prog_start, prog_end). prog frame-start
    linear within a segment; prog_start None -> progress missing there."""
    rms, prog = [], []
    for count, r, p0, p1 in segments:
        for i in range(count):
            rms.append(r)
            if p0 is None:
                prog.append(None)
            else:
                end = p0 if p1 is None else p1
                prog.append(p0 + (end - p0) * (i / count))
    assert len(rms) >= n, "segments must cover n frames"
    return [FrameSignals(eos_logit=_series(eos, n, t),
                         progress_remaining=prog[t],
                         ending_logit=_series(ending, n, t),
                         rms_db=rms[t], frame_index=t) for t in range(n)]


def genuine_seq(n=160):
    """Speech 30f (progress 1->0), silence after. D-stop expected at 41:
    progress <=eps from t29 (sustained t31), hangover 12 from t30 -> t41."""
    return build(n, [(30, LOUD, 1.0, 0.0), (n - 30, SIL, 0.0, 0.0)])


def drive(signals, cfg):
    c = StreamingController(cfg)
    results = [c.step(s) for s in signals]
    return c, results


# ---------------------------------------------------------------- presets B/A

def test_tracka_b_fidelity_exact():
    cfg = preset_config("B")
    assert (cfg.hangover, cfg.min_active, cfg.min_frames) == (12, 8, 16)  # Track A v1
    sigs = build(80, [(20, LOUD, None, None), (60, SIL, None, None)])
    r = replay(sigs, cfg)
    assert r.reason == Reason.COMPLETE_RMS
    assert r.stop_frame == 31  # silence from t20, 12th silent frame is t31
    assert r.served_trail_frames == 12


def test_tracka_b_min_active_gate():
    sigs = build(80, [(5, LOUD, None, None), (75, SIL, None, None)])
    r = replay(sigs, preset_config("B", max_frames=60))
    assert r.reason == Reason.FAILED_BOUNDED  # never 8 active frames: no success
    assert r.stop_frame == 59


def test_native_a_countdown_exact():
    eos = lambda t: 5.0 if t >= 10 else -2.0
    sigs = build(40, [(40, LOUD, None, None)], eos=eos)
    r = replay(sigs, preset_config("A", eos_countdown=3))
    assert r.reason == Reason.COMPLETE_NATIVE_EOS
    assert r.stop_frame == 12  # Track A semantics: crossing t10, cd 3->2->1->0 at t12


# ------------------------------------------------------------------ pauses

def _pause_seq(pause_frames):
    segs = [(20, LOUD, 1.0, 0.45), (pause_frames, SIL, 0.45, 0.45),
            (32, LOUD, 0.45, 0.0), (90, SIL, 0.0, 0.0)]
    return build(sum(c for c, *_ in segs), segs)


def test_genuine_pause_not_cut():
    for pause in (6, 20, 38):  # 0.5 s, 1.6 s, ~3 s at 12.5 fps
        sigs = _pause_seq(pause)
        c, results = drive(sigs, preset_config("D"))
        assert all(not r.should_stop for r in results[20:20 + pause])
        assert results[22].state == State.INTERNAL_PAUSE
        assert results[-1].reason == Reason.COMPLETE_PROGRESS_RMS
        assert c.terminal and results[-1].state == State.FINISHED


def test_quiet_final_consonant_progress_veto():
    # 20f of quiet (-50 dB, below RMS exit) while progress falls 0.35 -> 0.02.
    sigs = build(130, [(30, LOUD, 1.0, 0.35), (20, QUIET, 0.35, 0.02),
                       (80, SIL, 0.02, 0.0)])
    rb = replay(sigs, preset_config("B"))
    rd = replay(sigs, preset_config("D"))
    assert rb.reason == Reason.COMPLETE_RMS and rb.stop_frame == 41  # B cuts on hangover
    assert rd.reason == Reason.COMPLETE_PROGRESS_RMS
    assert rd.stop_frame == 49  # D waits: progress still > veto_eps at t41..48
    assert rd.stop_frame > rb.stop_frame


# ------------------------------------------------------- premature native EOS

def test_premature_native_eos_progress_high():
    eos = lambda t: 6.0 if 10 <= t < 25 else -2.0
    sigs = build(160, [(30, LOUD, 1.0, 0.0), (130, SIL, 0.0, 0.0)], eos=eos)
    ra = replay(sigs, preset_config("A"))
    assert ra.reason == Reason.COMPLETE_NATIVE_EOS and ra.stop_frame == 14
    for preset in ("D", "E", "F"):  # progress gates every success stop here
        r = replay(sigs, preset_config(preset))
        assert r.stop_frame == 41 and r.reason not in (Reason.COMPLETE_NATIVE_EOS,)
    assert replay(sigs, preset_config("F")).reason == Reason.COMPLETE_FULL


def test_eos_veto_f_blocks_rms_path_then_ending():
    eos = lambda t: -13.0 if t >= 35 else -1.0  # Track A ONF-style deep veto
    ending = lambda t: 4.0 if t >= 70 else -3.0
    sigs = build(140, [(30, LOUD, 1.0, 0.0), (110, SIL, 0.0, 0.0)],
                 eos=eos, ending=ending)
    c, results = drive(sigs, preset_config("F"))
    assert all(not r.should_stop for r in results[41:70])  # hangover met but vetoed
    assert results[-1].reason == Reason.COMPLETE_FULL
    assert replay(sigs, preset_config("E")).stop_frame == 41  # E has no eos veto


# ------------------------------------------------- completion / babble / trail

def test_long_silence_after_completion_early_stop():
    r = replay(genuine_seq(), preset_config("D"))
    assert r.reason == Reason.COMPLETE_PROGRESS_RMS and r.stop_frame == 41
    assert r.served_trail_frames == 12  # == hangover; not hundreds of frames


def test_babble_after_completion_ending_confirms_E_only():
    ending = lambda t: 4.0 if t >= 80 else -3.0
    sigs = build(150, [(60, LOUD, 1.0, 0.0), (90, LOUD, 0.0, 0.0)], ending=ending)
    rE = replay(sigs, preset_config("E"))
    assert rE.reason == Reason.COMPLETE_PROGRESS_RMS and rE.stop_frame == 82
    rD = replay(sigs, preset_config("D", max_frames=150))
    assert rD.reason == Reason.FAILED_BOUNDED and rD.stop_frame == 149  # stalls bounded
    assert State.CONTENT_COMPLETE in rD.states  # progress done, audio never confirms
    sigs_noend = build(150, [(60, LOUD, 1.0, 0.0), (90, LOUD, 0.0, 0.0)], ending=-3.0)
    assert replay(sigs_noend, preset_config("E", max_frames=150)).reason == Reason.FAILED_BOUNDED


def test_progress_only_c_ignores_rms():
    sigs = build(150, [(60, LOUD, 1.0, 0.0), (90, LOUD, 0.0, 0.0)])  # loud babble forever
    rc = replay(sigs, preset_config("C"))
    assert rc.reason == Reason.COMPLETE_PROGRESS and rc.stop_frame == 60  # sustain lands t60 (t57 is float-just above eps)
    rb = replay(sigs, preset_config("B", max_frames=150))
    assert rb.reason == Reason.FAILED_BOUNDED


# ------------------------------------------- missing / stalled / uncertain END

def test_missing_final_word_uncertain_end():
    sigs = build(180, [(30, LOUD, 1.0, 0.35), (150, SIL, 0.30, 0.30)])
    c, results = drive(sigs, preset_config("D"))
    assert results[-1].reason == Reason.FAILED_UNCERTAIN_END
    assert results[-1].reason not in SUCCESS
    assert c.recovery_attempts == 2
    assert State.RECOVERY in [r.state for r in results]


def test_missing_progress_no_success():
    sigs = build(180, [(30, LOUD, None, None), (150, SIL, None, None)])
    c, results = drive(sigs, preset_config("D"))
    assert c.uncertain  # required signal missing latches uncertain
    assert results[-1].reason == Reason.FAILED_UNCERTAIN_END
    sigs_c = build(130, [(130, LOUD, None, None)])
    rc = replay(sigs_c, preset_config("C", max_frames=120))
    assert rc.reason == Reason.FAILED_BOUNDED and rc.reason not in SUCCESS


def test_repetition_progress_regression_uncertain():
    sigs = build(190, [(30, LOUD, 1.0, 0.2), (20, LOUD, 0.55, 0.55),
                       (20, LOUD, 0.55, 0.0), (120, SIL, 0.0, 0.0)])
    c, results = drive(sigs, preset_config("D"))
    assert c.uncertain  # 0.55 vs running min ~0.23: sustained jump > 0.15
    assert results[-1].reason == Reason.FAILED_UNCERTAIN_END
    assert all(r.reason not in SUCCESS for r in results if r.reason)


def test_stall_never_active():
    sigs = build(90, [(90, SIL, 1.0, 1.0)])
    r = replay(sigs, preset_config("D"))
    assert r.reason == Reason.FAILED_STALLED and r.state == State.FAILED
    assert r.stop_frame <= 51


# ------------------------------------------------------------ numerical / bound

def test_nan_and_inf_failed_numerical():
    base = genuine_seq()
    cases = [("D", "progress_remaining", 5, float("nan")),
             ("D", "rms_db", 2, float("nan")),
             ("A", "eos_logit", 3, float("inf")),
             ("E", "ending_logit", 4, float("nan"))]
    for preset, field_name, at, bad in cases:
        sigs = list(base)
        sigs[at] = dataclasses.replace(sigs[at], **{field_name: bad})
        r = replay(sigs, preset_config(preset))
        assert r.reason == Reason.FAILED_NUMERICAL and r.state == State.FAILED
        assert r.stop_frame == at


def test_hard_bound_respected():
    scenarios = [
        build(300, [(60, LOUD, 1.0, 0.0), (240, LOUD, 0.0, 0.0)]),  # D babble, no ending
        build(300, [(300, LOUD, None, None)]),                     # C missing progress
        build(300, [(60, LOUD, 1.0, 0.0), (240, LOUD, 0.0, 0.0)], ending=-3.0),  # F no confirmation
    ]
    for sigs, preset, bound in [(scenarios[0], "D", 150), (scenarios[1], "C", 120),
                                (scenarios[2], "F", 150)]:
        r = replay(sigs, preset_config(preset, max_frames=bound))
        assert r.terminated and r.stop_frame == bound - 1
        assert r.reason == Reason.FAILED_BOUNDED


# ---------------------------------------------------------------- clock control

def test_clock_tracker_same_code_path():
    clock = ClockTracker(reference_frames=40)
    assert clock.step(0) == 1.0 and clock.step(20) == 0.5
    assert clock.step(40) == 0.0 and clock.step(100) == 0.0  # clipped, c2_auc formula
    sigs = [FrameSignals(progress_remaining=clock.step(t), rms_db=LOUD,
                         frame_index=t) for t in range(100)]
    rc = replay(sigs, preset_config("C"))
    assert rc.reason == Reason.COMPLETE_PROGRESS and rc.stop_frame == 41  # t38 float-just above eps; sustain t39..41
    sigs_d = [dataclasses.replace(s, rms_db=(LOUD if t < 30 else SIL))
              for t, s in enumerate(sigs)]
    rd = replay(sigs_d, preset_config("D"))
    assert rd.reason == Reason.COMPLETE_PROGRESS_RMS and rd.stop_frame == 41
    # Same preset/code path with the learned-style head stops earlier (t31):
    rh = replay(genuine_seq(), preset_config("C"))
    assert rh.reason == Reason.COMPLETE_PROGRESS and rh.stop_frame == 31


# ------------------------------------------------------- determinism / memory

def test_determinism_seeded_noisy_progress():
    rng = random.Random(99)
    jitter = [rng.uniform(-0.02, 0.02) for _ in range(160)]
    sigs = genuine_seq()
    sigs = [dataclasses.replace(s, progress_remaining=max(
        0.0, min(1.0, (s.progress_remaining or 0.0) + jitter[s.frame_index])))
        for s in sigs]
    r1 = replay(sigs, preset_config("D"))
    r2 = replay(sigs, preset_config("D"))
    assert r1.reason == Reason.COMPLETE_PROGRESS_RMS
    assert (r1.stop_frame, r1.reason, r1.states) == (r2.stop_frame, r2.reason, r2.states)


def test_bounded_memory_and_terminal_latch():
    c = StreamingController(preset_config("D", max_frames=100_000))
    for t in range(2000):
        c.step(FrameSignals(progress_remaining=1.0, rms_db=LOUD, frame_index=t))
    assert not c.terminal
    assert c.rms_buffer_len <= 512  # ring buffer bound, never the full history
    c2, results = drive(genuine_seq(), preset_config("B"))
    stop_result = results[-1]
    assert stop_result.should_stop
    for t in range(5):
        again = c2.step(FrameSignals(rms_db=LOUD, frame_index=500 + t))
        assert again == stop_result  # terminal result latches unchanged


# ---------------------------------------------------------------- replay forms

def test_replay_input_forms_equivalent():
    sigs = genuine_seq()
    as_dicts = {"eos": [s.eos_logit for s in sigs],
                "progress": [s.progress_remaining for s in sigs],
                "ending": [s.ending_logit for s in sigs],
                "rms_db": [s.rms_db for s in sigs]}
    as_rows = [{"eos_logit": s.eos_logit, "progress_remaining": s.progress_remaining,
                "rms_db": s.rms_db, "frame_index": s.frame_index} for s in sigs]
    cfg = preset_config("D")
    r1, r2, r3 = replay(sigs, cfg), replay(as_dicts, cfg), replay(as_rows, cfg)
    assert (r1.stop_frame, r1.reason, r1.served_trail_frames) == \
           (r2.stop_frame, r2.reason, r2.served_trail_frames) == \
           (r3.stop_frame, r3.reason, r3.served_trail_frames)


def test_state_trajectory_leading_silence_finalizing():
    sigs = build(130, [(3, SIL, 1.0, 1.0), (30, LOUD, 1.0, 0.0), (97, SIL, 0.0, 0.0)])
    r = replay(sigs, preset_config("D"))
    assert r.states[0] == State.STARTING
    assert r.states[5] == State.SPEAKING
    assert State.FINALIZING in r.states
    assert r.state == State.FINISHED and r.reason == Reason.COMPLETE_PROGRESS_RMS


===== FILE: upbn/objective3.py (C2 head training block) =====
    lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
    body_rng = rng_snapshot(normalized.device)                 # for the anchor teacher: same draws in the backbone too
    x, prefix = assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, T)
    mask = batch["mask"]
    eos_loss, eos_logits = _eos_loss(fl, z, mask)
    sel_z, target = z[mask].float(), normalized[mask].float()
    if fbm > 1:
        sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
    vec, metrics, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    total = flow_loss
    if eos_weight > 0:                       # never attach 0.0 * eos_loss to the graph
        total = total + eos_weight * eos_loss
    guided_loss = None
    eos_null_value = None
    guided_rows = 0
    if guided_weight > 0:
        eligible = keep_text & keep_voice    # only fully conditioned rows define a serving guided logit
        guided_rows = int(eligible.sum())
        if guided_rows > 0:
            _gsnap = rng_snapshot(normalized.device)
            _idx_dev, _idx_cpu = eligible.to(normalized.device), eligible.cpu()
            _false = torch.zeros(guided_rows, dtype=torch.bool, device=keep_text.device)
            rng_restore(body_rng)            # the null pass shares the conditioned pass's backbone draws
            _nx, _nprefix = assemble(fl, history[_idx_dev], text_emb[_idx_dev], lens[_idx_cpu],
                                     voice[_idx_dev], vframes[_idx_cpu], _false, _false)
            _nz = _backbone_z(fl, _nx, _nprefix, T)
            rng_restore(_gsnap)
            guided_loss, _ = _eos_loss(fl, _nz + guided_cfg * (z[_idx_dev] - _nz), mask[_idx_dev])
            total = total + guided_weight * guided_loss
            with torch.no_grad():            # telemetry only: watch for null-branch drift (Neon review)
                eos_null_value = float(_eos_loss(fl, _nz, mask[_idx_dev])[0].detach())
    progress_loss = ending_loss = None
    progress_frames = ending_frames = 0
    if progress_weight > 0 or ending_weight > 0:
        keep_t = keep_text.to(mask.device)
        if progress_weight > 0:
            pm = batch["progress_mask"].to(mask.device) & mask & keep_t[:, None]
            progress_frames = int(pm.sum())
            if progress_frames > 0:   # index first (sel_z pattern): dtype-safe, masked NaNs never enter
                pred = torch.sigmoid(progress_heads["progress"](z[pm].float())).squeeze(-1)
                tgt = batch["progress_remaining"].to(device=z.device, dtype=torch.float32)[pm]
                progress_loss = ((pred - tgt) ** 2).mean()
                total = total + progress_weight * progress_loss
        if ending_weight > 0:
            em = batch["ending_mask"].to(mask.device) & mask & keep_t[:, None]
            ending_frames = int(em.sum())
            if ending_frames > 0:
                logits_e = progress_heads["ending"](z[em].float()).squeeze(-1)
===== END OF INPUT =====

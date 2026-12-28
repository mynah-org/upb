#!/usr/bin/env python3
"""Revised causal terminal-silence gate (stdlib only, 20 ms frame levels).

Structural changes vs run-1 ``reviews/20261228_forensics/mitigation.py``
(each tied to a measured failure mechanism; see FORENSICS2.md):

1. **Pause-adaptive hangover.** The gate tracks the longest *completed*
   internal pause (>= ``pause_min_s``) seen so far in this utterance and
   sets ``hangover_eff = min(max(base_hangover_s,
   pause_factor * max_completed_pause_s), hangover_cap_s)``.  Pauses are
   speaker/utterance-rate dependent, so a fixed hangover cannot both
   ride over a slow speaker's clause pauses and trim a fast speaker's
   tail.  A pause in progress never raises its own threshold (only
   completed pauses count).  Fixes the ``fr__5232_..._altB`` false cut
   (0.92 s fatal pause after completed 0.70 s / 0.82 s pauses ->
   effective hangover 1.23 s) without a globally long hangover.

2. **Dual-threshold possible-activity with a bounded allowance.**
   Besides confident activity (run-1 threshold: ``> max(noise+10 dB,
   peak-45 dB)``; its noise follower is unchanged), frames above a low
   threshold (``> max(noise_low+3.5 dB, peak-55 dB)``) for >= 3
   consecutive frames count as *possible* speech (unvoiced fricatives,
   breath, quiet tails).  ``noise_low`` is a second follower updated
   only on non-confident frames (minima-controlled estimation): the
   high-threshold follower drifts up ~5 dB during a second of speech
   (rates inherited from run 1), which would lift the low threshold
   above a quiet fricative immediately after a vowel.  Possible-speech
   frames pause the hangover clock instead of letting it run, but only
   up to ``allowance_s`` cumulative since the last confident frame;
   after that the clock runs, so a continuous low-level noisy tail
   cannot hold the gate open forever.  This protects quiet terminal
   consonants; it does *not* by itself save either run-1 false cut
   (both fatal pauses are essentially floor-level silence), and the
   FORENSICS2 evaluation says so explicitly.

3. **Completion-conditional hard backstop.** ``completion`` is now
   ``None`` when the caller has *no* completion signal, vs a float in
   [0, 1] when a signal is present but incomplete.  The soft stop
   still requires ``completion >= completion_min`` and
   ``inactive >= hangover_eff``.  The hard backstop fires
   unconditionally *only if no completion signal has ever been
   present* (energy-only fallback, run-1 ``none`` ablation semantics
   moved to the hard backstop).  If a signal is present and says
   tokens remain, the silence gate never force-stops: termination
   then belongs to the decoder EOS head / frame cap, because a
   mid-utterance pause is causally indistinguishable from terminal
   silence at the energy level (the ``fr__4336_...`` 17.5 s pause).
   With a proxy completion that saturates early this still cannot
   save ``fr__4336_...`` (see FORENSICS2.md §3); with true token
   progress it can iff the post-pause burst carries unemitted tokens.

Everything else (causal noise follower, loudest-so-far peak term,
minimum-speech guard, prefix causality) is unchanged from run 1.
Operates on per-frame dBFS levels: no audio IO, no model, no
completion signal is derived inside this module.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GateConfig2:
    frame_s: float = 0.02
    base_hangover_s: float = 0.64
    pause_factor: float = 1.5
    hangover_cap_s: float = 1.92
    pause_min_s: float = 0.24
    hard_hangover_s: float = 3.0
    noise_margin_db: float = 10.0
    rel_range_db: float = 45.0
    low_margin_db: float = 3.5
    low_rel_range_db: float = 55.0
    possible_min_frames: int = 3
    allowance_s: float = 0.5
    min_speech_s: float = 0.3
    completion_min: float = 0.5
    noise_down: float = 0.20
    noise_up: float = 0.002


@dataclass
class GateDecision2:
    stop: bool
    reason: str  # "" | "complete" | "forced_hard_hangover" | "already_stopped"
    frame_index: int
    inactive_s: float = 0.0          # effective (allowance-paused) inactive seconds
    wall_inactive_s: float = 0.0     # wall-clock seconds since last confident frame
    speech_s: float = 0.0
    completion: float | None = None  # effective (latched) completion, None if absent
    hangover_eff_s: float = 0.0
    max_completed_pause_s: float = 0.0
    allowance_used_s: float = 0.0


class TerminalSilenceGate2:
    """Causal streaming gate; feed frames in order via :meth:`push`.

    ``push(level_dbfs, completion)``: ``completion=None`` means the
    caller has no completion signal for this frame (latched last
    present value is reused for the soft-stop test once any present
    value has been seen; the hard backstop is disabled from then on).
    """

    def __init__(self, cfg: GateConfig2 | None = None):
        self.cfg = cfg or GateConfig2()
        self.frame_index = -1
        self.noise_est: float | None = None
        self.noise_low_est: float | None = None
        self.peak_est: float | None = None
        self.speech_frames = 0
        self.last_confident_frame: int | None = None
        self.inactive_eff_s = 0.0
        self.allowance_used_s = 0.0
        self.possible_streak = 0
        self.max_completed_pause_s = 0.0
        self.present_ever = False
        self.last_present_completion: float | None = None
        self.stopped = False
        self.stop_frame: int | None = None
        self._stop_reason = ""

    # -- internals -----------------------------------------------------
    def _thr_high(self) -> float:
        assert self.noise_est is not None and self.peak_est is not None
        return max(self.noise_est + self.cfg.noise_margin_db,
                   self.peak_est - self.cfg.rel_range_db)

    def _thr_low(self) -> float:
        assert self.noise_low_est is not None and self.peak_est is not None
        return max(self.noise_low_est + self.cfg.low_margin_db,
                   self.peak_est - self.cfg.low_rel_range_db)

    @staticmethod
    def _follow(est: float | None, level_dbfs: float,
                down: float, up: float) -> float:
        if est is None:
            return level_dbfs
        if level_dbfs < est:
            return est + down * (level_dbfs - est)
        return est + up * (level_dbfs - est)

    def _update_noise(self, level_dbfs: float, confident: bool) -> None:
        # High-threshold follower: updated on every frame (run-1 behaviour).
        self.noise_est = self._follow(self.noise_est, level_dbfs,
                                      self.cfg.noise_down, self.cfg.noise_up)
        # Low-threshold follower: minima-controlled (non-confident only).
        if not confident:
            self.noise_low_est = self._follow(self.noise_low_est, level_dbfs,
                                              self.cfg.noise_down, self.cfg.noise_up)

    def hangover_eff_s(self) -> float:
        return min(max(self.cfg.base_hangover_s,
                       self.cfg.pause_factor * self.max_completed_pause_s),
                   self.cfg.hangover_cap_s)

    def _wall_inactive_s(self, i: int) -> float:
        if self.last_confident_frame is None:
            return (i + 1) * self.cfg.frame_s
        return (i - self.last_confident_frame) * self.cfg.frame_s

    def _speech_s(self) -> float:
        return self.speech_frames * self.cfg.frame_s

    def _decision(self, stop, reason, i, completion):
        return GateDecision2(
            stop=stop, reason=reason, frame_index=i,
            inactive_s=round(self.inactive_eff_s, 6),
            wall_inactive_s=round(self._wall_inactive_s(i), 6),
            speech_s=round(self._speech_s(), 6),
            completion=completion,
            hangover_eff_s=round(self.hangover_eff_s(), 6),
            max_completed_pause_s=round(self.max_completed_pause_s, 6),
            allowance_used_s=round(self.allowance_used_s, 6))

    def _fire(self, reason, i, completion):
        self.stopped = True
        self.stop_frame = i
        self._stop_reason = reason
        return self._decision(True, reason, i, completion)

    # -- public API ----------------------------------------------------
    def push(self, level_dbfs: float, completion: float | None = None) -> GateDecision2:
        cfg = self.cfg
        self.frame_index += 1
        i = self.frame_index
        if completion is not None:
            completion = min(1.0, max(0.0, float(completion)))
            self.present_ever = True
            self.last_present_completion = completion
        eff_completion = completion if completion is not None \
            else self.last_present_completion
        if self.stopped:
            return self._decision(True, "already_stopped", i, eff_completion)

        if self.peak_est is None or level_dbfs > self.peak_est:
            self.peak_est = level_dbfs
        confident = False
        possible = False
        if self.noise_est is not None and self.peak_est is not None:
            confident = level_dbfs > self._thr_high()
            possible = self.noise_low_est is not None and \
                level_dbfs > self._thr_low()
        self._update_noise(level_dbfs, confident)

        if confident:
            if self.last_confident_frame is not None:
                gap_s = (i - self.last_confident_frame - 1) * cfg.frame_s
                if gap_s >= cfg.pause_min_s and gap_s > self.max_completed_pause_s:
                    self.max_completed_pause_s = gap_s
            self.speech_frames += 1
            self.last_confident_frame = i
            self.inactive_eff_s = 0.0
            self.allowance_used_s = 0.0
            self.possible_streak = 0
        else:
            self.possible_streak = self.possible_streak + 1 if possible else 0
            is_possible_event = possible and \
                self.possible_streak >= cfg.possible_min_frames
            if is_possible_event and self.allowance_used_s < cfg.allowance_s:
                self.allowance_used_s = min(cfg.allowance_s,
                                             self.allowance_used_s + cfg.frame_s)
            else:
                self.inactive_eff_s += cfg.frame_s

        if self.last_confident_frame is not None and \
                self._speech_s() >= cfg.min_speech_s:
            if not self.present_ever and \
                    self.inactive_eff_s >= cfg.hard_hangover_s:
                return self._fire("forced_hard_hangover", i, eff_completion)
            if eff_completion is not None and \
                    eff_completion >= cfg.completion_min and \
                    self.inactive_eff_s >= self.hangover_eff_s():
                return self._fire("complete", i, eff_completion)
        return self._decision(False, "", i, eff_completion)

    @property
    def stop_reason(self) -> str:
        return self._stop_reason


def simulate_gate2(levels_dbfs, completions=None, cfg: GateConfig2 | None = None):
    """Run gate-2 causally over a level sequence.

    ``completions``: per-frame floats (present signal), ``None``
    entries (absent that frame), or ``None`` for the whole argument,
    which means present=1.0 everywhere (energy-only ablation,
    run-1-compatible).  Pass ``[None] * n`` for the absent-signal
    fallback semantics.  Returns ``stop_frame`` (or None), ``reason``,
    ``frames_saved``, and gate state at the stop (or at sequence end).
    """
    gate = TerminalSilenceGate2(cfg)
    n = len(levels_dbfs)
    if completions is None:
        completions = [1.0] * n
    last = None
    for i, lvl in enumerate(levels_dbfs):
        c = completions[i] if i < len(completions) else None
        last = gate.push(float(lvl), c)
        if last.stop:
            return {"stop_frame": last.frame_index, "reason": last.reason,
                    "frames_saved": n - 1 - last.frame_index,
                    "speech_s": last.speech_s,
                    "inactive_s": last.inactive_s,
                    "wall_inactive_s": last.wall_inactive_s,
                    "hangover_eff_s": last.hangover_eff_s,
                    "max_completed_pause_s": last.max_completed_pause_s,
                    "allowance_used_s": last.allowance_used_s}
    return {"stop_frame": None, "reason": "never_fired", "frames_saved": 0,
            "speech_s": round(gate._speech_s(), 6),
            "inactive_s": round(gate.inactive_eff_s, 6),
            "wall_inactive_s": round(gate._wall_inactive_s(gate.frame_index), 6) if n else 0.0,
            "hangover_eff_s": round(gate.hangover_eff_s(), 6),
            "max_completed_pause_s": round(gate.max_completed_pause_s, 6),
            "allowance_used_s": round(gate.allowance_used_s, 6)}


def stop_time_s(stop_frame, frame_s: float = 0.02):
    """End-of-stop-frame time in seconds (None stays None)."""
    if stop_frame is None:
        return None
    return round((stop_frame + 1) * frame_s, 3)

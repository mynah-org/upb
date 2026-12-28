#!/usr/bin/env python3
"""Causal terminal-silence gate for streaming TTS serving (stdlib only).

Design (baseline proposed in FORENSICS.md, implemented here as a tested
pure-Python module operating on per-frame levels, not samples):

The gate consumes one 20 ms frame level (RMS dBFS) at a time plus a
caller-supplied linguistic-completion signal in [0, 1].  It signals STOP
only when ALL of the following hold:

  1. speech activity has been seen for at least ``min_speech_s``;
  2. no frame has been speech-active for at least ``hangover_s``
     (the hangover rides over short internal pauses);
  3. linguistic completion evidence allows it
     (``completion >= completion_min``), i.e. the caller believes the
     requested text has been fully emitted.

A hard backstop fires at ``hard_hangover_s`` of inactivity regardless of
completion, so a missing completion signal cannot hang serving forever;
that stop is flagged ``forced`` in the reason.

Activity detection is causal and level-adaptive, in the spirit of
STIT ``speech_bounds`` but online: a frame is active when its level is
above ``max(noise_est + noise_margin_db, peak_est - rel_range_db)``.
``noise_est`` tracks the recent noise floor with fast-down / slow-up
minima following (only past frames are used); ``peak_est`` is the
loudest frame seen so far.  No future frames and no global loudest
frame are used, unlike an offline trim.

This module is an offline-simulation baseline, not a serving
integration: it does not read audio, run the model, or access EOS-head
probabilities.  ``completion`` is supplied by the caller; in a real
serving stack it would be derived from decoder state (target tokens
remaining / EOS-head evidence), which this module does not receive.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GateConfig:
    frame_s: float = 0.02
    hangover_s: float = 0.64
    hard_hangover_s: float = 3.0
    noise_margin_db: float = 10.0
    rel_range_db: float = 45.0
    min_speech_s: float = 0.3
    completion_min: float = 0.5
    # noise-floor follower rates (per frame, in dB space)
    noise_down: float = 0.20   # fast attack downward toward quieter frames
    noise_up: float = 0.002    # very slow upward drift


@dataclass
class GateDecision:
    stop: bool
    reason: str  # "" | "complete" | "forced_hard_hangover" | "already_stopped"
    frame_index: int
    inactive_s: float = 0.0
    speech_s: float = 0.0
    completion: float = 0.0


class TerminalSilenceGate:
    """Causal streaming gate; feed frames in order via :meth:`push`."""

    def __init__(self, cfg: GateConfig | None = None):
        self.cfg = cfg or GateConfig()
        self.frame_index = -1
        self.noise_est: float | None = None
        self.peak_est: float | None = None
        self.speech_frames = 0
        self.last_active_frame: int | None = None
        self.stopped = False
        self.stop_frame: int | None = None
        self._stop_reason = ""

    # -- internals -----------------------------------------------------
    def _threshold(self) -> float:
        assert self.noise_est is not None and self.peak_est is not None
        return max(self.noise_est + self.cfg.noise_margin_db,
                   self.peak_est - self.cfg.rel_range_db)

    def _update_noise(self, level_dbfs: float) -> None:
        if self.noise_est is None:
            self.noise_est = level_dbfs
            return
        if level_dbfs < self.noise_est:
            self.noise_est += self.cfg.noise_down * (level_dbfs - self.noise_est)
        else:
            self.noise_est += self.cfg.noise_up * (level_dbfs - self.noise_est)

    # -- public API ----------------------------------------------------
    def push(self, level_dbfs: float, completion: float = 0.0) -> GateDecision:
        cfg = self.cfg
        self.frame_index += 1
        i = self.frame_index
        completion = min(1.0, max(0.0, float(completion)))
        if self.stopped:
            return GateDecision(True, "already_stopped", i,
                                self._inactive_s(i), self._speech_s(), completion)

        if self.peak_est is None or level_dbfs > self.peak_est:
            self.peak_est = level_dbfs
        # Activity is judged against the threshold from *past* frames,
        # then the floor estimate absorbs this frame.
        active = False
        if self.noise_est is not None and self.peak_est is not None:
            active = level_dbfs > self._threshold()
        self._update_noise(level_dbfs)
        if active:
            self.speech_frames += 1
            self.last_active_frame = i

        inactive_s = self._inactive_s(i)
        speech_s = self._speech_s()
        if self.last_active_frame is not None and speech_s >= cfg.min_speech_s:
            if inactive_s >= cfg.hard_hangover_s:
                return self._fire("forced_hard_hangover", i, inactive_s,
                                  speech_s, completion)
            if inactive_s >= cfg.hangover_s and completion >= cfg.completion_min:
                return self._fire("complete", i, inactive_s, speech_s, completion)
        return GateDecision(False, "", i, inactive_s, speech_s, completion)

    def _speech_s(self) -> float:
        return self.speech_frames * self.cfg.frame_s

    def _inactive_s(self, i: int) -> float:
        if self.last_active_frame is None:
            return (i + 1) * self.cfg.frame_s
        return (i - self.last_active_frame) * self.cfg.frame_s

    def _fire(self, reason, i, inactive_s, speech_s, completion):
        self.stopped = True
        self.stop_frame = i
        self._stop_reason = reason
        return GateDecision(True, reason, i, inactive_s, speech_s, completion)

    @property
    def stop_reason(self) -> str:
        return self._stop_reason


def simulate_gate(levels_dbfs, completions=None, cfg: GateConfig | None = None):
    """Run the gate causally over a level sequence.

    Returns dict with ``stop_frame`` (index of the frame at which STOP
    fired, or None), ``reason``, and ``frames_saved`` relative to the
    full sequence length.  ``completions`` defaults to 1.0 (pure energy
    hangover, no linguistic evidence -- the ablation).
    """
    gate = TerminalSilenceGate(cfg)
    n = len(levels_dbfs)
    if completions is None:
        completions = [1.0] * n
    for i, lvl in enumerate(levels_dbfs):
        d = gate.push(float(lvl), float(completions[i]) if i < len(completions) else 0.0)
        if d.stop:
            return {"stop_frame": d.frame_index, "reason": d.reason,
                    "frames_saved": n - 1 - d.frame_index,
                    "speech_s": round(d.speech_s, 3),
                    "inactive_s": round(d.inactive_s, 3)}
    return {"stop_frame": None, "reason": "never_fired", "frames_saved": 0,
            "speech_s": round(gate._speech_s(), 3), "inactive_s": 0.0}


def naive_trim_stop_frame(frame_levels_rel_db, floor_db: float = 35.0):
    """Offline naive VAD trim: last frame within ``floor_db`` of the
    loudest frame (non-causal; uses the global loudest frame).
    ``frame_levels_rel_db`` are levels relative to the loudest frame
    (0 = loudest), as in ``stit.audio.frame_db``."""
    last = None
    for i, v in enumerate(frame_levels_rel_db):
        if v > -floor_db:
            last = i
    return last


def stop_time_s(stop_frame, frame_s: float = 0.02):
    """End-of-stop-frame time in seconds (None stays None)."""
    if stop_frame is None:
        return None
    return round((stop_frame + 1) * frame_s, 3)

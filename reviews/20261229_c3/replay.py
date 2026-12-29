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


def _is_signals_like(item) -> bool:
    """Duck-type check: accepts any FrameSignals-shaped object, including
    one loaded under a different module name (no isinstance identity trap)."""
    return all(hasattr(item, a) for a in
               ("eos_logit", "progress_remaining", "ending_logit", "rms_db", "frame_index"))


def coerce_signals(data) -> list:
    """Normalise any accepted input form to a list[FrameSignals].

    Dict-of-sequences forms accept an optional frame_index sequence and
    raise on unknown keys (a typo must not silently drop a signal channel).
    In dict forms, a None rms value encodes silence (-80 dBFS); in
    FrameSignals form, rms_db=None is preserved and the controller fails
    closed on it when RMS is enabled."""
    if isinstance(data, dict):
        keys = {}
        known = set()
        for canon, aliases in (("eos_logit", ("eos", "eos_logit")),
                               ("progress_remaining", ("progress", "progress_remaining")),
                               ("ending_logit", ("ending", "ending_logit")),
                               ("rms_db", ("rms_db", "rms")),
                               ("frame_index", ("frame_index", "frame"))):
            known.update(aliases)
            for a in aliases:
                if a in data:
                    keys[canon] = data[a]
                    break
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown signal keys: {sorted(unknown)}")
        lengths = {len(v) for v in keys.values()}
        if len(lengths) > 1:
            raise ValueError(f"signal sequences differ in length: {sorted(lengths)}")
        n = lengths.pop() if lengths else 0
        out = []
        for t in range(n):
            rms_v = keys["rms_db"][t] if "rms_db" in keys else None
            fi = keys["frame_index"][t] if "frame_index" in keys else None
            out.append(FrameSignals(
                eos_logit=_as_float_or_none(keys["eos_logit"][t]) if "eos_logit" in keys else None,
                progress_remaining=_as_float_or_none(keys["progress_remaining"][t])
                if "progress_remaining" in keys else None,
                ending_logit=_as_float_or_none(keys["ending_logit"][t]) if "ending_logit" in keys else None,
                rms_db=-80.0 if rms_v is None else float(rms_v),
                frame_index=t if fi is None else int(fi)))
        return out
    out = []
    for t, item in enumerate(data):
        if _is_signals_like(item):
            out.append(item)
        elif isinstance(item, dict):
            def pick(*names, default=None):
                for nm in names:
                    if nm in item:
                        return item[nm]
                return default
            rms_v = pick("rms_db", "rms", default=None)
            fi = pick("frame_index", default=None)
            out.append(FrameSignals(
                eos_logit=_as_float_or_none(pick("eos", "eos_logit")),
                progress_remaining=_as_float_or_none(pick("progress", "progress_remaining")),
                ending_logit=_as_float_or_none(pick("ending", "ending_logit")),
                rms_db=-80.0 if rms_v is None else float(rms_v),
                frame_index=t if fi is None else int(fi)))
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
            # The controller's own effective frame (max of caller index and
            # internal count, decided inside step()) — never recomputed here.
            stop_frame = result.frame if result.frame >= 0 else fed - 1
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

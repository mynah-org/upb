#!/usr/bin/env python3
"""Tests for mitigation2 (revised causal terminal-silence gate).

Run: python3 -m pytest -q reviews/20261228_eos2/forensics/test_mitigation2.py
Pure stdlib on synthetic 20 ms frame-level sequences; no audio/GPU.
The two regression tests distil the measured contours of the run-1
false cuts fr__fr__5232_2432_000076_altB (0.92 s fatal pause after
0.70 s / 0.82 s completed pauses, proxy completion already 1) and
fr__fr__4336_3731_000004 (1.14 s completed pause, then a 17.5 s pause
and a late burst) from reviews/20261228_forensics/ (see FORENSICS2.md).
Synthetic controls are labelled synthetic; levels are constants
(floor / speech / quiet), not recordings.
"""
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mitigation2 as M2

# run-1 gate, loaded by path for v1-vs-v2 regression contrasts
_spec = importlib.util.spec_from_file_location(
    "mitigation_v1", HERE.parent.parent / "20261228_forensics" / "mitigation.py")
M1 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = M1  # dataclasses need the module registered
_spec.loader.exec_module(M1)

N = -66.0   # floor for pause regressions (5232_altB p10 ~= -66.3)
S = -30.0   # speech


def run2(levels, comps=None, **cfgkw):
    gate = M2.TerminalSilenceGate2(M2.GateConfig2(**cfgkw))
    if comps is None:
        comps = [1.0] * len(levels)
    last = None
    for lvl, c in zip(levels, comps):
        last = gate.push(lvl, c)
        if last.stop:
            break
    return gate, last


# --- regression: fr__fr__5232_2432_000076_altB -------------------------------

def _levels_5232():
    # frames: lead5, sp50, pause35(0.70s), sp50, pause41(0.82s), sp50,
    # fatal pause46(0.92s) [231..276], sp100, tail200.  Completion 0 until
    # the segment before the fatal pause, then 1 (proxy85 saturated at
    # span ratio 1.31, as measured: first=1 at 7.88 s, fatal pause 9.12 s).
    levels = ([N] * 5 + [S] * 50 + [N] * 35 + [S] * 50 + [N] * 41 + [S] * 50
              + [N] * 46 + [S] * 100 + [N] * 200)
    comps = [0.0] * 231 + [1.0] * (len(levels) - 231)
    return levels, comps


def test_regression_5232_altB_v2_survives_fatal_pause_v1_cuts():
    levels, comps = _levels_5232()
    sim1 = M1.simulate_gate(levels, comps, M1.GateConfig(hangover_s=0.64))
    assert sim1["stop_frame"] is not None and 231 <= sim1["stop_frame"] <= 276
    sim2 = M2.simulate_gate2(levels, comps)
    # v2 must not stop inside the fatal pause; it stops in the final tail
    assert sim2["stop_frame"] is not None and sim2["stop_frame"] > 376
    assert sim2["reason"] == "complete"
    # adaptive hangover grew from completed pauses (0.82 s -> 1.23 s) before
    # the fatal pause, then to 1.38 s (0.92 s completed) for the final stop
    assert sim2["max_completed_pause_s"] == 0.92
    assert sim2["hangover_eff_s"] == 1.38


def test_regression_5232_completed_pause_growth_before_fatal():
    levels, comps = _levels_5232()
    gate = M2.TerminalSilenceGate2()
    eff_at_fatal = None
    for i, (lvl, c) in enumerate(zip(levels, comps)):
        d = gate.push(lvl, c)
        if i == 230:  # last confident frame before fatal pause
            eff_at_fatal = gate.hangover_eff_s()
        assert not d.stop or i > 376, f"stopped early at frame {i}"
    assert eff_at_fatal == 1.23  # 1.5 * 0.82 > 0.92 fatal pause


# --- regression: fr__fr__4336_3731_000004 ------------------------------------

def _levels_4336():
    # lead5, sp300, pause57(1.14s), sp30, long pause875(17.5s), burst90, tail100
    levels = ([N] * 5 + [S] * 300 + [N] * 57 + [S] * 30 + [N] * 875
              + [S] * 90 + [N] * 100)
    return levels


def test_regression_4336_proxy_completion_still_cuts_documented():
    # With saturating proxy completion (present=1 during the long pause)
    # NO causal energy rule with hangover <= 17.5 s can avoid firing
    # inside the pause; v2 pins this honest behaviour (eff hangover is
    # 1.71 s from the completed 1.14 s pause, still << 17.5 s).
    levels = _levels_4336()
    comps = [0.0] * 363 + [1.0] * (len(levels) - 363)
    sim = M2.simulate_gate2(levels, comps)
    assert sim["stop_frame"] is not None and 392 <= sim["stop_frame"] <= 1266
    assert sim["reason"] == "complete"
    assert sim["hangover_eff_s"] == 1.71


def test_regression_4336_present_incomplete_blocks_pause_cut():
    # Ideal token progress: completion stays present-but-0 while tokens
    # remain unemitted, becomes 1 only after the burst.  v2 must not
    # stop inside the 17.5 s pause (present-incomplete disables hard).
    levels = _levels_4336()
    burst_end = 5 + 300 + 57 + 30 + 875 + 90  # 1357
    comps = [0.0] * burst_end + [1.0] * (len(levels) - burst_end)
    sim = M2.simulate_gate2(levels, comps)
    assert sim["stop_frame"] is not None and sim["stop_frame"] >= burst_end
    assert sim["reason"] == "complete"
    assert sim["hangover_eff_s"] == 1.92  # capped (1.5 * 17.5 >> cap)


def test_absent_signal_fallback_forces_at_hard_hangover():
    levels = _levels_4336()
    sim = M2.simulate_gate2(levels, [None] * len(levels))
    assert sim["reason"] == "forced_hard_hangover"
    assert sim["stop_frame"] == 391 + 150  # 3.0 s into the long pause


# --- adaptive hangover mechanics ---------------------------------------------

def test_current_pause_does_not_raise_own_threshold():
    # No completed pause yet: a 2 s pause with completion=1 fires at the
    # base hangover (0.64 s), not at 1.5x its own length.
    levels = [N] * 5 + [S] * 50 + [N] * 200
    gate, d = run2(levels)
    assert d.stop and d.frame_index == 54 + 32
    assert d.hangover_eff_s == 0.64


def test_short_pauses_do_not_grow_hangover():
    # Plosive-scale gaps (< pause_min 0.24 s) are not completed pauses.
    levels = ([N] * 5 + [S] * 25 + [N] * 5 + [S] * 25 + [N] * 200)
    gate, d = run2(levels)
    assert d.stop and d.hangover_eff_s == 0.64


def test_hangover_cap():
    # Completed 3 s pause (completion=0 there), then speech, then pause:
    # effective hangover caps at 1.92 s, not 4.5 s.
    levels = ([N] * 5 + [S] * 50 + [N] * 150 + [S] * 50 + [N] * 300)
    comps = [0.0] * 255 + [1.0] * (len(levels) - 255)
    gate, d = run2(levels, comps)
    assert d.stop and d.hangover_eff_s == 1.92


# --- completion contract -------------------------------------------------------

def test_present_incomplete_long_pause_never_forces():
    levels = [N] * 5 + [S] * 50 + [N] * 400 + [S] * 50 + [N] * 200
    comps = [0.0] * 505 + [1.0] * (len(levels) - 505)
    gate, d = run2(levels, comps)
    assert d.stop and d.frame_index > 505  # only in the final tail


def test_soft_stop_requires_completion():
    levels = [N] * 5 + [S] * 50 + [N] * 200
    sim = M2.simulate_gate2(levels, [0.0] * len(levels))
    assert sim["stop_frame"] is None  # present-incomplete: no hard fire


def test_latched_completion_after_absent_frames():
    levels = [N] * 5 + [S] * 50 + [N] * 200
    comps = [0.0] * 55 + [1.0] * 10 + [None] * (len(levels) - 65)
    sim = M2.simulate_gate2(levels, comps)
    assert sim["stop_frame"] is not None and sim["reason"] == "complete"


# --- synthetic negative controls (labelled synthetic) --------------------------

NF = -75.0   # floor
SP = -20.0   # speech
Q = -69.0    # quiet possible-speech at floor+6 (fricative / breath stand-in)


def test_synthetic_quiet_terminal_consonant_long_v2_keeps_v1_cuts():
    # Exaggerated 0.80 s quiet fricative: v1 fires mid-fricative,
    # v2 allowance (0.5 s) holds the clock, fires after the fricative.
    levels = [NF] * 10 + [SP] * 50 + [NF] * 3 + [Q] * 40 + [NF] * 150
    comps = [0.0] * 60 + [1.0] * (len(levels) - 60)
    sim1 = M1.simulate_gate(levels, comps, M1.GateConfig(hangover_s=0.64))
    assert 63 <= sim1["stop_frame"] <= 102          # inside the fricative
    sim2 = M2.simulate_gate2(levels, comps)
    assert sim2["stop_frame"] > 102                  # after the fricative
    assert sim2["allowance_used_s"] == 0.5


def test_synthetic_quiet_terminal_consonant_normal_duration():
    # Realistic 0.30 s quiet ending: both fire after it; v2 delayed by
    # the allowance actually consumed (0.26 s here).
    levels = [NF] * 10 + [SP] * 50 + [NF] * 3 + [Q] * 15 + [NF] * 150
    comps = [0.0] * 60 + [1.0] * (len(levels) - 60)
    sim2 = M2.simulate_gate2(levels, comps)
    sim1 = M1.simulate_gate(levels, comps, M1.GateConfig(hangover_s=0.64))
    assert sim2["stop_frame"] > 77 and sim1["stop_frame"] > 77
    assert sim2["stop_frame"] > sim1["stop_frame"]


def test_synthetic_unvoiced_ending_short():
    levels = [NF] * 10 + [SP] * 50 + [Q] * 13 + [NF] * 150  # 0.26 s unvoiced
    comps = [0.0] * 60 + [1.0] * (len(levels) - 60)
    sim2 = M2.simulate_gate2(levels, comps)
    assert sim2["stop_frame"] is not None and sim2["stop_frame"] > 72


def test_synthetic_breath_mid_utterance_no_cut():
    # Breath (0.4 s at floor+6) between phrases, completion=0: no stop,
    # allowance resets on resumed confident speech.
    levels = [NF] * 10 + [SP] * 50 + [Q] * 20 + [SP] * 50 + [NF] * 200
    comps = [0.0] * 130 + [1.0] * (len(levels) - 130)
    sim = M2.simulate_gate2(levels, comps)
    assert sim["stop_frame"] is not None and sim["stop_frame"] > 130


def test_synthetic_breath_after_completion_bounded_delay():
    levels = [NF] * 10 + [SP] * 50 + [Q] * 20 + [NF] * 150
    comps = [0.0] * 60 + [1.0] * (len(levels) - 60)
    sim2 = M2.simulate_gate2(levels, comps)
    sim1 = M1.simulate_gate(levels, comps, M1.GateConfig(hangover_s=0.64))
    assert sim2["stop_frame"] is not None
    assert sim2["stop_frame"] > sim1["stop_frame"]  # allowance delay
    assert sim2["stop_frame"] <= (79 + 32 + 25)     # bounded, not forever


def test_synthetic_noisy_tail_escape():
    # Continuous floor+6 tail for 5 s: allowance exhausts (0.5 s), then
    # the clock runs; v2 still fires (delayed vs v1 by <= allowance).
    levels = [NF] * 10 + [SP] * 50 + [Q] * 250
    comps = [0.0] * 60 + [1.0] * 250
    sim2 = M2.simulate_gate2(levels, comps)
    sim1 = M1.simulate_gate(levels, comps, M1.GateConfig(hangover_s=0.64))
    assert sim2["stop_frame"] is not None
    assert sim2["stop_frame"] - sim1["stop_frame"] <= 25  # <= 0.5 s delay


def test_synthetic_internal_pause_with_completion_blocked():
    # 1.6 s mid-utterance pause, completion=0 during it: no cut even
    # though the pause exceeds every hangover (completion contract).
    levels = [NF] * 10 + [SP] * 50 + [NF] * 80 + [SP] * 50 + [NF] * 200
    comps = [0.0] * 190 + [1.0] * (len(levels) - 190)
    sim = M2.simulate_gate2(levels, comps)
    assert sim["stop_frame"] is not None and sim["stop_frame"] > 190


# --- generic invariants ---------------------------------------------------------

def test_causality_prefix_property():
    levels = [N] * 5 + [S] * 50 + [N] * 200
    sim1 = M2.simulate_gate2(levels)
    sim2 = M2.simulate_gate2(levels + [S] * 500)  # future loud frames
    assert sim1["stop_frame"] == sim2["stop_frame"]


def test_min_speech_guard_retained():
    sim = M2.simulate_gate2([S] * 5 + [N] * 400)
    assert sim["stop_frame"] is None


def test_quiet_speech_detected_adaptively():
    levels = [-78.0] * 25 + [-45.0] * 50 + [-78.0] * 200
    sim = M2.simulate_gate2(levels)
    assert sim["stop_frame"] is not None and sim["speech_s"] > 0.8


def test_frames_saved_math():
    levels = [N] * 10 + [S] * 50 + [N] * 90
    sim = M2.simulate_gate2(levels)
    assert sim["frames_saved"] == len(levels) - 1 - sim["stop_frame"] > 0


def test_base_behaviour_matches_v1_without_pauses_or_quiet_energy():
    # With no completed pauses and no possible-activity, v2 == v1 timing.
    levels = [N] * 10 + [S] * 50 + [N] * 200
    s1 = M1.simulate_gate(levels, [1.0] * len(levels), M1.GateConfig(hangover_s=0.64))
    s2 = M2.simulate_gate2(levels)
    assert s1["stop_frame"] == s2["stop_frame"]

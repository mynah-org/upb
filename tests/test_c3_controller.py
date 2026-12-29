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
    assert rd.stop_frame == 50  # D waits: progress > veto_eps at t41..48, +1 for the >=2-frame sustain gate (Neon fix)
    assert rd.stop_frame > rb.stop_frame


# ------------------------------------------------------- premature native EOS

def test_premature_native_eos_progress_high():
    eos = lambda t: 6.0 if 10 <= t < 25 else -2.0
    sigs = build(160, [(30, LOUD, 1.0, 0.0), (130, SIL, 0.0, 0.0)], eos=eos)
    ra = replay(sigs, preset_config("A"))
    assert ra.reason == Reason.COMPLETE_NATIVE_EOS and ra.stop_frame == 14
    r = replay(sigs, preset_config("D"))  # progress gates the success stop here
    assert r.stop_frame == 41 and r.reason not in (Reason.COMPLETE_NATIVE_EOS,)
    # E/F require the ending head: with ending absent they now fail closed
    # (Neon fix: missing required signal latches uncertain) instead of
    # silently degrading to weaker-signal success.
    for preset in ("E", "F"):
        r = replay(sigs, preset_config(preset))
        assert r.reason == Reason.FAILED_UNCERTAIN_END
    # With ending present, E/F confirm via ending_met at t32 (ending sustain
    # completes 3 frames after it rises; progress already complete).
    sigs_e = build(160, [(30, LOUD, 1.0, 0.0), (130, SIL, 0.0, 0.0)],
                   eos=eos, ending=lambda t: 5.0 if t >= 30 else -3.0)
    for preset in ("E", "F"):
        r = replay(sigs_e, preset_config(preset))
        assert r.stop_frame == 32 and r.reason not in (Reason.COMPLETE_NATIVE_EOS,)
    assert replay(sigs_e, preset_config("F")).reason == Reason.COMPLETE_FULL
    assert replay(sigs, preset_config("F")).reason == Reason.FAILED_UNCERTAIN_END  # ending absent: fail closed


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


# --- Neon review gap tests (2026-12-29): mutation-surviving behaviours ---

def test_stuck_frame_index_replay_uses_controller_frame():
    segs = [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)]
    normal = replay(build(130, segs), preset_config("D"))
    stuck_sigs = [dataclasses.replace(s, frame_index=0) for s in build(130, segs)]
    stuck = replay(stuck_sigs, preset_config("D"))
    assert (stuck.stop_frame, stuck.reason) == (normal.stop_frame, normal.reason)


def test_f_eos_vote_fires_and_stale_expiry_rearms():
    # eos spikes early (countdown expires), drops (expiry voided/re-armed),
    # rises again at t35: the vote may only fire after the new countdown (t39).
    eos = lambda t: 6.0 if (10 <= t < 20 or t >= 35) else -2.0
    sigs = build(160, [(30, LOUD, 1.0, 0.0), (130, SIL, 0.0, 0.0)],
                 eos=eos, ending=lambda t: -3.0)
    r = replay(sigs, preset_config("F"))
    assert r.reason == Reason.COMPLETE_FULL and r.stop_frame == 39


def test_f_unconfirmed_completion_recovers_instead_of_hanging():
    # progress complete but vetoed (eos -9 <= -8) and ending never confirms:
    # recovery must engage and fail explicitly far before the hard bound.
    sigs = build(300, [(30, LOUD, 1.0, 0.0), (270, SIL, 0.0, 0.0)],
                 eos=lambda t: -9.0, ending=lambda t: -3.0)
    r = replay(sigs, preset_config("F"))
    assert State.RECOVERY in r.states
    assert r.reason == Reason.FAILED_UNCERTAIN_END and r.stop_frame < 200


def test_recovery_resume_retains_attempt_count():
    cfg = preset_config("D")
    ctrl_ = StreamingController(cfg)
    sigs = build(300, [(20, LOUD, 1.0, 0.6), (60, SIL, 0.6, 0.6),
                       (5, LOUD, 0.6, 0.6), (215, SIL, 0.6, 0.6)])
    last = None
    for s in sigs:
        last = ctrl_.step(s)
        if last.should_stop:
            break
    assert ctrl_.recovery_attempts == 2  # both entries counted, resume keeps count
    assert last.reason == Reason.FAILED_UNCERTAIN_END


def test_transient_missing_progress_latches_uncertain():
    sigs = build(200, [(30, LOUD, 1.0, 0.0), (170, SIL, 0.0, 0.0)])
    sigs[15] = dataclasses.replace(sigs[15], progress_remaining=None)
    ctrl_ = StreamingController(preset_config("D"))
    last = None
    for s in sigs:
        last = ctrl_.step(s)
        if last.should_stop:
            break
    assert ctrl_.uncertain
    assert last.reason == Reason.FAILED_UNCERTAIN_END


def test_jump_guard_no_false_positive_small_or_short():
    # sustained +0.10 fluctuation above the running min (< jump_eps 0.15)
    sigs = build(130, [(30, LOUD, 1.0, 0.4), (100, SIL, 0.4, 0.0)])
    sigs = [dataclasses.replace(s, progress_remaining=min(1.0, s.progress_remaining + 0.10))
            if 40 <= s.frame_index < 60 else s for s in sigs]
    r = replay(sigs, preset_config("D"))
    assert r.reason in SUCCESS
    # 2-frame +0.5 spike (< jump_sustain 5)
    sigs2 = build(130, [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)])
    for t in (20, 21):
        sigs2[t] = dataclasses.replace(sigs2[t], progress_remaining=0.9)
    r2 = replay(sigs2, preset_config("D"))
    assert r2.reason in SUCCESS


def test_nan_on_unused_signal_fails_closed():
    sigs = build(60, [(60, LOUD, 1.0, 0.0)], eos=lambda t: float("nan") if t == 5 else -2.0)
    r = replay(sigs, preset_config("C"))
    assert r.reason == Reason.FAILED_NUMERICAL


def test_winsorized_click_does_not_break_activity():
    cfg = preset_config("D")
    ctrl_ = StreamingController(cfg)
    sigs = build(40, [(40, LOUD, 1.0, 0.5)])
    sigs[20] = dataclasses.replace(sigs[20], rms_db=0.0)  # single loud click spike
    for s in sigs:
        ctrl_.step(s)
    assert ctrl_.active_frames >= 35


def test_replay_prefix_invariance():
    sigs = build(160, [(30, LOUD, 1.0, 0.0), (130, SIL, 0.0, 0.0)])
    cfg = preset_config("D")
    full = replay(sigs, cfg)
    for k in (10, 41, 80):
        pre = replay(sigs[:k], cfg)
        assert pre.states == full.states[:len(pre.states)]


def test_clock_tracker_api_and_matched_replacement():
    clk = ClockTracker(reference_seconds=4.0)  # 50 frames at 12.5 fps
    assert clk.reference_frames == 50
    base = FrameSignals(eos_logit=None, progress_remaining=0.99, ending_logit=None,
                        rms_db=LOUD, frame_index=25)
    assert clk.signals(base).progress_remaining == 0.5
    sigs = [clk.signals(FrameSignals(None, None, None, SIL, t)) for t in range(120)]
    r = replay(sigs, preset_config("C"))
    assert r.reason == Reason.COMPLETE_PROGRESS and r.stop_frame == 50


def test_rms_floor_boundary_minus55():
    # -55 dBFS speech then silence: active with the -60 floor (soft speech
    # counts, hangover stop fires), never active with -48 (stalled).
    sigs = build(120, [(40, -55.0, 1.0, 0.0), (80, SIL, 0.0, 0.0)])
    r60 = replay(sigs, preset_config("D"))
    assert r60.reason in SUCCESS
    r48 = replay(sigs, preset_config("D", rms_floor_db=-48.0))
    assert r48.reason == Reason.FAILED_STALLED


def test_progress_out_of_range_fails_closed():
    for bad in (1.5, -3.0):
        sigs = build(30, [(30, LOUD, 1.0, 0.0)])
        sigs[4] = dataclasses.replace(sigs[4], progress_remaining=bad)
        r = replay(sigs, preset_config("C"))
        assert r.reason == Reason.FAILED_NUMERICAL
    sigs = build(40, [(40, LOUD, 1.0, 0.0)])
    sigs[4] = dataclasses.replace(sigs[4], progress_remaining=1.00005)  # float noise: clamped
    r = replay(sigs, preset_config("C"))
    assert r.reason != Reason.FAILED_NUMERICAL


def test_missing_required_signals_fail_closed():
    # rms None with RMS enabled -> numerical failure, not a crash
    sigs = build(40, [(40, LOUD, 1.0, 0.0)])
    sigs[3] = dataclasses.replace(sigs[3], rms_db=None)
    r = replay(sigs, preset_config("B"))
    assert r.reason == Reason.FAILED_NUMERICAL
    # F with eos absent throughout -> uncertain end, never COMPLETE_FULL
    sigs = build(200, [(30, LOUD, 1.0, 0.0), (170, SIL, 0.0, 0.0)],
                 ending=lambda t: 5.0 if t >= 30 else -3.0)
    r = replay(sigs, preset_config("F"))
    assert r.reason == Reason.FAILED_UNCERTAIN_END


def test_config_validation_rejects_bad_values():
    import pytest
    with pytest.raises(ValueError):
        preset_config("D", jump_eps=float("nan"))
    with pytest.raises(ValueError):
        preset_config("D", rms_exit_ratio=0.5)  # exit > enter (0.12)
    with pytest.raises(ValueError):
        preset_config("D", ending_threshold=float("inf"))
    with pytest.raises(ValueError):
        preset_config("D", progress_warmup_frames=-1)


# --- M-R2 Tier-1 preset R (2026-12-29 architecture round) ---

def test_preset_r_short_hangover_after_completion():
    # progress (r_cap semantics) completes at t29 (sustain 3); preset R
    # releases after hangover_done=4 silent frames, not the legacy 12.
    sigs = build(130, [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)])
    rr = replay(sigs, preset_config("R"))
    rd = replay(sigs, preset_config("D"))
    assert rr.reason == Reason.COMPLETE_PROGRESS_RMS
    assert rr.stop_frame < rd.stop_frame
    assert rr.served_trail_frames == 4


def test_preset_r_babble_guard_fires_without_ending():
    # After content-complete, sustained loud activity >= 5f -> FAILED_BABBLE.
    # Preset R has no ending head: the guard must not be gated on it
    # (Helium gap-1: ending positives are post-speech silence only).
    # Precedence check: a real 10f silence after completion releases the
    # short hangover (success) before any later babble segment exists.
    sigs = build(160, [(30, LOUD, 1.0, 0.0), (10, SIL, 0.0, 0.0), (120, LOUD, 0.0, 0.0)])
    r = replay(sigs, preset_config("R"))
    assert r.reason == Reason.COMPLETE_PROGRESS_RMS
    # Babble case: only 2 silent frames (below hangover_done=4), then loud
    # activity resumes while progress is complete -> FAILED_BABBLE.
    sigs2 = build(160, [(30, LOUD, 1.0, 0.0), (2, SIL, 0.0, 0.0), (128, LOUD, 0.0, 0.0)])
    r2 = replay(sigs2, preset_config("R"))
    assert r2.reason == Reason.FAILED_BABBLE


def test_preset_r_pause_budget_protects_incomplete_only():
    # Internal pause while incomplete: 15f pause < pause_budget 19 -> no stop,
    # generation continues and completes normally afterwards.
    sigs = build(160, [(15, LOUD, 1.0, 0.55), (15, SIL, 0.55, 0.55),
                       (15, LOUD, 0.55, 0.0), (115, SIL, 0.0, 0.0)])
    r = replay(sigs, preset_config("R"))
    assert r.reason == Reason.COMPLETE_PROGRESS_RMS



# --- Tier-2 conjunctive verifier (preset M2, 2026-12-29 consolidation) ---

def _with_ver(sigs, completed_from=None, llr_ok=True, llr_win=0.0,
              repeat_from=None, oov=0.0):
    out = []
    for s in sigs:
        t = s.frame_index
        out.append(dataclasses.replace(
            s,
            ver_completed=(completed_from is not None and t >= completed_from),
            ver_llr_ok=llr_ok,
            ver_llr_win=(llr_win(t) if callable(llr_win) else llr_win),
            ver_repeat=(repeat_from is not None and t >= repeat_from),
            ver_oov_frac=oov,
        ))
    return out


def test_tier2_verified_completion_overrides_incomplete_progress():
    # r_cap still says content remains, but the acoustic verifier latched:
    # conjunctive Tier-2 succeeds after the done-hangover in silence.
    sigs = build(130, [(30, LOUD, 1.0, 0.6), (100, SIL, 0.6, 0.6)])
    sigs = _with_ver(sigs, completed_from=30)
    r = replay(sigs, preset_config("M2"))
    assert r.reason == Reason.COMPLETE_VERIFIED
    assert r.served_trail_frames == 4


def test_tier2_oov_downgrades_label_and_failover_restores_tier1():
    sigs = build(130, [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)])
    r = replay(_with_ver(sigs, completed_from=28, oov=0.1), preset_config("M2"))
    assert r.reason == Reason.COMPLETE_PARTIAL_OOV_VERIFIED
    # oov above failover frac: Tier-1 path available with Tier-1 reason
    r2 = replay(_with_ver(sigs, completed_from=28, oov=0.5), preset_config("M2"))
    assert r2.reason == Reason.COMPLETE_PROGRESS_RMS


def test_tier2_repetition_and_omission_failures():
    sigs = build(80, [(80, LOUD, 1.0, 0.5)])
    r = replay(_with_ver(sigs, repeat_from=10), preset_config("M2"))
    assert r.reason == Reason.FAILED_REPETITION and r.stop_frame == 10
    sigs2 = build(80, [(80, LOUD, 1.0, 0.5)])
    r2 = replay(_with_ver(sigs2, llr_win=lambda t: -2.0 if t >= 10 else 0.0),
                preset_config("M2"))
    assert r2.reason == Reason.FAILED_OMISSION and r2.stop_frame == 12


def test_tier2_post_latch_babble_fails():
    sigs = build(160, [(40, LOUD, 1.0, 0.6), (120, LOUD, 0.6, 0.6)])
    r = replay(_with_ver(sigs, completed_from=30), preset_config("M2"))
    assert r.reason == Reason.FAILED_BABBLE


def test_tier2_suppresses_tier1_success_when_authoritative():
    # Progress completes and silence is long, but verifier never latches
    # (in-inventory): no Tier-1 success may leak through.
    sigs = build(200, [(30, LOUD, 1.0, 0.0), (170, SIL, 0.0, 0.0)])
    r = replay(_with_ver(sigs, completed_from=None), preset_config("M2"))
    assert r.reason not in (Reason.COMPLETE_PROGRESS_RMS, Reason.COMPLETE_VERIFIED)


def test_tier2_missing_signals_fail_closed():
    sigs = build(300, [(30, LOUD, 1.0, 0.0), (270, SIL, 0.0, 0.0)])
    r = replay(sigs, preset_config("M2"))  # no verifier fields set (None)
    assert r.reason == Reason.FAILED_UNCERTAIN_END
    assert r.state == State.FAILED


def test_tier2_failover_disables_tier2_failures():
    # OOV-heavy utterance: verifier non-authoritative must not abort with
    # Tier-2 failure reasons; Tier-1 governs.
    sigs = build(130, [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)])
    sigs = _with_ver(sigs, repeat_from=10, oov=0.5)
    r = replay(sigs, preset_config("M2"))
    assert r.reason != Reason.FAILED_REPETITION
    assert r.reason == Reason.COMPLETE_PROGRESS_RMS


def test_tier2_oov_frac_out_of_bounds_fails_numerical():
    sigs = build(40, [(40, LOUD, 1.0, 0.5)])
    sigs = _with_ver(sigs, oov=1.5)
    r = replay(sigs, preset_config("M2"))
    assert r.reason == Reason.FAILED_NUMERICAL


def test_tier2_tail_timeout_when_latched_but_llr_bad():
    # Verifier latched, llr never ok, then silence: bounded FAILED_OMISSION
    # via ver_tail_timeout instead of hanging to the hard bound.
    sigs = build(200, [(30, LOUD, 1.0, 0.6), (170, SIL, 0.6, 0.6)])
    sigs = _with_ver(sigs, completed_from=28, llr_ok=False)
    r = replay(sigs, preset_config("M2"))
    assert r.reason == Reason.FAILED_OMISSION
    assert r.stop_frame < 120


def test_tier2_babble_guard_not_preempted_by_tier1():
    # Progress completes early but Tier-2 is authoritative and has not
    # latched: Tier-1 babble guard must not abort the healthy utterance.
    sigs = build(130, [(30, LOUD, 1.0, 0.0), (100, LOUD, 0.0, 0.0)])
    sigs = _with_ver(sigs, completed_from=60)
    r = replay(sigs, preset_config("M2"))
    # post-latch loud activity eventually trips Tier-2 babble, well after
    # the Tier-1 guard would have fired at ~t35
    assert r.reason == Reason.FAILED_BABBLE and r.stop_frame >= 65

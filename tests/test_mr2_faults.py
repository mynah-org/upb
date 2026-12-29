"""Track-E end-to-end fault injection for the integrated C3 controller
(presets R / M2 + Tier-2 verifier signals via FrameSignals).

SYNTHETIC-ONLY LIMITATION: every signal sequence here is hand-built
(FrameSignals via dataclasses.replace on a base sequence). No audio, no
model, no DP verifier and no acoustic measurement are involved, so these
tests establish controller decision logic only — acoustic correctness of
any real verifier/progress emission is NOT established by this file.

Extensions only: scenarios already covered in tests/test_c3_controller.py
are not duplicated. Skipped as already covered:
- Scenario 4 inverse (Tier-2 complete + progress incomplete ->
  COMPLETE_VERIFIED): test_tier2_verified_completion_overrides_incomplete_progress.
- Scenario 12 on preset D (FAILED_UNCERTAIN_END): test_missing_final_word_uncertain_end;
  extended here to preset R timing plus an explicit <<max_frames bound.
- Generic Tier-2 omission/repetition and the terminal latch on preset B:
  test_tier2_repetition_and_omission_failures /
  test_bounded_memory_and_terminal_latch; extended here to the fault
  shapes and contradictory post-terminal signals named per-test below.

FINDING (pinned, not hidden): in preset M2 with an authoritative (in-
inventory) verifier, Tier-1 recovery/pause handling is pre-empted, so a
verifier that never latches with healthy LLR has NO sub-bound timeout —
it fails only at the hard bound (scenario 2), and a long internal pause
fires no recovery at all (scenario 8). Fail-closed eventually, never a
false success; the lateness is a calibration item, documented per-test.
"""
import dataclasses
import importlib.util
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
StreamingController = ctrl.StreamingController
replay = replay_mod.replay

LOUD, SIL = -20.0, -70.0
SUCCESS = {Reason.COMPLETE_NATIVE_EOS, Reason.COMPLETE_PROGRESS,
           Reason.COMPLETE_PROGRESS_RMS, Reason.COMPLETE_FULL,
           Reason.COMPLETE_RMS, Reason.COMPLETE_VERIFIED,
           Reason.COMPLETE_PARTIAL_OOV_VERIFIED}


def _series(spec, n, t):
    if spec is None:
        return None
    if callable(spec):
        return spec(t)
    if isinstance(spec, (list, tuple)):
        return spec[t]
    return float(spec)


def build(n, segments, eos=None, ending=None):
    """(count, rms_db, prog_start, prog_end) per segment; frame-start
    linear progress; prog_start None -> progress missing there."""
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


def _ver(sigs, completed_from=None, llr_ok=True, llr_win=0.0,
         repeat_from=None, oov=0.0, vad=None):
    """Attach Tier-2 verifier fields. vad: callable t->bool or None."""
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
            ver_vad_active=(vad(t) if callable(vad) else vad),
        ))
    return out


def drive(signals, cfg):
    c = StreamingController(cfg)
    results = [c.step(s) for s in signals]
    return c, results


def assert_bounded(r, cfg):
    assert r.terminated and r.stop_frame is not None
    assert 0 <= r.stop_frame < cfg.max_frames


# --------------------------------------------------------------- scenario 1

def test_s1_missing_internal_word_llr_collapse_omission():
    """Speech continues loudly but the internal word never arrives:
    progress stalls at 0.5 from t20 while audio goes on, and the Tier-2
    LLR window collapses (-2.0) sustained from t30. Tier-2 is
    authoritative in M2, so the verdict must be FAILED_OMISSION at the
    third collapsed frame (t32) — never a success, however long the
    (wrong) audio runs."""
    sigs = build(160, [(20, LOUD, 1.0, 0.5), (40, LOUD, 0.5, 0.5),
                       (100, SIL, 0.5, 0.5)])
    sigs = _ver(sigs, completed_from=None,
                llr_win=lambda t: -2.0 if t >= 30 else 0.0)
    c, results = drive(sigs, preset_config("M2"))
    assert all(not r.should_stop for r in results[:32])
    r = replay(sigs, preset_config("M2"))
    assert_bounded(r, preset_config("M2"))
    assert r.reason == Reason.FAILED_OMISSION and r.reason not in SUCCESS
    assert r.state == State.FAILED
    assert r.stop_frame == 32 < 160  # third sustained collapse frame
    assert c.terminal and results[32].reason == Reason.FAILED_OMISSION


# --------------------------------------------------------------- scenario 2

def test_s2_missing_final_phoneme_m2_bounded_failure():
    """Final phoneme never spoken: progress stalls incomplete (0.08 >
    eps), the verifier never latches, LLR stays healthy, then long
    silence. Required: an explicit FAILED_* verdict at a bounded frame,
    never COMPLETE_*.

    FINDING (found by this suite, FIXED by coordinator same window):
    originally the ONLY failure was the hard bound — FAILED_BOUNDED at
    749 after a 720-frame trail. Controller now has a never-latch
    silence timeout (pause_budget + ver_tail_timeout_frames of
    verifier-VAD silence -> FAILED_OMISSION), so failure is explicit
    and sub-bound while legitimate 31f pauses stay safe (S8-M2)."""
    sigs = build(800, [(30, LOUD, 1.0, 0.08), (770, SIL, 0.08, 0.08)])
    sigs = _ver(sigs, completed_from=None)  # healthy LLR, never latches
    cfg = preset_config("M2")
    r = replay(sigs, cfg)
    assert_bounded(r, cfg)
    assert r.reason == Reason.FAILED_OMISSION and r.reason not in SUCCESS
    assert r.state == State.FAILED
    assert r.stop_frame <= 29 + cfg.pause_budget + cfg.ver_tail_timeout_frames + 2
    assert r.served_trail_frames <= cfg.pause_budget + cfg.ver_tail_timeout_frames + 2
    assert r.last_active_frame == 29


# --------------------------------------------------------------- scenario 3

def test_s3_stuck_complete_progress_m2_no_early_tier1_success():
    """Faulty progress head stuck at complete (0.0) from t5 while real
    speech continues loudly for 40f. With verifier_require_progress=False
    the M2 conjunctive latch must not stop early on Tier-1 evidence:
    no stop before the verifier latch region (t40), and never an early
    COMPLETE_PROGRESS_RMS. The latch lands as speech ends, so the
    verdict is COMPLETE_VERIFIED after the done-hangover (4f)."""
    cfg = preset_config("M2")
    assert cfg.verifier_require_progress is False
    sigs = build(160, [(40, LOUD, 1.0, 0.0), (120, SIL, 0.0, 0.0)])
    sigs = [dataclasses.replace(s, progress_remaining=0.0)
            if s.frame_index >= 5 else s for s in sigs]
    sigs = _ver(sigs, completed_from=40)
    c, results = drive(sigs, cfg)
    assert all(not r.should_stop for r in results[:40])  # no early Tier-1 stop
    r = replay(sigs, cfg)
    assert_bounded(r, cfg)
    assert r.reason == Reason.COMPLETE_VERIFIED
    assert r.reason != Reason.COMPLETE_PROGRESS_RMS
    assert r.state == State.FINISHED
    assert r.stop_frame == 43 and r.stop_frame >= 40  # latch region + hangover_done
    assert results[-1].reason == Reason.COMPLETE_VERIFIED


# --------------------------------------------------------------- scenario 4

def test_s4_tier1_complete_plus_tier2_repeat_repetition_wins():
    """Contradictory evidence: Tier-1 progress is complete and silence
    has begun (Tier-1 would release at hangover_done), but the Tier-2
    shadow track flags repetition at t32, before the verifier latch
    (t35). FAILED_REPETITION must win in preset M2.
    (Inverse — Tier-2 complete + progress incomplete ->
    COMPLETE_VERIFIED — is already covered in test_c3_controller.py:
    test_tier2_verified_completion_overrides_incomplete_progress.)"""
    sigs = build(130, [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)])
    sigs = _ver(sigs, completed_from=35, repeat_from=32)
    c, results = drive(sigs, preset_config("M2"))
    assert all(not r.should_stop for r in results[:32])
    r = replay(sigs, preset_config("M2"))
    assert_bounded(r, preset_config("M2"))
    assert r.reason == Reason.FAILED_REPETITION and r.reason not in SUCCESS
    assert r.state == State.FAILED
    assert r.stop_frame == 32


# --------------------------------------------------------------- scenario 5

def test_s5_decoder_flush_delay_k3_trail_and_latch_bound():
    """Decoder flush delay: rms and all verifier fields are delayed by
    k=3 frames relative to progress (progress is computed pre-sampling;
    the other channels arrive k frames late). Pre-fill for t<k models
    an aggregator emitting silence/not-completed defaults (rms SIL,
    ver_completed False, LLR healthy, oov 0); emitting None instead
    would latch `uncertain` and fail closed on a different path.

    Bound (synthetic, observed): with both channels delayed equally,
    stop shifts by exactly k, the delayed latch is at base_latch+k, no
    stop occurs before the delayed latch (in particular not at the
    undelayed stop frame), and served trail — computed from the
    controller frame as stop_frame - last_active_frame — is invariant."""
    k = 3
    base = _ver(build(130, [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)]),
                completed_from=28)
    r_base = replay(base, preset_config("M2"))
    assert r_base.reason == Reason.COMPLETE_VERIFIED and r_base.stop_frame == 33
    delayed = []
    for s in base:
        t = s.frame_index
        src = base[t - k] if t >= k else None
        delayed.append(dataclasses.replace(
            s,
            rms_db=(src.rms_db if src is not None else SIL),
            ver_completed=(src.ver_completed if src is not None else False),
            ver_llr_ok=(src.ver_llr_ok if src is not None else True),
            ver_llr_win=(src.ver_llr_win if src is not None else 0.0),
            ver_repeat=(src.ver_repeat if src is not None else False),
            ver_oov_frac=(src.ver_oov_frac if src is not None else 0.0),
            ver_vad_active=None))
    delayed_latch = next(s.frame_index for s in delayed if s.ver_completed)
    assert delayed_latch == 28 + k
    c, results = drive(delayed, preset_config("M2"))
    assert all(not r.should_stop for r in results[:delayed_latch])
    assert not results[r_base.stop_frame].should_stop  # no false success at base stop
    r = replay(delayed, preset_config("M2"))
    assert_bounded(r, preset_config("M2"))
    assert r.reason == Reason.COMPLETE_VERIFIED and r.state == State.FINISHED
    assert r.stop_frame == r_base.stop_frame + k == 36
    assert r.last_active_frame == r_base.last_active_frame + k == 32
    assert r.served_trail_frames == r_base.served_trail_frames == 4


# -------------------------------------------------------- scenarios 6 and 7

def test_s6_interleaved_controllers_isolated_and_fresh_after_terminal():
    """Batch-cancellation analogue: two M2 controllers stepped
    frame-by-frame in alternation on different sequences must reach
    independent verdicts (verified success vs omission failure), each
    latched at its own frame. Stepping either past its terminal frame
    returns its own terminal result, and a fresh controller started
    after the other terminated reproduces the first verdict exactly
    (no module-global state leaks between instances)."""
    a_seq = _ver(build(130, [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)]),
                 completed_from=28)
    b_seq = _ver(build(80, [(80, LOUD, 1.0, 0.5)]),
                 llr_win=lambda t: -2.0 if t >= 25 else 0.0)
    ca = StreamingController(preset_config("M2"))
    cb = StreamingController(preset_config("M2"))
    ra = rb = None
    for i in range(80):
        ra = ca.step(a_seq[i])
        rb = cb.step(b_seq[i])
    assert ca.terminal and cb.terminal
    assert ra.reason == Reason.COMPLETE_VERIFIED and ra.state == State.FINISHED
    assert ra.frame == 33 < preset_config("M2").max_frames
    assert rb.reason == Reason.FAILED_OMISSION and rb.state == State.FAILED
    assert rb.frame == 27 < preset_config("M2").max_frames
    # Interleaved past-terminal steps keep each instance's own latch.
    assert ca.step(a_seq[0]) == ra and cb.step(b_seq[0]) == rb
    assert ra.reason != rb.reason  # neither verdict polluted the other
    # Fresh controller after both terminated: same verdict as A alone.
    r_fresh = replay(a_seq, preset_config("M2"))
    assert r_fresh.reason == ra.reason and r_fresh.stop_frame == ra.frame == 33
    assert r_fresh.state == State.FINISHED


def test_s7_post_terminal_contradictory_steps_are_noops():
    """Stale-state guard: reusing a terminated controller is forbidden
    by the terminal latch. Post-terminal steps return the identical
    terminal result — even with contradictory fault signals (NaN LLR,
    repeat flag, loud RMS) on a succeeded controller, and even with
    perfect completion signals on a failed one — and leave every
    public counter untouched. (The latch is checked before finite
    validation, so a stale NaN cannot flip a success to FAILED_NUMERICAL.)"""
    ok_seq = _ver(build(130, [(30, LOUD, 1.0, 0.0), (100, SIL, 0.0, 0.0)]),
                  completed_from=28)
    c_ok, res_ok = drive(ok_seq, preset_config("M2"))
    term_ok = next(r for r in res_ok if r.should_stop)
    assert term_ok.reason == Reason.COMPLETE_VERIFIED and term_ok.state == State.FINISHED
    snap_ok = (c_ok.active_frames, c_ok.silence_run, c_ok.recovery_attempts,
               c_ok.last_active_frame, c_ok.rms_buffer_len, c_ok.uncertain)
    bad = dataclasses.replace(ok_seq[0], ver_llr_win=float("nan"),
                              ver_repeat=True, rms_db=LOUD,
                              progress_remaining=1.0)
    for _ in range(5):
        again = c_ok.step(bad)
        assert again == term_ok and again is term_ok
        assert again.reason == Reason.COMPLETE_VERIFIED
        assert again.state == State.FINISHED and again.frame == 33
    assert (c_ok.active_frames, c_ok.silence_run, c_ok.recovery_attempts,
            c_ok.last_active_frame, c_ok.rms_buffer_len,
            c_ok.uncertain) == snap_ok

    fail_seq = _ver(build(80, [(80, LOUD, 1.0, 0.5)]),
                    llr_win=lambda t: -2.0 if t >= 25 else 0.0)
    c_fail, res_fail = drive(fail_seq, preset_config("M2"))
    term_fail = next(r for r in res_fail if r.should_stop)
    assert term_fail.reason == Reason.FAILED_OMISSION and term_fail.state == State.FAILED
    snap_fail = (c_fail.active_frames, c_fail.silence_run,
                 c_fail.recovery_attempts, c_fail.last_active_frame)
    perfect = dataclasses.replace(ok_seq[0], progress_remaining=0.0,
                                  rms_db=SIL, ver_completed=True,
                                  ver_llr_win=5.0, ver_repeat=False)
    for _ in range(5):
        again = c_fail.step(perfect)
        assert again == term_fail and again is term_fail
        assert again.reason == Reason.FAILED_OMISSION  # cannot resurrect to success
        assert again.state == State.FAILED and again.frame == 27
    assert (c_fail.active_frames, c_fail.silence_run, c_fail.recovery_attempts,
            c_fail.last_active_frame) == snap_fail
    assert term_ok.frame < preset_config("M2").max_frames
    assert term_fail.frame < preset_config("M2").max_frames


# --------------------------------------------------------------- scenario 8

def _pause31_base():
    """20f loud (progress 1->0.45), 31f internal pause (2.5 s at
    12.5 fps, progress frozen incomplete), 20f loud (0.45->0), silence."""
    segs = [(20, LOUD, 1.0, 0.45), (31, SIL, 0.45, 0.45),
            (20, LOUD, 0.45, 0.0), (120, SIL, 0.0, 0.0)]
    return build(sum(c for c, *_ in segs), segs)


def test_s8_long_internal_pause_preset_r_recovers_then_completes():
    """31f pause exceeds preset R pause_budget=19: recovery must engage
    explicitly (RECOVERY state, one counted attempt) and the controller
    must not stop during the pause. Speech resumes 11f into the 25f
    recovery window, so the attempt is rescued and the utterance later
    completes normally — success only after resumed speech, never a
    silent success during the pause. (A resume after the window would
    exhaust attempts instead; see scenario 12.)"""
    sigs = _pause31_base()
    cfg = preset_config("R")
    assert cfg.pause_budget == 19
    c, results = drive(sigs, cfg)
    assert all(not r.should_stop for r in results[20:51])  # the pause itself
    assert State.RECOVERY in [r.state for r in results]
    assert c.recovery_attempts == 1
    r = replay(sigs, cfg)
    assert_bounded(r, cfg)
    assert r.reason == Reason.COMPLETE_PROGRESS_RMS
    assert r.state == State.FINISHED
    assert r.stop_frame == 74
    assert State.RECOVERY in r.states


def test_s8_long_internal_pause_preset_m2_healthy_verifier_completes():
    """Same 31f pause under preset M2 with a healthy verifier (LLR ok
    throughout — at controller level ver_llr_win stays 0 during the
    pause because DP LLR accumulates only on VAD-active frames; VAD is
    inactive in the pause). Required: no FAILED_OMISSION during the
    pause, INTERNAL_PAUSE state, and completion after speech resumes
    once the verifier latches (t68, during resumed speech).

    Known calibration item (actual behaviour pinned): pause_budget
    recovery does NOT fire in M2 — recovery_attempts stays 0 and no
    RECOVERY state appears — because an authoritative Tier-2 pre-empts
    Tier-1 recovery entirely. Harmless here (Tier-2 owns the verdict);
    the same pre-emption is what leaves scenario 2 with no sub-bound
    timeout."""
    base = _pause31_base()
    sigs = _ver(base, completed_from=68,
                vad=lambda t: base[t].rms_db > -40.0)
    cfg = preset_config("M2")
    c, results = drive(sigs, cfg)
    assert all(not r.should_stop for r in results[20:51])
    assert all(r.reason != Reason.FAILED_OMISSION for r in results)
    assert results[25].state == State.INTERNAL_PAUSE
    assert results[45].state == State.INTERNAL_PAUSE
    assert c.recovery_attempts == 0  # Tier-2 authoritative: no Tier-1 recovery
    assert State.RECOVERY not in [r.state for r in results]
    r = replay(sigs, cfg)
    assert_bounded(r, cfg)
    assert r.reason == Reason.COMPLETE_VERIFIED
    assert r.state == State.FINISHED
    assert r.stop_frame == 74


# --------------------------------------------------------------- scenario 9

def test_s9_quiet_final_consonant_verified_without_rms_activity():
    """Quiet final consonant: -55 dBFS tail for 20f after loud speech.
    RMS hysteresis is inactive through the tail (last RMS-active frame
    stays t29), progress completes during the tail, and the Tier-2
    VAD (active through the tail, silent after) latches at t47.
    Completion must come from Tier-2 VAD accounting
    (COMPLETE_VERIFIED), not from any RMS activity requirement; the
    RMS-based served trail is therefore the whole tail (24f)."""
    segs = [(30, LOUD, 1.0, 0.35), (20, -55.0, 0.35, 0.02),
            (120, SIL, 0.02, 0.0)]
    sigs = build(sum(c for c, *_ in segs), segs)
    assert sigs[49].progress_remaining <= 0.05  # completes during the tail
    sigs = _ver(sigs, completed_from=47, vad=lambda t: t < 50)
    cfg = preset_config("M2")
    c, results = drive(sigs, cfg)
    assert all(not r.should_stop for r in results[:53])
    r = replay(sigs, cfg)
    assert_bounded(r, cfg)
    assert r.reason == Reason.COMPLETE_VERIFIED
    assert r.state == State.FINISHED
    assert r.stop_frame == 53  # 4 VAD-silent frames after the tail ends (t50..53)
    assert r.last_active_frame == 29  # RMS never active in the -55 dBFS tail
    assert r.served_trail_frames == 24


# -------------------------------------------------------------- scenario 10

def test_s10_geminate_plateau_late_verifier_latch_completes():
    """Adjacent geminate at controller level (DP internals are covered
    by the architecture tests): progress holds at 0.15 through the long
    closure (t30..44), then falls to 0 as the geminate releases; the
    verifier latch is correspondingly late (t53). The controller must
    not complete on the plateau: COMPLETE_VERIFIED only after the late
    latch plus the done-hangover."""
    segs = [(30, LOUD, 1.0, 0.15), (15, LOUD, 0.15, 0.15),
            (10, LOUD, 0.15, 0.0), (120, SIL, 0.0, 0.0)]
    sigs = build(sum(c for c, *_ in segs), segs)
    sigs = _ver(sigs, completed_from=53)
    c, results = drive(sigs, preset_config("M2"))
    assert all(not r.should_stop for r in results[:53])
    r = replay(sigs, preset_config("M2"))
    assert_bounded(r, preset_config("M2"))
    assert r.reason == Reason.COMPLETE_VERIFIED
    assert r.state == State.FINISHED
    assert r.stop_frame == 58 and r.stop_frame >= 53
    assert r.served_trail_frames == 4


# -------------------------------------------------------------- scenario 11

def test_s11_nonfinite_verifier_emissions_fail_numerical():
    """Tier-2 emissions are finite-checked like every other present
    signal: a NaN ver_llr_win mid-stream (and, likewise, an infinite
    ver_oov_frac) terminates immediately as FAILED_NUMERICAL at the
    injection frame in preset M2. (test_c3_controller.py covers NaN on
    progress/rms/eos/ending; the verifier fields were uncovered.)"""
    for field_name, bad in (("ver_llr_win", float("nan")),
                            ("ver_oov_frac", float("inf"))):
        sigs = _ver(build(80, [(30, LOUD, 1.0, 0.0), (50, SIL, 0.0, 0.0)]),
                    completed_from=28)
        sigs[15] = dataclasses.replace(sigs[15], **{field_name: bad})
        r = replay(sigs, preset_config("M2"))
        assert_bounded(r, preset_config("M2"))
        assert r.reason == Reason.FAILED_NUMERICAL
        assert r.state == State.FAILED
        assert r.stop_frame == 15


# -------------------------------------------------------------- scenario 12

def test_s12_preset_r_recovery_exhaustion_bounded_uncertain_end():
    """Recovery exhaustion under preset R: incomplete progress followed
    by long silence exhausts both recovery attempts and ends as
    FAILED_UNCERTAIN_END far before the hard bound (t99 << max 750 and
    << 300 fed frames). Preset D timing is already covered in
    test_c3_controller.py (test_missing_final_word_uncertain_end);
    here the R pause_budget=19 timing and the explicit bound are pinned."""
    sigs = build(300, [(30, LOUD, 1.0, 0.35), (270, SIL, 0.35, 0.35)])
    cfg = preset_config("R")
    c, results = drive(sigs, cfg)
    assert c.recovery_attempts == 2
    assert State.RECOVERY in [r.state for r in results]
    r = replay(sigs, cfg)
    assert_bounded(r, cfg)
    assert r.reason == Reason.FAILED_UNCERTAIN_END and r.reason not in SUCCESS
    assert r.state == State.FAILED
    assert r.stop_frame == 99 and r.stop_frame < 200
    assert r.stop_frame * 2 < cfg.max_frames  # << max_frames (750)

"""The opt-in serving silence controller (SilenceController): pure state-machine tests, no model.

Synthetic frame sequences (80 ms RMS frames + guided EOS logit). Covers the
failure modes identified in review: median collapse on long silences, leading
hiss false-arming, transient peak inflation, sticky EOS veto, non-finite
values, stale (non-fresh) frames, and the hangover design limit on pauses.
"""
import importlib.util
import pathlib

import pytest

spec = importlib.util.spec_from_file_location("upb_tts", pathlib.Path(__file__).resolve().parents[1] / "inference" / "upb_tts.py")
tts = importlib.util.module_from_spec(spec); spec.loader.exec_module(tts)

SPEECH, SILENCE, HISS = 0.10, 3e-4, 1e-3


def feed_seq(ctrl, rms_seq, eos=-15.0, fresh=True):
    """Feed frames; return index of first stop verdict or None."""
    for i, r in enumerate(rms_seq):
        v = ctrl.feed_frame(float(r), float(eos), fresh=fresh)
        if v is not None:
            return i, v
    return None


def test_stops_after_hangover_of_silence_following_speech():
    c = tts.SilenceController()
    seq = [SPEECH] * 30 + [SILENCE] * 20
    hit = feed_seq(c, seq, eos=0.0)
    assert hit is not None and hit[1] == "controller_silence"
    # stop only once the 12-frame hangover is reached (speech 30 -> stop at >= 30+11)
    assert hit[0] >= 41


def test_no_stop_during_short_internal_pause():
    c = tts.SilenceController()
    seq = [SPEECH] * 20 + [SILENCE] * 10 + [SPEECH] * 20
    assert feed_seq(c, seq, eos=0.0) is None


def test_long_internal_pause_stops_by_design_limit():
    # a >=0.96 s silent pause is indistinguishable from an ending for this
    # controller; the behaviour is documented, not hidden.
    c = tts.SilenceController()
    seq = [SPEECH] * 20 + [SILENCE] * 18 + [SPEECH] * 10
    hit = feed_seq(c, seq, eos=0.0)
    assert hit is not None and hit[1] == "controller_silence" and hit[0] < 38


def test_leading_hiss_arms_on_frame_zero_but_small_drop_never_stops():
    # KNOWN LIMITATION (pinned): frame 0 always enters the active state
    # (v > max(0.12*v, floor) is a tautology), so hiss DOES arm the controller;
    # this sequence merely never stops because the drop stays above 0.05*ref.
    c = tts.SilenceController()
    seq = [HISS] * 40 + [SILENCE] * 20
    assert feed_seq(c, seq, eos=0.0) is None
    assert c.active_seen >= 40


def test_known_limitation_leading_hiss_then_digital_silence_stops():
    c = tts.SilenceController()
    seq = [HISS] * 10 + [0.0] * 20
    hit = feed_seq(c, seq, eos=0.0)
    assert hit is not None and hit[1] == "controller_silence"


def test_low_level_noise_stops_one_frame_before_median_collapse_boundary():
    # KNOWN LIMITATION (pinned, Helium review 2026-12-30): with 12 speech frames
    # the stop fires at frame 23, one frame before low frames become the median
    # majority and the winsorized-p90 reference collapses. See the 11-frame pin.
    c = tts.SilenceController()
    seq = [SPEECH] * 12 + [4e-3] * 60
    hit = feed_seq(c, seq, eos=0.0)
    assert hit is not None and hit[1] == "controller_silence" and hit[0] == 23


def test_known_limitation_median_collapse_reactivates_on_low_majority():
    # 11 speech frames: at frame 22 low frames (11) tie/exceed speech in hist,
    # med collapses to 4e-3, entry threshold falls below the noise -> the noise
    # reactivates act_state forever and the controller never stops.
    c = tts.SilenceController()
    seq = [SPEECH] * 11 + [4e-3] * 60
    assert feed_seq(c, seq, eos=0.0) is None


def test_transient_floor_eight_quiet_frames_do_not_stop():
    # KNOWN LIMITATION (pinned): the 1.0 click sets floor=0.02*max=0.02, so the
    # 0.008 tail IS classified inactive; only the 12-frame hangover saves it.
    c = tts.SilenceController()
    seq = [0.05] * 20 + [1.0] + [0.05] * 20 + [0.008] * 8 + [0.05] * 10
    assert feed_seq(c, seq, eos=0.0) is None


def test_known_limitation_transient_floor_false_stop_at_hangover():
    c = tts.SilenceController()
    seq = [0.05] * 20 + [1.0] + [0.05] * 20 + [0.008] * 12 + [0.05] * 5
    hit = feed_seq(c, seq, eos=0.0)
    assert hit is not None and hit[1] == "controller_silence"


def test_sticky_eos_veto_is_capped():
    c = tts.SilenceController(veto_cap_silence=22)  # explicit cap arm; the validated preset has none
    seq = [SPEECH] * 30 + [SILENCE] * 60
    hit = feed_seq(c, seq, eos=-15.0)
    assert hit is not None and hit[1] == "controller_silence"
    # first possible stop at silence_run>=12 is index 41; cap at 22 silent frames -> index 51 (1.76 s trail)
    assert hit[0] == 51


def test_veto_cap_under_bridge_fresh_cadence_stays_below_two_seconds():
    # bridge cadence: fresh only on the 2nd frame of each decoded pair
    for speech_len in (29, 30):
        c = tts.SilenceController(veto_cap_silence=22)
        seq = [SPEECH] * speech_len + [SILENCE] * 60
        hit = None
        for i, r in enumerate(seq):
            v = c.feed_frame(r, -15.0, fresh=(i % 2 == 1))
            if v is not None:
                hit = i
                break
        assert hit is not None
        assert (hit - (speech_len - 1)) * 0.08 < 2.0


def test_leading_silence_then_one_pop_can_arm_and_stop_by_tautology():
    # fr_gen (validated) semantics have no arming gate: constant leading silence
    # itself enters the active state (entry-ratio tautology), so a stop CAN fire.
    # This inherited behavior is exactly why the preset must not drift from fr_gen.
    c = tts.SilenceController()
    seq = [SILENCE] * 10 + [0.05] + [SILENCE] * 30
    hit = feed_seq(c, seq, eos=0.0)
    assert hit is not None and hit[1] == "controller_silence"


def test_long_leading_silence_then_short_word_still_stops_after_hangover():
    c = tts.SilenceController()
    seq = [SILENCE] * 60 + [SPEECH] * 20 + [SILENCE] * 20
    hit = feed_seq(c, seq, eos=0.0)
    assert hit is not None and hit[1] == "controller_silence" and hit[0] >= 80 + 11


def test_suppress_stop_blocks_verdict_but_tracks_state():
    c = tts.SilenceController()
    seq = [SPEECH] * 30 + [SILENCE] * 20
    for r in seq:
        assert c.feed_frame(r, 0.0, suppress_stop=True) is None
    assert c.feed_frame(SILENCE, 0.0) == "controller_silence"


def test_invalid_parameters_fail_closed():
    with pytest.raises(ValueError):
        tts.SilenceController(hangover=0)
    with pytest.raises(ValueError):
        tts.SilenceController(eos_veto=float("nan"))
    with pytest.raises(ValueError):
        tts.SilenceController(veto_cap_silence=12)  # == hangover: veto silently dead


def test_preset_has_no_veto_cap_sticky_veto_never_stops():
    # validated fr_gen preset: no veto cap -- a permanently vetoed silent tail
    # runs to max_frames by design (pinned limitation; cap is opt-in per call).
    assert tts.CTRL_PRESETS["rms12v2"]["veto_cap_silence"] is None
    assert tts.CTRL_PRESETS["rms12v2"]["min_frames"] == 16
    c = tts.SilenceController()
    assert feed_seq(c, [SPEECH] * 30 + [SILENCE] * 60, eos=-15.0) is None


def test_veto_releases_when_eos_rises():
    c = tts.SilenceController()
    hit = None
    seq = [SPEECH] * 30 + [SILENCE] * 20
    for i, r in enumerate(seq):
        eos = -15.0 if i < 45 else 0.0
        v = c.feed_frame(r, eos)
        if v is not None:
            hit = (i, v)
            break
    assert hit is not None and hit[0] == 45


def test_non_finite_input_fails_explicitly():
    c = tts.SilenceController()
    assert c.feed_frame(float("nan"), 0.0) == "failed_numerical"
    c2 = tts.SilenceController()
    assert c2.feed_frame(SPEECH, float("inf")) == "failed_numerical"


def test_stale_frames_never_stop():
    c = tts.SilenceController()
    seq = [SPEECH] * 30 + [SILENCE] * 30
    assert feed_seq(c, seq, eos=0.0, fresh=False) is None


def test_make_controller_contract():
    # off by default; overrides without a controller fail closed (never silently ignored)
    ctrl, disabled = tts._make_controller(None, 2.0)
    assert ctrl is None and disabled is False
    with pytest.raises(ValueError):
        tts._make_controller(None, 2.0, ctrl_hangover=5)
    with pytest.raises(ValueError):
        tts._make_controller(None, 2.0, ctrl_eos_veto=-3.0)
    with pytest.raises(ValueError):
        tts._make_controller("nope", 2.0)
    # cfg=1.0: veto disabled (unguided EOS), override rejected
    ctrl, disabled = tts._make_controller("rms12v2", 1.0)
    assert disabled is True and ctrl.eos_veto is None
    with pytest.raises(ValueError):
        tts._make_controller("rms12v2", 1.0, ctrl_eos_veto=-3.0)
    # guided default: preset values; overrides apply; preset dict not mutated
    ctrl, disabled = tts._make_controller("rms12v2", 2.0, ctrl_hangover=9)
    assert disabled is False and ctrl.hangover == 9 and ctrl.eos_veto == -10.0
    assert tts.CTRL_PRESETS["rms12v2"]["hangover"] == 12


def test_make_controller_hangover_override_applies():
    ctrl, _ = tts._make_controller("rms12v2", 2.0, ctrl_hangover=22)
    assert ctrl.hangover == 22 and ctrl.veto_cap_silence is None


def test_negative_rms_fails_numerical_and_marks_failed():
    c = tts.SilenceController()
    assert c.feed_frame(-0.1, 0.0) == "failed_numerical"
    assert c.failed is True and c.diagnostics["ctrl_failed"] is True


def _frgen_reference(rms_seq, eos_seq, fresh_seq, *, hangover=12, eos_veto=-10.0,
                    floor_rel=0.02, min_active=8, min_frames=16):
    """Transcription of the fr_gen inline controller block (RMS_FLOOR_DB unset).

    Stop-index oracle: SilenceController must make identical stop decisions on
    identical frame streams (suppress_stop always False here)."""
    import numpy as np
    hist, act, active, silent = [], False, 0, 0
    for i, (v, eos, fresh) in enumerate(zip(rms_seq, eos_seq, fresh_seq)):
        hist.append(float(v))
        arr = np.asarray(hist)
        med = float(np.median(arr)) if len(arr) else 0.0
        p90 = float(np.percentile(np.minimum(arr, 3.0 * med) if med > 0 else arr, 90)) if len(arr) else 0.0
        floor = floor_rel * (max(hist) if hist else 0.0)
        if act and v < max(0.05 * p90, floor):
            act = False
        elif not act and v > max(0.12 * p90, floor):
            act = True
        if act:
            active += 1; silent = 0
        else:
            silent += 1
        if fresh and active >= min_active and i >= min_frames and silent >= hangover \
                and not (eos_veto is not None and eos <= eos_veto):
            return i
    return None


def test_matches_frgen_inline_logic_on_random_streams():
    import numpy as np
    rng = np.random.default_rng(7)
    for trial in range(60):
        n = int(rng.integers(40, 220))
        rms = np.empty(n); state = 0.1
        for i in range(n):
            if rng.random() < 0.08:
                state = float(rng.choice([3e-4, 1e-3, 4e-3, 0.02, 0.05, 0.1, 0.3]))
            rms[i] = state * float(rng.uniform(0.7, 1.3))
        eos = np.where(rng.random(n) < 0.25, -15.0, rng.uniform(-4, 2, n))
        for cadence in ("bridge", "allfresh"):
            fresh = [(i % 2 == 1) if cadence == "bridge" else True for i in range(n)]
            c = tts.SilenceController(**tts.CTRL_PRESETS["rms12v2"])
            got = None
            for i in range(n):
                if c.feed_frame(float(rms[i]), float(eos[i]), fresh=fresh[i]) == "controller_silence":
                    got = i; break
            want = _frgen_reference(rms, eos, fresh)
            assert got == want, (trial, cadence, got, want)


def test_preset_is_opt_in_and_sane():
    assert tts.CTRL_PRESETS["rms12v2"]["hangover"] == 12
    assert tts.CTRL_PRESETS["rms12v2"]["eos_veto"] == -10.0
    assert tts.CTRL_PRESETS["rms12v2"]["floor_rel"] == 0.02


def test_failed_latches_forever():
    c = tts.SilenceController()
    assert c.feed_frame(float("nan"), 0.0) == "failed_numerical"
    assert c.feed_frame(SPEECH, 0.0) == "failed_numerical"


def test_min_frames_is_frame_index_gate_when_hangover_small():
    # hangover=8: silence_run>=8 first at index 15, but the 0-based index gate
    # (>=16) holds the stop to index 16 -- distinguishes index vs frames_fed.
    c = tts.SilenceController(hangover=8)
    hit = feed_seq(c, [SPEECH] * 8 + [SILENCE] * 20, eos=0.0)
    assert hit is not None and hit[0] == 16


def test_make_controller_cfg0_and_cap_override_and_strict_ints():
    ctrl, disabled = tts._make_controller("rms12v2", 0.0)
    assert disabled is True and ctrl.eos_veto is None  # cfg=0 is pure unconditional branch
    with pytest.raises(ValueError):
        tts._make_controller(None, 2.0, ctrl_veto_cap_silence=22)
    ctrl, disabled = tts._make_controller("rms12v2", 2.0, ctrl_veto_cap_silence=22)
    assert ctrl.veto_cap_silence == 22 and disabled is False
    with pytest.raises(ValueError):
        tts._make_controller("rms12v2", 2.0, ctrl_veto_cap_silence=12)  # <= hangover
    with pytest.raises(ValueError):
        tts.SilenceController(hangover=12.9)
    with pytest.raises(ValueError):
        tts.SilenceController(hangover=True)

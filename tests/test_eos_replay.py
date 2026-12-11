"""Tests of the offline stop-rule replay (experiments/r9/next/eos_replay.py)."""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "r9", "next"))
import eos_replay as er  # noqa: E402


def evaluator_loop(logits, eos_threshold, eos_countdown, max_frames):
    """The stop logic of the pinned evaluator's generate(), copied branch by branch (kept frames, ended)."""
    countdown, kept, ended = -1, 0, False
    for i in range(max_frames):
        eos_val = logits[i]
        if eos_val > eos_threshold and countdown < 0:
            countdown = int(eos_countdown)
        if countdown > 0:
            countdown -= 1
        if countdown == 0:
            ended = True
            break
        kept += 1
    return kept, ended


@pytest.mark.parametrize("countdown", [0, 1, 2, 5])
def test_stop_frame_equals_the_evaluator_loop_on_random_traces(countdown):
    rng = random.Random(countdown)
    for _ in range(300):
        n = rng.randint(1, 40)
        lg = [rng.uniform(-6, 1) for _ in range(n)]
        thr = rng.choice([-1.0, -3.0, 0.0])
        frames, fired, _ = er.stop_frame(lg, thr, countdown)
        assert (frames, fired) == evaluator_loop(lg, thr, countdown, n)


def test_first_frame_fire_gives_an_empty_output_and_is_never_good():
    assert er.stop_frame([0.0, -5], -1.0, 1) == (0, True, False)
    assert er.classify(0, True, 0.0, 0.0) == "empty"


def test_shift_is_a_bias_change():
    lg = [-4, -3.2, -2.4, -0.5]
    assert er.stop_frame(lg, -1.0)[0] == 3 and er.stop_frame(lg, -1.0, shift=1.5)[0] == 2 and er.stop_frame(lg, -3.0)[0] == 2
    assert er.stop_frame(lg, -1.0, shift=-1.0) == (4, False, False)


def test_rounded_trace_near_the_threshold_is_ambiguous():
    assert er.stop_frame([-4, -1.0004, 2], -1.0, rounded=True)[2] is True
    assert er.stop_frame([-4, -1.0004, 2], -1.0, rounded=False)[2] is False
    assert er.replay({"logits": [-4, -1.0, 2]}, -1.0, rounded=True)["status"] == "ambiguous"


def test_censored_trajectory_cannot_be_replayed_later_than_its_stop():
    it = {"logits": [-4, -3, -0.5], "censored_at": 2}                      # stopped by the served rule at frame 2
    assert er.replay(it, -1.0) == {"frames": 2, "fired": True, "status": "ok"}
    assert er.replay(it, -3.5) == {"frames": 1, "fired": True, "status": "ok"}        # an earlier stop is exact
    assert er.replay(it, 0.0)["status"] == "censored"                                   # a later one is unknown
    assert er.replay({"logits": [-4, -3, -0.5], "censored_at": None}, 0.0) == {"frames": 3, "fired": False, "status": "ok"}


def test_classes():
    c = lambda f, fired=True: er.classify(f, fired, 2.0, 2.2)            # noqa: E731
    assert c(23) == "early" and c(24) == "good" and c(35) == "good" and c(36) == "late" and c(100, False) == "never"


def test_frame_labels_leave_a_band_and_cap_the_stop_frames():
    lab = er.frame_labels(60, 2.0, 2.2, max_stop_frames=5)
    assert lab[:23] == [0] * 23 and lab[23] is None                       # frame 23 ends at 1.92 s > 1.9 s
    first_stop = lab.index(1)
    assert first_stop == 32 and lab[24:32] == [None] * 8                  # 2.5 s = frame 31.25 -> first full frame 32
    assert lab.count(1) == 5 and lab[37:] == [None] * 23


def test_label_item_rejections_and_band():
    ok = dict(last_phone_end_s=2.0, last_phone_aligned=True, phone_error_to_end=0.1, energy_end_s=2.3, duration_s=5.0)
    assert er.label_item(**ok) == {"end_min": 2.0, "end_max": 2.3, "reject": None, "non_speech_tail": False}
    assert er.label_item(**{**ok, "last_phone_aligned": False})["reject"] == "last_phone_not_aligned"
    assert er.label_item(**{**ok, "phone_error_to_end": 0.5})["reject"] == "phone_error"
    assert er.label_item(**{**ok, "phone_error_to_end": None})["reject"] == "phone_error"
    assert er.label_item(**{**ok, "energy_end_s": 1.4})["reject"] == "energy_ends_before_last_phone"
    assert er.label_item(**{**ok, "energy_end_s": None})["reject"] == "no_energy_end"
    assert er.label_item(**{**ok, "duration_s": 1.5})["reject"] == "end_beyond_audio"


def items():
    mk = lambda i, split, lg, end, **kw: {"id": i, "split": split, "language": "kab", "group": "capped", "logits": lg, "censored_at": None,  # noqa: E731
                                          "end_min": end, "end_max": end, "reject": None, **kw}
    tail = [-2.0] * 60                                                     # the head hovers at -2 after the content: never fires at -1
    return [mk("a", "fit", [-6] * 25 + tail, 2.0), mk("b", "fit", [-6] * 30 + tail, 2.4), mk("c", "replay", [-6] * 20 + tail, 1.6),
            mk("d", "replay", [-6] * 10 + [-1.5] + [-6] * 20 + tail, 2.48),           # an internal pause at -1.5: a shift of +1 would cut it
            mk("e", "replay", [-6] * 30, None, reject="phone_error", end_min=None, end_max=None)]


def test_screen_selects_on_fit_and_reads_on_replay_with_rejections_counted():
    s = er.screen(items(), -1.0, 1, [0.0, 0.5, 1.5], min_judged=1)
    assert s["bias_selection"]["chosen"] == 1.5 and [g["shift"] for g in s["bias_selection"]["grid"]] == [0.0, 0.5, 1.5]
    served, bias = s["candidates"]["served"]["replay"]["all"], s["candidates"]["bias_only"]["replay"]["all"]
    assert served["never"] == 2 and served["rejected"] == 1 and served["judged"] == 2
    assert bias["early"] == 1 and bias["good"] == 1                       # the pause item is cut: visible on replay only
    assert s["rejection_audit"]["replay"]["capped"] == {"n": 3, "labelled": 2, "reasons": {"phone_error": 1}, "labelled_share": 0.6667}


def test_no_qualifying_shift_selects_nothing():
    it = items()[:2]
    it[0]["logits"] = [0.0] + it[0]["logits"]                              # fires at the first frame under every shift >= 0
    s = er.choose_shift(it, [0.0, 1.5], -1.0, 1, min_judged=1)
    assert s["chosen"] is None and len(s["grid"]) == 2


def test_refitted_head_logits_must_cover_every_item():
    with pytest.raises(ValueError):
        er.screen(items(), -1.0, 1, [0.0], heads={"refit": {"a": [0.0]}})
    its = items()
    s = er.screen(its, -1.0, 1, [0.0], heads={"refit": {it["id"]: [-6] * 26 + [0.0] * 60 for it in its}}, min_judged=1)
    assert s["candidates"]["refit"]["fit"]["all"]["good"] == 1


# ------------------------------------------------------------------ eos_dump.split_log (pure part of the dump launcher)
import eos_dump as ed  # noqa: E402


def test_split_log_takes_the_tail_in_order_and_verifies_every_frame():
    log = [9.0, 9.0, 9.0, -4.12345, -3.00049, -1.5, -2.25, 0.5]            # three calls of the parity probe first
    assert ed.split_log(log, [[-4.123, -3.0, -1.5], [-2.25, 0.5]]) == [(3, 6), (6, 8)]
    assert ed.split_log(log, []) == []


def test_split_log_refuses_a_short_log_and_any_mismatch():
    with pytest.raises(ValueError):
        ed.split_log([-1.0], [[-1.0, -2.0]])
    with pytest.raises(ValueError):
        ed.split_log([9.0, -4.0, -3.0], [[-4.0, -3.002]])
    with pytest.raises(ValueError):                                        # an off-by-one cut (one missing main-loop call) is seen
        ed.split_log([-4.0, -3.0, -2.0, -1.0], [[-4.0, -3.0], [-1.0]])


def test_a_logit_equal_to_the_threshold_does_not_fire():
    """The evaluator's rule is strictly greater (found by the mutation run: the random traces never hit equality)."""
    assert er.stop_frame([-1.0, -1.0], -1.0) == (2, False, False) and evaluator_loop([-1.0, -1.0], -1.0, 1, 2) == (2, False)
    assert er.stop_frame([-3.0, -2.0], -1.0, shift=1.0) == (2, False, False)


# ---- regressions from the implementation review (2026-12-11)
def test_no_shift_is_selected_from_too_few_judged_items():
    fit = [it for it in items() if it["split"] == "fit"]
    assert er.choose_shift(fit, [1.5], -1.0, 1, min_judged=30)["chosen"] is None               # 2 judged items < 30
    many = [{**fit[0], "id": f"m{i}"} for i in range(30)]
    assert er.choose_shift(many, [1.5], -1.0, 1, min_judged=30)["chosen"] == 1.5
    assert er.choose_shift(many, [1.5], -1.0, 1)["chosen"] is None                             # the default needs 100
    rejected = [{**fit[0], "id": f"r{i}", "reject": "phone_error", "end_min": None, "end_max": None} for i in range(40)]
    s = er.choose_shift(many + rejected, [1.5], -1.0, 1, min_judged=30)                        # 30 judged, but 57 % of the fit items could not be judged
    assert s["chosen"] is None and s["grid"][0]["judged"] == 30 and s["grid"][0]["not_judged"] == 40


# ---- regressions from the final review (2026-12-11)
def test_a_long_tail_after_the_last_phone_is_not_the_content_end():
    capped = dict(last_phone_end_s=3.0, last_phone_aligned=True, phone_error_to_end=0.1, energy_end_s=19.2, duration_s=19.2)
    lab = er.label_item(**capped)
    assert lab == {"end_min": 3.0, "end_max": 3.0, "reject": None, "non_speech_tail": True}
    assert er.classify(int(10.0 * er.FPS), True, lab["end_min"], lab["end_max"]) == "late"      # a stop inside the babble is late, not good
    assert er.frame_labels(240, lab["end_min"], lab["end_max"]).count(1) == 25                   # and the tail supplies "stop" frames
    assert er.label_item(**{**capped, "energy_end_s": 19.5})["reject"] == "end_beyond_audio"


def test_selection_refuses_stopped_trajectories_and_checks_every_language():
    base = [it for it in items() if it["split"] == "fit"][0]
    many = [{**base, "id": f"m{i}", "language": "it"} for i in range(40)]
    assert "censored" in er.choose_shift(many + [{**base, "id": "c", "censored_at": 30}], [1.5], -1.0, 1, min_judged=30)["refused"]
    cut = [{**base, "id": f"k{i}", "language": "kab", "logits": [0.0] + base["logits"]} for i in range(2)]      # 2 of 12 Kabyle items empty: 17 % there, 1.6 % pooled
    kab = [{**base, "id": f"g{i}", "language": "kab"} for i in range(10)] + cut
    lots = [{**base, "id": f"p{i}", "language": "it"} for i in range(110)]
    s = er.choose_shift(lots + kab, [1.5], -1.0, 1, min_judged=30)
    assert s["grid"][0]["early_or_empty"] <= 0.02 and s["grid"][0]["early_or_empty_by_language"]["kab"] > 0.05 and s["chosen"] is None
    assert er.choose_shift(lots + kab[:10], [1.5], -1.0, 1, min_judged=30)["chosen"] == 1.5

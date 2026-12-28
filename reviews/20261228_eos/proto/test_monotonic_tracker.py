"""Synthetic tests for monotonic_tracker.py. Run: python3 <this file>.

Scenarios mirror the evidence-map failure modes the tracker must NOT
repeat: silent truncation must never verify complete (soft-DP
chance-on-TRUNC failure), pauses must not consume stall budget or
advance the cursor, wrong/reversed targets must stall, missing middle
units must suspect rather than skip, rate warps must still complete,
post-completion speech must be flagged extra, weak-margin evidence
must not advance, and processing must be strictly causal.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from monotonic_tracker import TrackerConfig, track  # noqa: E402

C = 3          # speech classes 0,1,2 ; silence index 3
SIL = np.log([0.02, 0.02, 0.02, 0.94])


def row_for(cls, peak=0.94):
    p = np.full(C + 1, (1.0 - peak) / C)
    p[cls] = peak
    return np.log(p)


def weak_row(cls):
    # peak class barely above rival: margin log(0.40/0.35) = 0.13 < 0.5
    p = np.array([0.40, 0.35, 0.20, 0.05])
    idx = [0, 1, 2, 3]
    order = [cls] + [j for j in idx if j != cls]
    q = np.empty(4)
    for k, j in enumerate(order):
        q[j] = p[k]
    return np.log(q)


def stream(units, frames_per_unit, pause_after=None, pause_frames=6, peak=0.94):
    rows = []
    for i, (u, k) in enumerate(zip(units, frames_per_unit)):
        rows += [row_for(u, peak)] * k
        if pause_after is not None and i == pause_after:
            rows += [SIL] * pause_frames
    return np.array(rows)


TARGET = [0, 1, 2, 1]
FRAMES = [3, 2, 4, 3]
CFG = TrackerConfig(advance_margin=0.5, confirm_frames=2, stall_budget=8)


def test_clean_completion_verifies():
    r = track(stream(TARGET, FRAMES), TARGET, CFG)
    assert r.verdict == "COMPLETE", r.verdict
    assert r.verified_at is not None and r.verified_at < len(r.states)
    assert r.states[r.verified_at] == "TERMINAL_VERIFIED"
    assert r.final_cursor == len(TARGET)
    assert r.extra_speech_frames == 0
    # soft diagnostic rises only at the end, stays low before last unit
    assert r.soft_completion[r.verified_at] > 0.05


def test_truncation_never_verifies():
    # Missing final unit entirely (the soft-DP TRUNC blindness killer).
    r = track(stream(TARGET[:-1], FRAMES[:-1]), TARGET, CFG)
    assert r.verified_at is None, "truncated stream must never verify"
    assert r.verdict.startswith("INCOMPLETE") or r.verdict.startswith("STALLED"), r.verdict
    assert r.final_cursor == len(TARGET) - 1
    assert max(r.soft_completion) < 0.5


def test_wrong_target_stalls_without_verifying():
    # Fully wrong target (all class 2): the opening frames (classes 0/1)
    # give no evidence for unit 0, exhausting the stall budget there.
    # Budget 4 < opening mismatch run (5 frames) by construction.
    cfg = TrackerConfig(advance_margin=0.5, confirm_frames=2, stall_budget=4)
    r = track(stream(TARGET, FRAMES), [2, 2, 2, 2], cfg)
    assert r.verified_at is None
    assert r.final_cursor < len(TARGET)
    assert r.stall_events, "wrong target must exhaust stall budget"


def test_pause_freezes_without_stall():
    base = stream(TARGET, FRAMES)
    paused = stream(TARGET, FRAMES, pause_after=1, pause_frames=6)
    rb = track(base, TARGET, CFG)
    rp = track(paused, TARGET, CFG)
    assert rp.verdict == "COMPLETE" and rb.verdict == "COMPLETE"
    assert rp.stall_events == []
    # cursor identical during pause frames (frozen), completion delayed by 6
    assert rp.verified_at == rb.verified_at + 6
    pause_states = rp.states[5:11]
    assert all(s == "PAUSE_INTERNAL" for s in pause_states), pause_states
    assert all(k == rp.cursor[4] for k in rp.cursor[5:11])


def test_missing_middle_unit_suspects_not_skips():
    # Unit 1 (value 1) frames absent; stream goes 0 -> 2 -> 1.
    # Budget 4 < the 4-frame class-2 run (+1 tail frame) at unit index 1.
    cfg = TrackerConfig(advance_margin=0.5, confirm_frames=2, stall_budget=4)
    r = track(stream([0, 2, 1], [3, 4, 3]), TARGET, cfg)
    assert r.verified_at is None, "must not skip-count its way to complete"
    assert r.stall_events and r.stall_events[0][1] == 1  # stuck at unit index 1


def test_rate_warp_still_completes():
    warped = stream(TARGET, [2 * k for k in FRAMES])
    r = track(warped, TARGET, CFG)
    assert r.verdict == "COMPLETE", r.verdict


def test_babble_tail_flagged_extra():
    rows = list(stream(TARGET, FRAMES)) + [row_for(0)] * 5
    r = track(np.array(rows), TARGET, CFG)
    assert r.verdict == "COMPLETE_WITH_EXTRA", r.verdict
    assert r.extra_speech_frames == 5


def test_weak_margin_never_advances():
    rows = np.array([weak_row(u) for u in TARGET for _ in range(4)])
    r = track(rows, TARGET, CFG)
    assert r.final_cursor == 0 and r.verified_at is None
    assert "UNCERTAIN" in r.states


def test_causality_prefix_consistency():
    full = stream(TARGET, FRAMES, pause_after=0, pause_frames=3)
    rf = track(full, TARGET, CFG)
    for cut in (5, 9, 13):
        rp = track(full[:cut], TARGET, CFG)
        assert rp.states == rf.states[:cut], f"prefix mismatch at cut {cut}"
        assert rp.cursor == rf.cursor[:cut]


def test_fail_closed():
    for bad_logp, bad_target in [
        (np.zeros((3, 4)), []),
        (np.zeros((3, 4)), [0, 7]),
        (np.full((3, 4), np.nan), [0]),
    ]:
        try:
            track(bad_logp, bad_target, CFG)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for target={bad_target}")


ALL = [
    test_clean_completion_verifies,
    test_truncation_never_verifies,
    test_wrong_target_stalls_without_verifying,
    test_pause_freezes_without_stall,
    test_missing_middle_unit_suspects_not_skips,
    test_rate_warp_still_completes,
    test_babble_tail_flagged_extra,
    test_weak_margin_never_advances,
    test_causality_prefix_consistency,
    test_fail_closed,
]

if __name__ == "__main__":
    for fn in ALL:
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL TRACKER TESTS PASS")

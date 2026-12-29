"""CPU prototype tests: G-50Hz-v2 DP semantics + capped-remaining labels.

Synthetic emissions only — no trained verifier exists yet (LAN item).
The DP contract pinned here is what Helium/Neon converged on after
round-1 defects (beta==0 background, SIL/GARBAGE softmax collision,
cyclic Forward, post-complete jump-back) were removed.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reviews" / "20261229_arch"))
sys.path.insert(0, str(ROOT / "upbn"))

import g50_dp as g50  # noqa: E402

P = 4  # phones 0..3, blank index 0 in emission vectors


def peaked(sym, hi=-0.05, lo=-6.0):
    # sym: 0 = blank, else phone id; emission index = 0 blank, 1+id phone
    v = [lo] * (P + 1)
    v[0 if sym == 0 else 1 + sym] = hi
    return v


def run_seq(dp, symbols):
    """Feed (symbol, vad) sequence; vad True iff symbol != blank."""
    st = None
    for s in symbols:
        st = dp.step(peaked(s), vad_active=(s != 0))
    return st


def test_clean_sequence_latches_verified():
    dp = g50.KnownTextDP([1, 2, 3], P)
    st = run_seq(dp, [0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0])
    assert st.completed and st.p_complete >= 0.95
    assert dp.success_label() == "COMPLETE_VERIFIED"
    assert st.oov_frac == 0.0


def test_omission_separates_llr_and_blocks_latch():
    # Audio speaks phones 1 and 3, skipping 2 entirely.
    dp = g50.KnownTextDP([1, 2, 3], P)
    st = run_seq(dp, [0, 1, 1, 1, 1, 0, 0, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0])
    assert not st.completed
    assert st.llr_win < 0.0


def test_internal_pause_does_not_reset_or_cut():
    dp = g50.KnownTextDP([1, 2, 3], P)
    seq = [0, 1, 1, 1, 1] + [0] * 30 + [0, 0, 2, 2, 2, 2, 0, 0, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0]
    st = run_seq(dp, seq)
    assert st.completed


def test_scripted_reduplication_completes_without_repeat_flag():
    dp = g50.KnownTextDP([1, 1, 2], P)
    st = run_seq(dp, [0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0])
    assert st.completed
    assert not st.repeat_flag


def test_latch_is_monotonic_under_post_speech_babble():
    dp = g50.KnownTextDP([1, 2], P)
    st = run_seq(dp, [0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0])
    assert st.completed
    # babble after completion: latch must NOT un-fire (jump-back bug)
    st2 = run_seq(dp, [3, 3, 1, 2, 3, 1, 2, 3])
    assert st2.completed
    assert st2.post_latch_vad_run >= 8


def test_oov_phone_wildcard_and_downgraded_label():
    # phone 3 unseen by verifier; audio still realizes it (peaked emit)
    dp = g50.KnownTextDP([1, 3, 2], P, seen={0, 1, 2})
    assert dp.oov_frac == pytest.approx(1 / 3)
    st = run_seq(dp, [0, 1, 1, 1, 1, 0, 0, 3, 3, 3, 3, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0])
    assert st.completed
    assert dp.success_label() == "COMPLETE_PARTIAL_OOV_VERIFIED"


def test_nonfinite_emission_fails_closed():
    dp = g50.KnownTextDP([1, 2], P)
    with pytest.raises(ValueError):
        dp.step([float("nan")] * (P + 1), vad_active=True)
    with pytest.raises(ValueError):
        dp.step([0.0] * P, vad_active=True)  # wrong width


def test_capped_remaining_label_semantics():
    import numpy as np
    import progress_labels as pl

    # 3 phones, ratio 1: states per latent frame directly.
    states = [-1, 0, 0, 1, 1, 2, 2, -1]
    frac = pl.remaining_fraction(states, 3, ratio=1)
    cap = pl.capped_remaining(states, 3, k_cap=12, ratio=1)
    # frame-start: before = [0,0,1,1,2,2,3,3]
    assert np.allclose(cap, (3 - np.array([0, 0, 1, 1, 2, 2, 3, 3])) / 12.0)
    assert frac[0] == 1.0 and frac[-1] == 0.0
    # length-invariance: eps=0.05 on capped == 0.6 phones at any L;
    # saturates at 1.0 while >k_cap phones remain
    long_states = [-1] * 4 + list(range(30)) + [-1] * 4
    cap_long = pl.capped_remaining(long_states, 30, k_cap=12, ratio=1)
    assert cap_long[0] == 1.0 and cap_long[10] == 1.0  # still >12 remaining
    assert cap_long[-1] == 0.0
    with pytest.raises(ValueError):
        pl.capped_remaining(states, 3, k_cap=0, ratio=1)


# --- Brute-force lattice enumeration vs DP (independent math check) ---

def _brute(target, emissions, kappa_step, kappa_skip):
    """Exhaustive path enumeration. Returns (best_score, end_logsumexp)
    over all paths through the constrained lattice with the DP's exact
    transition penalties (stay 0; advance into phone -kappa_step; skip
    -kappa_skip). Independent of the DP recursions."""
    import math
    L = len(target)
    NS = 2 * L + 1

    def emit(t, j):
        if j % 2 == 0:
            return emissions[t][0]
        return emissions[t][1 + target[(j - 1) // 2]]

    lists = {0: [0.0]}
    for t in range(len(emissions)):
        nxt = {}
        for j in range(NS):
            vals = []
            if j in lists:
                vals += lists[j]
            if (j - 1) in lists:
                pen = kappa_step if j % 2 == 1 else 0.0
                vals += [s - pen for s in lists[j - 1]]
            if (j - 2) in lists:
                if j % 2 == 0:
                    vals += [s - kappa_skip for s in lists[j - 2]]
                elif target[(j - 1) // 2] != target[(j - 3) // 2]:
                    vals += [s - kappa_step for s in lists[j - 2]]
                # identical adjacent phones: direct transition FORBIDDEN
            if vals:
                nxt[j] = [s + emit(t, j) for s in vals]
        lists = nxt
    all_scores = [s for lst in lists.values() for s in lst]
    end_scores = lists.get(NS - 1, []) + lists.get(NS - 2, [])
    m = max(end_scores)
    end_lse = m + math.log(sum(math.exp(v - m) for v in end_scores))
    return max(all_scores), end_lse


def test_dp_matches_bruteforce_enumeration():
    import math
    import random
    rng = random.Random(7)
    for trial, (target, T) in enumerate([([1, 2], 6), ([2, 0, 3], 7), ([1, 1], 6)]):
        P_ = 4
        emissions = []
        for _ in range(T):
            row = [rng.uniform(-6, -0.05) for _ in range(P_ + 1)]
            row[rng.randrange(P_ + 1)] = -0.05
            m = max(row) + math.log(sum(math.exp(v - max(row)) for v in row))
            emissions.append([v - m for v in row])  # normalized log-probs
        dp = g50.KnownTextDP(target, P_, kappa_step=0.3, kappa_skip=1.7)
        st = None
        for t in range(T):
            st = dp.step(emissions[t], vad_active=True)
        best, end_lse = _brute(target, emissions, 0.3, 1.7)
        # Viterbi best path: exact match with enumeration maximum
        assert abs(st.v_star - best) < 1e-9, (trial, st.v_star, best)
        # Forward end-state logsumexp: exact match with enumeration
        m = max(dp.alpha[-1], dp.alpha[-2])
        dp_end_lse = m + math.log(math.exp(dp.alpha[-1] - m) + math.exp(dp.alpha[-2] - m))
        assert abs(dp_end_lse - end_lse) < 1e-9, (trial, dp_end_lse, end_lse)


# --- Reviewer regression tests (Helium/Neon 2026-12-29) ---

def test_geminate_single_long_phone_does_not_complete():
    # Target [1,1] needs two separated bursts + intervening blank; one long
    # phone-1 run must NOT falsely complete (geminate invariant).
    dp = g50.KnownTextDP([1, 1], P)
    st = run_seq(dp, [0] + [1] * 8 + [0] * 8)
    assert not st.completed
    dp2 = g50.KnownTextDP([1, 1], P)
    st2 = run_seq(dp2, [0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    assert st2.completed


def test_direct_phone_to_phone_distinct_completes_without_blank():
    dp = g50.KnownTextDP([1, 2], P)
    st = run_seq(dp, [0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0])
    assert st.completed


def test_late_omission_not_diluted_by_long_clean_prefix():
    # Omit phone #5 of 10, then finish cleanly: p_complete saturates and
    # utterance-mean LLR dilutes to ~0, but the backtrace skip count must
    # block the latch at any length (Helium dilution counterexample).
    phones = [1, 2, 3, 1, 2, 3, 1, 2, 3, 2]
    seq = [0]
    for ph in phones[:4] + phones[5:]:  # phones[4] never sounds
        seq += [ph] * 4 + [0, 0]
    seq += [0] * 8
    dp = g50.KnownTextDP(phones, P)
    st = run_seq(dp, seq)
    assert st.p_complete >= 0.95  # posterior saturates despite omission
    assert not st.completed
    assert st.n_skips_non_oov >= 1


def test_clean_long_utterance_no_repeat_false_alarm():
    phones = [1, 2, 3] * 14  # 42 phones
    seq = [0]
    for ph in phones:
        seq += [ph] * 3 + [0]
    seq += [0] * 6
    dp = g50.KnownTextDP(phones, P)
    flagged = False
    for s in seq:
        st = dp.step(peaked(s), vad_active=(s != 0))
        flagged = flagged or st.repeat_flag
    assert not flagged
    assert st.completed


def test_unscripted_mid_repeat_fires_shadow():
    P5 = 5

    def pk(sym):
        v = [-6.0] * (P5 + 1)
        v[0 if sym == 0 else 1 + sym] = -0.05
        return v

    dp = g50.KnownTextDP([1, 2, 3, 4], P5, word_boundaries=[0, 2])
    seq = [0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0,
           1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0, 3, 3, 3, 3, 0, 0, 4, 4, 4, 4, 0, 0, 0, 0]
    flagged = False
    for s in seq:
        st = dp.step(pk(s), vad_active=(s != 0))
        flagged = flagged or st.repeat_flag
    assert flagged


def test_oov_long_phone_completes_but_skipped_oov_slot_fails():
    # Long real OOV phone (8 subframes): entry-penalty semantics must not
    # make skipping cheaper than emitting.
    dp = g50.KnownTextDP([1, 3, 2], P, seen={0, 1, 2})
    st = run_seq(dp, [0, 1, 1, 1, 1, 0, 0] + [3] * 8 + [0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0])
    assert st.completed
    assert dp.success_label() == "COMPLETE_PARTIAL_OOV_VERIFIED"
    # OOV slot never occupied (audio omits phone 3): occupancy guard blocks.
    dp2 = g50.KnownTextDP([1, 3, 2], P, seen={0, 1, 2})
    st2 = run_seq(dp2, [0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0])
    assert not st2.completed


def test_aggregate_frame_ors_repeat_and_vad():
    dp = g50.KnownTextDP([1, 2], P)
    states = []
    for s in [0, 1, 1, 1]:
        states.append(dp.step(peaked(s), vad_active=(s != 0)))
    agg = g50.aggregate_frame(states)
    assert agg["ver_vad_active"] is True
    assert agg["ver_completed"] == states[-1].completed
    assert "ver_repeat" in agg and "ver_llr_ok" in agg

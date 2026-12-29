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


# --- Track D diagnostic timestamps (reviews/20261229_prep/TIMESTAMPS.md) ---

CLEAN_SEQ = [0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0]
# Planted occupancy spans [start_sub, end_sub) for CLEAN_SEQ targets [1,2,3].
CLEAN_SPANS = [(1, 5), (7, 11), (13, 17)]


def _feed(dp, symbols):
    for s in symbols:
        dp.step(peaked(s), vad_active=(s != 0))
    return dp


def _spans(ts):
    return [(t.start_sub, t.end_sub) for t in ts]


def test_timestamps_clean_segments_match_planted_spans():
    dp = _feed(g50.KnownTextDP([1, 2, 3], P), CLEAN_SEQ)
    ts = dp.timestamps()
    assert [t.phone_idx for t in ts] == [0, 1, 2]
    # Exact on this deterministic synthetic sequence (spec tolerance +-1).
    assert _spans(ts) == CLEAN_SPANS
    for t, (s0, e0) in zip(ts, CLEAN_SPANS):
        assert abs(t.start_sub - s0) <= 1 and abs(t.end_sub - e0) <= 1
        assert t.start_s == pytest.approx(s0 / 50.0)
        assert t.end_s == pytest.approx(e0 / 50.0)
        assert t.duration_s == pytest.approx(t.duration_sub / 50.0)
    assert g50.KnownTextDP([1], P).timestamps() == []


def test_timestamps_committed_flips_after_phone_and_blank_exit():
    dp = g50.KnownTextDP([1, 2, 3], P)
    _feed(dp, CLEAN_SEQ[:5])          # through frame 4: still inside phone 0
    t0 = dp.timestamps()[0]
    assert (t0.start_sub, t0.end_sub) == (1, 5) and not t0.committed
    _feed(dp, CLEAN_SEQ[5:6])         # frame 5: following blank state only
    assert not dp.timestamps()[0].committed
    _feed(dp, CLEAN_SEQ[6:8])         # frame 7: phone 1 state 3 > 2*0+2
    assert dp.timestamps()[0].committed
    _feed(dp, CLEAN_SEQ[8:])
    assert all(t.committed for t in dp.timestamps())


def test_timestamps_committed_segments_stable_under_later_frames():
    dp = _feed(g50.KnownTextDP([1, 2, 3], P), CLEAN_SEQ)
    before = [(t.phone_idx, t.start_sub, t.end_sub)
              for t in dp.timestamps() if t.committed]
    assert len(before) == 3
    _feed(dp, [0] * 10)               # more trailing silence frames
    after = [(t.phone_idx, t.start_sub, t.end_sub)
             for t in dp.timestamps() if t.committed]
    assert after == before


def test_timestamps_provisional_segment_revises_under_strong_evidence():
    # Weak blank-ish frames transiently take the best path out of phone 0
    # into its following blank (provisional end=3); later strong phone-1
    # frames pull the boundary back to 9. No segment is committed at the
    # first snapshot, so the revision only touches provisional output.
    def custom(mapping):
        v = [-6.0] * (P + 1)
        for i, x in mapping.items():
            v[i] = x
        return v

    amb = custom({0: -0.9, 2: -1.0, 3: -1.4})  # blank-ish, phone1 idx2, phone2 idx3
    dp = g50.KnownTextDP([1, 2], P)
    dp.step(peaked(0), vad_active=False)
    _feed(dp, [1, 1])
    for _ in range(3):
        dp.step(amb, vad_active=True)
    snap_a = dp.timestamps()
    assert len(snap_a) == 1
    assert (snap_a[0].start_sub, snap_a[0].end_sub) == (1, 3)
    assert not snap_a[0].committed
    _feed(dp, [1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0])
    snap_b = dp.timestamps()
    assert (snap_b[0].phone_idx, snap_b[0].start_sub, snap_b[0].end_sub) == (0, 1, 9)
    assert snap_b[0].end_sub != snap_a[0].end_sub  # provisional boundary revised


def test_timestamps_internal_pause_and_terminal_gap():
    seq = [0, 1, 1, 1, 1] + [0] * 30 + [0, 0, 2, 2, 2, 2, 0, 0, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0]
    ts = _feed(g50.KnownTextDP([1, 2, 3], P), seq).timestamps()
    assert ts[0].gap_kind == "internal_pause"
    assert ts[0].gap_after_s == pytest.approx(32 / 50.0)  # frames 5..36 silent
    assert ts[0].end_sub + round(ts[0].gap_after_s * 50) == ts[1].start_sub
    # Terminal silence after the last phone (clean seq: 7 trailing blanks).
    last = _feed(g50.KnownTextDP([1, 2, 3], P), CLEAN_SEQ).timestamps()[-1]
    assert last.gap_kind == "terminal"
    assert last.gap_after_s == pytest.approx(7 / 50.0)
    # Direct phone->phone transition: no gap.
    direct = _feed(g50.KnownTextDP([1, 2], P),
                   [0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]).timestamps()
    assert direct[0].gap_kind == "none" and direct[0].gap_after_s == 0.0


def test_timestamps_uncertainty_higher_on_ambiguous_than_peaked():
    peaked_ts = _feed(g50.KnownTextDP([1, 2, 3], P), CLEAN_SEQ).timestamps()

    def mild(sym):
        v = [-1.8] * (P + 1)
        v[0 if sym == 0 else 1 + sym] = -1.2
        return v

    dp = g50.KnownTextDP([1, 2, 3], P)
    for s in CLEAN_SEQ:
        dp.step(mild(s), vad_active=(s != 0))
    mild_ts = dp.timestamps()
    assert _spans(mild_ts) == CLEAN_SPANS  # same structure, same alignment
    for tp, tm in zip(peaked_ts, mild_ts):
        assert tp.boundary_entropy is not None and tm.boundary_entropy is not None
        assert tm.boundary_entropy > tp.boundary_entropy
    assert peaked_ts[0].boundary_entropy < 0.1
    assert mild_ts[0].boundary_entropy > 0.5


def test_timestamps_word_aggregation_matches_phone_segments():
    dp = _feed(g50.KnownTextDP([1, 2, 3], P, word_boundaries=[0, 2]), CLEAN_SEQ)
    ts = dp.timestamps()
    assert [t.word_idx for t in ts] == [0, 0, 1]
    words = dp.word_timestamps()
    assert [(w.range_idx, w.start_phone, w.end_phone) for w in words] == [(0, 0, 2), (1, 2, 3)]
    assert (words[0].start_sub, words[0].end_sub) == (ts[0].start_sub, ts[1].end_sub)
    # Span includes the 2 blank subframes between phones 0 and 1.
    assert words[0].duration_sub == ts[0].duration_sub + ts[1].duration_sub + 2
    assert (words[1].start_sub, words[1].end_sub) == (ts[2].start_sub, ts[2].end_sub)
    assert all(w.committed for w in words)
    assert g50.KnownTextDP([1, 2], P).word_timestamps() is None


def test_timestamps_syllable_none_without_and_correct_with_boundaries():
    bare = _feed(g50.KnownTextDP([1, 2, 3], P), CLEAN_SEQ)
    assert bare.syllable_timestamps() is None
    assert all(t.syllable_idx is None for t in bare.timestamps())

    # Start-indices form (same convention as word_boundaries).
    dp = _feed(g50.KnownTextDP([1, 2, 3], P, syllable_boundaries=[0, 2]), CLEAN_SEQ)
    assert dp.syllable_ranges == [(0, 2), (2, 3)]
    assert [t.syllable_idx for t in dp.timestamps()] == [0, 0, 1]
    sylls = dp.syllable_timestamps()
    assert [(s.range_idx, s.start_phone, s.end_phone) for s in sylls] == [(0, 0, 2), (1, 2, 3)]
    assert (sylls[0].start_sub, sylls[0].end_sub) == (1, 11)
    assert (sylls[1].start_sub, sylls[1].end_sub) == (13, 17)

    # Explicit phone-index ranges form.
    dp2 = _feed(g50.KnownTextDP([1, 2, 3], P, syllable_boundaries=[(0, 1), (1, 3)]), CLEAN_SEQ)
    assert [t.syllable_idx for t in dp2.timestamps()] == [0, 1, 1]
    assert [(s.start_phone, s.end_phone) for s in dp2.syllable_timestamps()] == [(0, 1), (1, 3)]
    with pytest.raises(ValueError):
        g50.KnownTextDP([1, 2, 3], P, syllable_boundaries=[(0, 2), (1, 3)])


def test_oov_occupancy_requires_vad_active_frame():
    # Helium review regression: an OOV phone state visited only on
    # VAD-inactive (silent) subframes must NOT satisfy oov_ok.
    dp = g50.KnownTextDP([1, 3, 2], P, seen={1, 2})  # phone 3 is OOV
    # Speak 1, emit phone-3-shaped frames with vad=False, speak 2, silence.
    seq = [0, 1, 1, 1, 1, 0, 0]
    for s in seq:
        dp.step(peaked(s), vad_active=(s != 0))
    for _ in range(4):
        dp.step(peaked(3), vad_active=False)  # right shape, NOT active
    for s in [0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0]:
        dp.step(peaked(s), vad_active=(s != 0))
    _, _, occupied, _ = dp._backtrace_counts()
    assert 1 not in occupied  # OOV index 1 never VAD-occupied
    if dp.completed:  # must never be certified on silent occupancy
        assert dp.success_label() != "COMPLETE_PARTIAL_OOV_VERIFIED"


def test_word_llr_attribution_skips_initial_state():
    # Helium review regression: _word_llrs must attribute frame t's LLR
    # to path[t+1] (path[0] is the pre-frame state), not path[t].
    dp = g50.KnownTextDP([1, 2], P, word_boundaries=[0, 1])
    st = None
    for s in [0, 1, 1, 0, 2, 2, 0, 0, 0, 0, 0, 0]:
        st = dp.step(peaked(s), vad_active=(s != 0))
    assert st.min_word_llr is not None
    # Both words spoken cleanly: per-word LLRs should not be the garbage
    # shifted attribution (which mixes word-boundary frames); require
    # the clean sequence's min to stay above the latch floor vicinity.
    assert st.min_word_llr > -2.0

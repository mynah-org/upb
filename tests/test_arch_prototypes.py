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

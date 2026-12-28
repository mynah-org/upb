"""P0 cursor tests. Run: python3 -m pytest -q reviews/20261228_eos2/proto/test_cursor.py

The two swapped-stream tests are the conflation killers: they FAIL if
verified-completion is ever derived from the attention cursor alone
(cursor == content), because swapping the hidden stream under a fixed
attention matrix must swap the verdict.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cursor as cur
import synthetic as syn


@pytest.fixture(scope="module")
def decoder():
    cal = syn.clean(seed=99)
    return cur.fit_content_decoder(cal.hidden, cal.realised_class)


def report(scen, decoder):
    return cur.analyse(scen.attn, scen.hidden, scen.target, decoder)


def test_clean_verifies(decoder):
    r = report(syn.clean(), decoder)
    assert r.verdict == "COMPLETE_VERIFIED"
    assert r.verified_complete and r.declared.declared_complete
    assert r.realised.realised_complete
    assert r.realised.evidenced_units == list(syn.clean().target)


def test_omission_declared_jump_never_verifies(decoder):
    s = syn.omission()
    r = report(s, decoder)
    assert r.declared.declared_complete is True      # cursor jumped to terminal
    assert r.realised.realised_complete is False     # final unit never realised
    assert r.verified_complete is False              # <-- conflation guard
    assert r.verdict == "OMISSION_SUSPECTED"
    assert s.C[-1] == False and s.A[-1] == True      # ground truth agrees


def test_wrong_suffix_never_verifies(decoder):
    r = report(syn.wrong_suffix(), decoder)
    assert r.declared.declared_complete is True
    assert r.realised.realised_complete is False
    assert r.verified_complete is False
    assert r.verdict == "WRONG_SUFFIX_SUSPECTED"


def test_swapped_hidden_verdict_follows_content_not_cursor(decoder):
    """CONFLATION KILLER: fixed (complete) attention, swapped hidden."""
    clean_s, omit_s = syn.clean(), syn.omission()
    # omission hidden padded with silence rows to clean length:
    pad = np.repeat(omit_s.hidden[-1:], len(clean_s.hidden) - len(omit_s.hidden), axis=0)
    omit_hidden_padded = np.concatenate([omit_s.hidden, pad], axis=0)
    r_clean = cur.analyse(clean_s.attn, clean_s.hidden, clean_s.target, decoder)
    r_swap = cur.analyse(clean_s.attn, omit_hidden_padded, clean_s.target, decoder)
    assert r_clean.verified_complete is True
    assert r_swap.declared.declared_complete is True   # same attention!
    assert r_swap.realised.realised_complete is False  # missing final unit
    assert r_swap.verified_complete is False, "cursor==content conflation"
    assert r_swap.verdict == "OMISSION_SUSPECTED"
    # reverse swap: omission attention (jumped) + clean hidden -> verifies
    r_rev = cur.analyse(omit_s.attn, clean_s.hidden[:len(omit_s.hidden)],
                        omit_s.target, decoder)
    assert r_rev.realised.realised_complete is True
    assert r_rev.verified_complete is True  # follows content, not the jump


def test_repetition_loop_stalls_and_never_verifies(decoder):
    s = syn.repetition_loop()
    r = report(s, decoder)
    assert r.verdict == "REPETITION_SUSPECTED"
    assert not r.verified_complete
    assert "LONG_STALL" in r.flags
    assert r.declared.features.final_expected_norm < 0.5


def test_repetition_then_complete_still_verifies(decoder):
    r = report(syn.repetition_then_complete(), decoder)
    assert r.verdict == "COMPLETE_VERIFIED" and r.verified_complete


def test_internal_pause_freezes_cursor_without_completion(decoder):
    s = syn.internal_pause()
    r = report(s, decoder)
    f = r.declared.features
    # pause frames 6..13: expected position frozen, C=0 throughout,
    # A fires late in the pause -- yet no completion is declared.
    assert np.allclose(f.expected_pos[6:14], f.expected_pos[6])
    assert not s.C[6:14].any()
    assert s.A[10:14].all()  # acoustic-ending evidence alone...
    assert r.verdict == "COMPLETE_VERIFIED"  # ...only completes after suffix
    # no frame during the pause has END ground truth
    assert not s.END[6:14].any()


def test_rate_variation_scales_cursor_speed(decoder):
    fast = cur.declared_cursor(syn.rate_fast().attn).features
    slow = cur.declared_cursor(syn.rate_slow().attn).features

    def advance_per_frame(f):
        # total cursor travel per frame: the rate-visible quantity
        # (per-boundary jump size is rate-invariant by construction)
        return float(np.sum(np.maximum(f.delta_expected, 0.0)) / len(f.delta_expected))

    assert advance_per_frame(fast) > advance_per_frame(slow)
    assert report(syn.rate_fast(), decoder).verified_complete
    assert report(syn.rate_slow(), decoder).verified_complete


def test_cursor_features_values():
    L = 6
    peaked = np.zeros((3, L)); peaked[:, -1] = 0.9; peaked[:, 0] = 0.1
    uniform = np.full((3, L), 1.0 / L)
    fp, fu = cur.cursor_features(peaked), cur.cursor_features(uniform)
    assert fu.entropy[0] > fp.entropy[0]
    assert fp.mass_terminal[0] > 0.8 and fp.final_expected_norm > 0.8
    s = syn.clean()
    fc = cur.cursor_features(s.attn)
    assert fc.backward_jump_total == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(fc.expected_norm) >= -1e-9)  # monotone on clean
    assert fc.mass_terminal[-1] > fc.mass_terminal[0]


def test_declarative_gap_under_conflation_scenarios(decoder):
    def dec(s):
        return cur.decodability(s.attn, s.hidden, s.realised_class,
                                s.declared_pos, s.realised_cursor,
                                len(s.target), decoder)
    d_clean, d_omit, d_wrong = dec(syn.clean()), dec(syn.omission()), dec(syn.wrong_suffix())
    assert d_clean.cursor_to_declared_r2 > 0.8
    assert d_clean.content_frame_accuracy > 0.9
    # cursor predicts declared progress everywhere, but realised
    # progress only where declared==realised: the gap is the signature.
    assert d_omit.declared_realised_gap_r2 > d_clean.declared_realised_gap_r2 + 0.05
    assert d_wrong.declared_realised_gap_r2 > d_clean.declared_realised_gap_r2 + 0.15


def test_fail_closed():
    with pytest.raises(ValueError):
        cur.cursor_features(np.zeros((0, 4)))
    with pytest.raises(ValueError):
        cur.cursor_features(np.full((3, 4), np.nan))
    with pytest.raises(ValueError):
        cur.cursor_features(np.zeros((3, 4)))  # zero-mass rows


def test_declared_alone_never_verifies_anywhere(decoder):
    for builder in (syn.omission, syn.wrong_suffix, syn.repetition_loop):
        r = report(builder(), decoder)
        if r.declared.declared_complete:
            assert r.verified_complete == r.realised.realised_complete

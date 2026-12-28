"""Run: python3 -m pytest -q reviews/20261228_cont/eosfix/test_cursor_contract.py"""
import dataclasses
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cursor_contract as cc


def make_step(layout, w, n_rows=1):
    w = np.asarray(w, dtype=np.float64)
    return np.broadcast_to(w, (n_rows, layout.n_layers, layout.n_heads, len(w))).copy()


def small_layout():
    return cc.Layout(n_b=1, n_v=1, n_seg=4, n_layers=1, n_heads=1)


def test_default_24_16_shape_and_region_masses_sum_to_one():
    layout = cc.Layout(n_b=1, n_v=5, n_seg=7)  # defaults: 24 layers, 16 heads
    assert (layout.n_layers, layout.n_heads) == (24, 16)
    rng = np.random.default_rng(0)
    steps, histories = [], []
    for h in (1, 2, 3):
        kv = cc.expected_kv_len(layout, h)
        w = rng.random(kv) + 0.05
        steps.append(make_step(layout, w / w.sum()))
        histories.append(h)
    s = cc.summarize_frames(steps, layout, histories=histories)
    assert s.text_slice_raw.shape == (3, 24, 16, 7)
    assert s.raw_text_mass.shape == (3, 24, 16)
    total = (s.raw_bos_mass + s.raw_voice_mass + s.raw_text_mass
             + s.raw_history_mass)
    assert np.allclose(total, 1.0, atol=1e-9)
    assert np.all((s.com_text_renorm >= 0) & (s.com_text_renorm <= 6))


def test_kv_length_pinned_fails_closed_off_by_one():
    layout = small_layout()  # prefix 6
    step = make_step(layout, np.ones(7) / 7)  # kv=7 == prefix+1 (acoustic BOS)
    cc.summarize_step(step, layout, history=1)  # exact pin passes
    cc.summarize_step(step, layout, step_index=0)  # step0 -> history 1 passes
    for bad_history in (0, 2):
        with pytest.raises(cc.LayoutError):
            cc.summarize_step(step, layout, history=bad_history)
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(step, layout)  # unpinned: refuses to guess
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(make_step(layout, np.ones(6) / 6), layout, step_index=0)


def test_row0_only_under_cfg():
    layout = small_layout()
    w0 = np.array([0.0, 0.1, 0.0, 0.0, 0.9, 0.0, 0.0])      # sharp text seg 2
    w1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])      # unconditional: sink
    both = np.concatenate([make_step(layout, w0), make_step(layout, w1)], axis=0)
    s_both = cc.summarize_step(both, layout, history=1)
    s_row0 = cc.summarize_step(make_step(layout, w0), layout, history=1)
    assert np.allclose(s_both.raw_text_mass, s_row0.raw_text_mass)
    assert np.allclose(s_both.com_text_renorm, 2.0)
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(both, layout, history=1, row=1)


def test_raw_renorm_and_value_weighted_reported_together():
    layout = small_layout()
    # pos: bos .5 | voice .1 | text .1,.1,.1,.1 | history 0
    w = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0])
    v = np.array([0.01, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0])  # text seg0 huge ||v||
    s = cc.summarize_step(make_step(layout, w), layout, history=1,
                          value_norms=make_step(layout, v))
    assert float(s.raw_text_mass[0, 0]) == pytest.approx(0.4)
    assert float(s.raw_bos_mass[0, 0]) == pytest.approx(0.5)  # sink-inclusive
    assert float(s.com_text_renorm[0, 0]) == pytest.approx(1.5)
    # w*||v|| text weights [1,.1,.1,.1]: COM = .6/1.3
    assert float(s.com_text_value_weighted[0, 0]) == pytest.approx(0.6 / 1.3)
    s_nov = cc.summarize_step(make_step(layout, w), layout, history=1)
    assert np.isnan(s_nov.com_text_value_weighted[0, 0])  # not silently = plain


def test_no_terminal_sentinel_last_segment_is_content():
    field_names = [f.name for f in dataclasses.fields(cc.FramesSummary)]
    assert not any("terminal" in n or "sentinel" in n for n in field_names)
    layout = cc.Layout(n_b=1, n_v=2, n_seg=12, n_layers=1, n_heads=1)
    sl = cc.last_k_text_slice(layout, 10)
    assert (sl.start, sl.stop) == (5, 15)  # last 10 TEXT, stop at text_end
    assert cc.expected_kv_len(layout, 1) == 16  # pos15 = acoustic BOS excluded
    with pytest.raises(cc.LayoutError):
        cc.last_k_text_slice(layout, 13)  # would spill into voice: fail closed
    w = np.zeros(16); w[14] = 1.0  # last text segment (content)
    s = cc.summarize_step(make_step(layout, w), layout, history=1)
    assert float(s.mass_last_text_segment[0, 0]) == pytest.approx(1.0)
    assert float(s.text_slice_raw[0, 0, -1]) == pytest.approx(1.0)


def test_elapsed_clock_negative_control():
    layout = cc.Layout(n_b=1, n_v=3, n_seg=6, n_layers=2, n_heads=2)
    s = cc.elapsed_clock_negative_control(layout, n_steps=8)
    # (a) absolute COM strictly grows with history: elapsed-clock fake
    diffs = np.diff(s.com_absolute[:, 0, 0])
    assert np.all(diffs > 0)
    # (b) renormalised COM stays sharp at last segment while raw mass ~0
    assert np.allclose(s.com_text_renorm, layout.n_seg - 1)
    assert np.allclose(s.raw_text_mass, 1e-6)
    assert np.all(s.low_text_mass)
    assert np.allclose(s.raw_bos_mass, 0.6)
    # zero-text variant: renorm undefined (NaN), clock still grows
    s0 = cc.elapsed_clock_negative_control(layout, n_steps=4, text_mass=0.0)
    assert np.all(np.isnan(s0.com_text_renorm))
    assert np.all(np.diff(s0.com_absolute[:, 0, 0]) > 0)


def test_row_sum_validation():
    layout = small_layout()
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(make_step(layout, np.ones(7) * 2 / 7), layout, history=1)


def test_3d_input_requires_explicit_row0_attestation():
    # Neon round-3: a caller-sliced row 1 under CFG must not pass silently.
    layout = small_layout()
    w3 = np.zeros((layout.n_layers, layout.n_heads, 7)); w3[:, :, 0] = 1.0
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(w3, layout, history=1)
    s = cc.summarize_step(w3, layout, history=1, assume_row0=True)
    assert float(s.raw_bos_mass[0, 0]) == pytest.approx(1.0)


def test_value_weighted_region_masses_expose_sink():
    # Neon round-3: sinks carry large w but tiny ||v||; raw masses alone
    # misclassify. w=[.5 bos, .1 voice, .4 text], v bos=.01 rest=1:
    # wv total = .005+.1+.4 = .505 -> vw_text=.4/.505, vw_bos=.005/.505.
    layout = small_layout()
    w = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0])
    v = np.array([0.01, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    s = cc.summarize_step(make_step(layout, w), layout, history=1,
                          value_norms=make_step(layout, v))
    assert float(s.vw_text_mass[0, 0]) == pytest.approx(0.4 / 0.505)
    assert float(s.vw_bos_mass[0, 0]) == pytest.approx(0.005 / 0.505)
    assert float(s.vw_voice_mass[0, 0]) == pytest.approx(0.1 / 0.505)
    assert float(s.vw_history_mass[0, 0]) == pytest.approx(0.0)
    s_nov = cc.summarize_step(make_step(layout, w), layout, history=1)
    assert np.isnan(s_nov.vw_text_mass[0, 0])  # absent norms -> NaN, not plain

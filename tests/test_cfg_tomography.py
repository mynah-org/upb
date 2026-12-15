"""Pure tests for experiments/prosody/cfg_tomography.py (no torch, no GPU, no worker).

Run on the dev machine: python3 -m pytest -q tests/test_cfg_tomography.py
"""

import math
import random

import pytest

from experiments.prosody import cfg_tomography as ct


def _head(w, b):
    return lambda row: sum(wi * xi for wi, xi in zip(w, row)) + b


# --- teacher_sequence indexing -------------------------------------------------

def test_teacher_sequence_eos_positive_index_is_len_frames():
    frames = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
    bos, pad = ["bos"], ["pad"]
    seq = ct.teacher_sequence(frames, bos, pad, n_post=3)
    assert len(seq) == len(frames) + 1 + 3
    assert seq[0] is bos
    assert seq[1:len(frames)] == frames[:-1]
    # the step consuming the last frame produces the EOS-positive z (training terminal slot)
    assert seq[len(frames)] == frames[-1]
    assert seq[len(frames) + 1:] == [pad, pad, pad]


def test_teacher_sequence_without_post_frames_ends_at_eos_step():
    frames = [(0,), (1,)]
    seq = ct.teacher_sequence(frames, ("bos",), ("pad",), n_post=0)
    assert seq == [("bos",), (0,), (1,)]
    assert seq[len(frames)] == frames[-1]


def test_teacher_sequence_rejects_negative_post():
    with pytest.raises(ValueError):
        ct.teacher_sequence([[1.0]], [0.0], [0.0], n_post=-1)


# --- eos_decompose: affine identity and decoupled paths ------------------------

def test_eos_decompose_affine_identity():
    rng = random.Random(20261215)
    w = [rng.uniform(-2, 2) for _ in range(8)]
    b = rng.uniform(-1, 1)
    head = _head(w, b)
    z_cond = [rng.uniform(-3, 3) for _ in range(8)]
    z_uncond = [rng.uniform(-3, 3) for _ in range(8)]
    for cfg_flow, cfg_eos in ((2.0, 2.0), (1.0, 2.0), (2.0, 1.0), (1.5, 0.5), (1.5, 2.0)):
        e_cond, e_uncond, z_flow, e_flow, e_eos = ct.eos_decompose(z_cond, z_uncond, cfg_flow, cfg_eos, head)
        manual_flow = [u + cfg_flow * (c - u) for c, u in zip(z_cond, z_uncond)]
        manual_eos_z = [u + cfg_eos * (c - u) for c, u in zip(z_cond, z_uncond)]
        assert e_cond == pytest.approx(head(z_cond))
        assert e_uncond == pytest.approx(head(z_uncond))
        assert z_flow == pytest.approx(manual_flow)
        # affine head: blending the rows and blending the logits agree exactly (to rounding)
        assert e_flow == pytest.approx(head(manual_flow))
        assert e_eos == pytest.approx(head(manual_eos_z))
        assert e_eos == pytest.approx(e_uncond + cfg_eos * (e_cond - e_uncond))


def test_eos_decompose_decoupled_paths_differ():
    head = _head([1.0, 0.0], -3.0)
    z_cond, z_uncond = [2.0, 5.0], [0.0, 5.0]          # eos_cond=-1, eos_uncond=-3, delta=2
    # flow guided, eos not: z extrapolates, stopping logit stays at the conditional value
    e_cond, e_uncond, z_flow, e_flow, e_eos = ct.eos_decompose(z_cond, z_uncond, 2.0, 1.0, head)
    assert (e_cond, e_uncond) == (-1.0, -3.0)
    assert z_flow == [4.0, 5.0]
    assert e_flow == 1.0
    assert e_eos == -1.0
    assert e_eos != e_flow
    # eos guided, flow not: z_flow is z_cond itself, stopping logit extrapolates
    e_cond, e_uncond, z_flow, e_flow, e_eos = ct.eos_decompose(z_cond, z_uncond, 1.0, 2.0, head)
    assert z_flow is z_cond
    assert e_flow == -1.0
    assert e_eos == 1.0
    assert e_eos != e_flow
    # neither guided: everything collapses to the conditional row
    e_cond, e_uncond, z_flow, e_flow, e_eos = ct.eos_decompose(z_cond, z_uncond, 1.0, 1.0, head)
    assert z_flow is z_cond and e_flow == e_eos == e_cond == -1.0


def test_eos_decompose_tuple_rows_and_length_mismatch():
    head = _head([1.0, 2.0], 0.5)
    _, _, z_flow, _, _ = ct.eos_decompose((1.0, 1.0), (0.0, 0.0), 2.0, 2.0, head)
    assert z_flow == (2.0, 2.0)
    with pytest.raises(ValueError):
        ct.eos_decompose([1.0, 2.0, 3.0], [0.0, 0.0], 2.0, 2.0, head)


# --- first_crossing ------------------------------------------------------------

def test_first_crossing_semantics():
    assert ct.first_crossing([-5.0, -2.0, -0.5, 3.0], -1.0) == 2
    assert ct.first_crossing([-5.0, -0.5]) == 1                 # default threshold -1.0
    assert ct.first_crossing([-5.0, -2.0], -1.0) is None
    assert ct.first_crossing([], -1.0) is None
    assert ct.first_crossing([-1.0], -1.0) is None               # strict >, as in the pinned loop
    assert ct.first_crossing([-1.0 + 1e-9], -1.0) == 0
    assert ct.first_crossing([math.nan, 0.0], -1.0) == 1


# --- shadow-stop logic ----------------------------------------------------------

def _simulate(trace, eos_countdown=1, shadow_frames=0, thr=-1.0):
    """Independent re-implementation of the pinned loop's keep/break order, plus optional shadow
    logging after the primary stop. Returns (primary_stop, kept_indices, logged_indices)."""
    countdown, kept, logged, primary, shadow_left = -1, [], [], None, None
    for i, v in enumerate(trace):
        logged.append(i)
        if primary is not None:
            shadow_left -= 1
            if shadow_left <= 0:
                break
            continue
        if v > thr and countdown < 0:
            countdown = eos_countdown
        if countdown > 0:
            countdown -= 1
        if countdown == 0:
            primary = i
            if shadow_frames == 0:
                break
            shadow_left = shadow_frames
            continue
        kept.append(i)
    return primary, kept, logged


def test_shadow_stop_primary_unchanged_by_shadow_frames():
    # crossing at 5, then the logit collapses again (the narrow-spike pattern shadow frames must reveal
    # without moving the primary stop or the kept latents)
    trace = [-6.0] * 5 + [-0.5] + [-6.0, -5.0, -4.0, -3.0, -2.0, -1.5, -2.5, -3.5] + [-9.0] * 4
    primary_off, kept_off, logged_off = _simulate(trace, shadow_frames=0)
    primary_on, kept_on, logged_on = _simulate(trace, shadow_frames=8)
    assert primary_off == primary_on == 5
    assert kept_off == kept_on == [0, 1, 2, 3, 4]
    assert logged_off == list(range(6))
    assert logged_on == list(range(14))
    # the pure helper agrees on both the primary-only and the shadow-extended trace
    assert ct.shadow_stop(trace[:6], shadow_frames=8)[:2] == (5, 5)
    assert ct.shadow_stop(trace, shadow_frames=8) == (5, 5, 14)
    assert ct.countdown_stop_frame(trace) == 5
    assert ct.first_crossing(trace) == 5


def test_shadow_stop_countdown_two_and_never_stops():
    trace = [-6.0, -0.5, -6.0, -6.0, -6.0]      # arms at 1, breaks at 2 with countdown=2
    assert ct.countdown_stop_frame(trace, eos_countdown=2) == 2
    assert ct.shadow_stop(trace, eos_countdown=2, shadow_frames=8) == (2, 2, 5)
    assert _simulate(trace, eos_countdown=2, shadow_frames=8)[:2] == (2, [0, 1])
    assert ct.shadow_stop([-6.0, -5.0], shadow_frames=8) == (None, 2, 2)
    with pytest.raises(ValueError):
        ct.shadow_stop(trace, shadow_frames=-1)


# --- rows_for / pass specs -------------------------------------------------------

def test_rows_forcing_logic():
    assert ct.rows_for(1.0, 2.0) == 2
    assert ct.rows_for(2.0, 1.0) == 2
    assert ct.rows_for(2.0, 2.0) == 2
    assert ct.rows_for(1.0, 1.0) == 1
    assert ct.rows_for(1, 1, force_r2=True) == 2
    assert ct.rows_for(1.0, 1.0, force_r2=False) == 1


def test_pass_specs_are_the_five_matched_passes():
    assert ct.parse_passes("TF,C22,C11,C21,C12") == ct.PASS_ORDER
    assert ct.parse_passes(" C12 , TF ") == ("C12", "TF")
    with pytest.raises(ValueError):
        ct.parse_passes("TF,TF")
    with pytest.raises(ValueError):
        ct.parse_passes("XX")
    specs = ct.PASS_SPECS
    assert specs["TF"]["teacher"] is True
    assert (specs["C22"]["cfg_flow"], specs["C22"]["cfg_eos"]) == (2.0, 2.0)
    assert (specs["C11"]["cfg_flow"], specs["C11"]["cfg_eos"]) == (1.0, 1.0)
    assert specs["C11"]["force_r2"] is True
    assert (specs["C21"]["cfg_flow"], specs["C21"]["cfg_eos"]) == (2.0, 1.0)
    assert (specs["C12"]["cfg_flow"], specs["C12"]["cfg_eos"]) == (1.0, 2.0)
    # Stage-2 decoupled arm: opt-in spec, sentinel disjoint from the Stage-1 five.
    assert (specs["C15E2"]["cfg_flow"], specs["C15E2"]["cfg_eos"]) == (1.5, 2.0)
    assert specs["C15E2"]["teacher"] is False and specs["C15E2"]["force_r2"] is False
    assert ct.parse_passes("C15E2") == ("C15E2",)
    assert ct.SENTINEL_TO_PASS[9006.0] == "C15E2"
    assert "C15E2" not in ct.PASS_ORDER
    assert len(set(ct.PASS_SENTINEL_CFG.values())) == 6
    assert all(v not in (1.0, 2.0) for v in ct.PASS_SENTINEL_CFG.values())
    for name, spec in specs.items():
        assert ct.rows_for(spec["cfg_flow"], spec["cfg_eos"], spec["force_r2"]) == 2


def test_load_items_accepts_file_and_inline_list(tmp_path):
    path = tmp_path / "items.json"
    path.write_text('["a", "b"]')
    assert ct.load_items(str(path)) == ["a", "b"]
    assert ct.load_items('["a"]') == ["a"]
    assert ct.load_items('{"items": ["x"]}') == ["x"]
    with pytest.raises(ValueError):
        ct.load_items('["a", 2]')
    with pytest.raises(ValueError):
        ct.load_items('{"nope": []}')

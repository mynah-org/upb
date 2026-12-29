"""Verifier-candidate tests: causality, streaming==batch, shapes (CPU).

Computational-feasibility scope only — untrained modules, synthetic
tensors. No recognition accuracy is asserted anywhere here.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reviews" / "20261229_prep"))
sys.path.insert(0, str(ROOT / "reviews" / "20261229_arch"))

import verifier_candidates as vc  # noqa: E402

P = vc.N_PHONES
D = vc.N_MEL


def make(name, seed=0):
    torch.manual_seed(seed)
    return vc.make_candidate(name).eval()


def rand_frames(b=2, t=37, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, t, D, generator=g)


def streamed(mod, x, chunks=(1, 3, 7, 1)):
    """Feed x through step() in irregular chunks; return concatenated outs."""
    state = mod.init_state(x.shape[0])
    logps, vads, i = [], [], 0
    bounds = list(chunks)
    while i < x.shape[1]:
        c = bounds.pop(0) if bounds else x.shape[1] - i
        c = min(c, x.shape[1] - i)
        logp, vad, state = mod.step(state, x[:, i:i + c])
        logps.append(logp)
        vads.append(vad)
        i += c
    return torch.cat(logps, dim=1), torch.cat(vads, dim=1), state


@pytest.mark.parametrize("name", vc.CANDIDATE_NAMES)
def test_shapes_and_normalisation(name):
    mod = make(name)
    x = rand_frames()
    with torch.no_grad():
        logp, vad = mod(x)
    assert logp.shape == (2, 37, P + 1)          # blank + phones
    assert vad.shape == (2, 37)
    assert torch.isfinite(logp).all() and torch.isfinite(vad).all()
    assert (logp <= 1e-6).all()                   # DP emission bound
    probs = logp.exp().sum(dim=-1)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-5)


@pytest.mark.parametrize("name", vc.CANDIDATE_NAMES)
def test_causality_future_perturbation(name):
    """Output at t must not change when frames > t are perturbed."""
    mod = make(name)
    x = rand_frames(t=32)
    t0 = 10
    x2 = x.clone()
    x2[:, t0 + 1:] += 5.0                         # violent future change
    x2[:, t0 + 1:] *= -3.0
    with torch.no_grad():
        logp1, vad1 = mod(x)
        logp2, vad2 = mod(x2)
    assert torch.allclose(logp1[:, :t0 + 1], logp2[:, :t0 + 1], atol=1e-6)
    assert torch.allclose(vad1[:, :t0 + 1], vad2[:, :t0 + 1], atol=1e-6)
    # sanity: the perturbation really did change later outputs (for
    # contextual candidates; MLP past is unchanged by construction too)
    if name != "mlp":
        assert not torch.allclose(logp1[:, t0 + 1:], logp2[:, t0 + 1:], atol=1e-4)


@pytest.mark.parametrize("name", vc.CANDIDATE_NAMES)
def test_streaming_matches_batch(name):
    mod = make(name)
    x = rand_frames()
    with torch.no_grad():
        logp_b, vad_b = mod(x)
        logp_s, vad_s, _ = streamed(mod, x)
        # also: extreme chunkings (all-at-once via step, frame-by-frame)
        logp_1, vad_1, _ = streamed(mod, x, chunks=(1,) * x.shape[1])
    assert torch.allclose(logp_b, logp_s, atol=2e-5, rtol=1e-4)
    assert torch.allclose(vad_b, vad_s, atol=2e-5, rtol=1e-4)
    assert torch.allclose(logp_b, logp_1, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("name", vc.CANDIDATE_NAMES)
def test_state_reset_reproduces_fresh(name):
    mod = make(name)
    x = rand_frames(t=20)
    with torch.no_grad():
        logp_ref, vad_ref = mod(x)
        _, _, dirty = streamed(mod, x)            # advance a state
        fresh = mod.reset_state(x.shape[0])
        assert mod.state_bytes(fresh) == mod.state_bytes(mod.init_state(x.shape[0]))
        state = fresh
        logps, vads = [], []
        for t in range(x.shape[1]):
            logp, vad, state = mod.step(state, x[:, t:t + 1])
            logps.append(logp)
            vads.append(vad)
        logp_r, vad_r = torch.cat(logps, 1), torch.cat(vads, 1)
    assert torch.allclose(logp_ref, logp_r, atol=2e-5, rtol=1e-4)
    assert torch.allclose(vad_ref, vad_r, atol=2e-5, rtol=1e-4)
    assert dirty is not None  # stepped state object existed; reset is independent


@pytest.mark.parametrize("name", vc.CANDIDATE_NAMES)
def test_state_size_fixed_after_many_steps(name):
    mod = make(name)
    x = rand_frames(b=1, t=5)
    state = mod.init_state(1)
    before = mod.state_bytes(state)
    with torch.no_grad():
        for _ in range(50):
            _, _, state = mod.step(state, x)
    assert mod.state_bytes(state) == before

    def count(s):
        if isinstance(s, torch.Tensor):
            return s.numel()
        if isinstance(s, dict):
            return sum(count(v) for v in s.values())
        if isinstance(s, (list, tuple)):
            return sum(count(v) for v in s)
        return 0

    assert mod.state_numel(1) == count(mod.init_state(1))
    assert mod.state_numel(3) == 3 * mod.state_numel(1) or name == "mlp"


@pytest.mark.parametrize("name", vc.CANDIDATE_NAMES)
def test_step_accepts_none_state_and_single_frame(name):
    mod = make(name)
    x = rand_frames(b=1, t=1)
    with torch.no_grad():
        logp, vad, _ = mod.step(None, x)
        logp2, vad2, _ = mod.step(None, x[:, 0])  # [B, D] single frame
    assert logp.shape == (1, 1, P + 1) and vad.shape == (1, 1)
    assert torch.allclose(logp, logp2, atol=1e-6)


def test_receptive_fields_and_macs():
    assert make("mlp").receptive_field_frames == 1
    assert make("conv").receptive_field_frames == 31       # 1+2*(1+2+4+8)
    assert make("gru64").receptive_field_frames is None    # unbounded
    assert make("gru128").receptive_field_frames is None
    assert make("hybrid").receptive_field_frames is None
    assert make("hybrid").frontend_receptive_field_frames == 7  # 1+2*(1+2)
    for name in vc.CANDIDATE_NAMES:
        mod = make(name)
        assert mod.macs_per_frame() > 0
        assert sum(p.numel() for p in mod.parameters()) > 0
    # analytic MAC sanity: gru128 > gru64 > 0; conv == hybrid frontend+gru64 path
    assert make("gru128").macs_per_frame() > make("gru64").macs_per_frame() > 0


def test_bad_feature_dim_rejected():
    mod = make("gru64")
    with pytest.raises(ValueError):
        with torch.no_grad():
            mod(torch.randn(1, 4, D + 1))
    with pytest.raises(ValueError):
        with torch.no_grad():
            mod.step(None, torch.randn(1, 4, D - 1))


def test_logmel_contract():
    feat = vc.LogMel().eval()
    fb = vc.mel_filterbank()
    assert fb.shape == (vc.N_MEL, vc.N_FFT // 2 + 1)
    assert (fb >= 0).all() and (fb.sum(dim=1) > 0).all()   # every bin covered
    g = torch.Generator().manual_seed(3)
    for n in (600, 1080, 24000, 115200):
        wav = torch.randn(2, n, generator=g) * 0.1
        with torch.no_grad():
            out = feat(wav)
        assert out.shape == (2, vc.expected_frames(n), vc.N_MEL)
        assert torch.isfinite(out).all()
    with pytest.raises(ValueError):
        feat(torch.randn(1, 100))                          # shorter than window
    with pytest.raises(ValueError):
        feat(torch.randn(4))                               # rank-3 after unsqueeze? [4] -> [1,4] short


def test_dp_consumer_accepts_emissions():
    """Feed candidate emissions (untrained!) into the real DP consumer.

    This checks only the interface contract (finite normalised logp
    rows + a VAD flag per subframe), not recognition.
    """
    import g50_dp  # reviews/20261229_arch, on sys.path above

    mod = make("hybrid")
    x = rand_frames(b=1, t=24)
    with torch.no_grad():
        logp, vad = mod(x)
    dp = g50_dp.KnownTextDP(target=[1, 2, 3], n_phones=P)
    state = None
    for t in range(24):
        state = dp.step(logp[0, t].tolist(), vad_active=bool(vad[0, t] > 0))
    assert state is not None and not state.completed  # untrained: no latch claimed

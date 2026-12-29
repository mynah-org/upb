"""Tests for runtime/cpe/neon_cpe/serving_mr2.py (opt-in M-R2 serving wrapper).

Pure-CPU stubs faithfully mirror the serving_bridge loop ops:
input_linear -> transformer(state) -> out_norm -> z_proj -> increment_steps,
guided z, ONE torch.randn(1, ldim) draw per frame, decode(partial(flow_net, z),
noise, n_steps), out_eos(z) countdown, EOS-break latent dropped, denorm,
mimi.decode_from_latent(lat, mstate) + increment_steps. Fake heads consume
no RNG, so post-call torch RNG state equality proves identical draw counts.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.cpe.neon_cpe.serving_mr2 import (  # noqa: E402
    Mr2Config,
    StreamingController,
    generate_batch_with_cpe_mr2,
    generate_with_cpe_mr2,
    preset_config,
    stream_with_cpe_mr2,
)

LDIM, DIM, ZDIM, SPF = 4, 8, 8, 1920


def _det(*shape):
    g = torch.Generator().manual_seed(1234)
    return torch.randn(*shape, generator=g) * 0.05


class ScriptedEOS(nn.Module):
    def __init__(self, script=None, default=-10.0):
        super().__init__()
        self.script = list(script or [])
        self.default = float(default)
        self.calls = 0

    def forward(self, z):
        v = self.script[self.calls] if self.calls < len(self.script) else self.default
        self.calls += 1
        return torch.full((z.shape[0], 1), float(v))


class FakeTransformer(nn.Module):
    def forward(self, inp, state):
        return inp * 0.5 + 0.05


class FakeFlowNet(nn.Module):
    def __init__(self, nan_at=None):
        super().__init__()
        self.nan_at = nan_at
        self.calls = 0

    def forward(self, z, s, t, x):
        c = self.calls
        self.calls += 1
        if self.nan_at is not None and c == self.nan_at:
            return torch.full_like(x, float("nan"))
        return x * 0.25 + z[:, : x.shape[-1]] * 0.05


def fake_lsd_decode(v_t, x0, n_steps=1):
    return v_t(0.0, 1.0, x0)


class FakeHelpers:
    def __init__(self):
        self.increments = []

    @staticmethod
    def decode_fn(flow_type):
        assert flow_type == "lsd"
        return fake_lsd_decode

    @staticmethod
    def init_states(model, batch_size, sequence_length):
        return {"fake": {
            "offset": torch.zeros(batch_size, 1, dtype=torch.long),
            "pad": torch.full((batch_size,), -1, dtype=torch.long),
            "seq": torch.tensor(int(sequence_length)),
        }}

    def increment_steps(self, model, state, increment=1):
        self.increments.append(int(increment))
        state["fake"]["offset"] += int(increment)


class FakeFlowLM(nn.Module):
    def __init__(self, eos_script=None, nan_at=None):
        super().__init__()
        self.flow_type = "lsd"
        self.ldim = LDIM
        self.dim = DIM
        self.bos_emb = nn.Parameter(_det(LDIM))
        self.speaker_proj_weight = nn.Parameter(_det(DIM, LDIM))
        self.bos_before_voice = nn.Parameter(_det(1, 1, DIM))
        self.input_linear = nn.Linear(LDIM, DIM, bias=False)
        with torch.no_grad():
            self.input_linear.weight.copy_(_det(DIM, LDIM))
        self.transformer = FakeTransformer()
        self.out_norm = nn.LayerNorm(DIM)
        self.z_proj = nn.Linear(DIM, ZDIM, bias=False)
        with torch.no_grad():
            self.z_proj.weight.copy_(_det(ZDIM, DIM))
        self.out_eos = ScriptedEOS(eos_script)
        self.flow_net = FakeFlowNet(nan_at=nan_at)
        self.register_buffer("emb_std", torch.ones(LDIM))
        self.register_buffer("emb_mean", torch.zeros(LDIM))


class FakeCPE:
    def __init__(self):
        self.calls = []

    def encode_texts(self, texts, languages=None, **kw):
        self.calls.append((list(texts), languages, dict(kw)))
        n = 3
        emb = (torch.arange(n * DIM).reshape(1, n, DIM) % 7).float() * 0.01
        return emb, torch.tensor([n])


class FakeMimi:
    encoder_frame_rate = 75.0
    frame_rate = 12.5
    sample_rate = 24000

    def __init__(self, levels=None):
        self.levels = levels
        self.calls = []
        self.decoded_frames = 0

    def decode_from_latent(self, lat, mstate):
        k = int(lat.shape[1])
        self.calls.append(k)
        out = torch.zeros(1, 1, k * SPF)
        for j in range(k):
            g = self.decoded_frames + j
            lvl = 0.5 if self.levels is None else float(self.levels[min(g, len(self.levels) - 1)])
            out[0, 0, j * SPF:(j + 1) * SPF] = lvl + float(lat[0, j].float().mean()) * 0.01
        self.decoded_frames += k
        return out


class SeqProgress:
    def __init__(self, caps, fracs=None):
        self.caps = list(caps)
        self.fracs = list(fracs) if fracs is not None else None
        self.i = 0

    def _at(self, seq):
        return seq[min(self.i, len(seq) - 1)] if seq is not None else None

    def r_cap(self, z_cond):
        v = self._at(self.caps)
        self.i += 1
        return v

    def r_frac(self, z_cond):
        return self._at(self.fracs) if self.fracs is not None else None


def make_env(eos_script=None, nan_at=None, levels=None):
    helpers = FakeHelpers()
    # Install pocket_tts stubs so BOTH the bridge (OFF delegation) and the
    # wrapper's default helper resolution use the same fakes.
    pkt = types.ModuleType("pocket_tts")
    models_mod = types.ModuleType("pocket_tts.models")
    fl = types.ModuleType("pocket_tts.models.flow_lm")
    fl.lsd_decode = fl.ot_decode = fl.drifting_decode = fl.pointwise_decode = fake_lsd_decode
    pkt.models = models_mod
    models_mod.flow_lm = fl
    mods_pkg = types.ModuleType("pocket_tts.modules")
    sm = types.ModuleType("pocket_tts.modules.stateful_module")
    sm.init_states = helpers.init_states
    sm.increment_steps = helpers.increment_steps
    sys.modules["pocket_tts"] = pkt
    sys.modules["pocket_tts.models"] = models_mod
    sys.modules["pocket_tts.models.flow_lm"] = fl
    sys.modules["pocket_tts.modules"] = mods_pkg
    sys.modules["pocket_tts.modules.stateful_module"] = sm
    return FakeFlowLM(eos_script=eos_script, nan_at=nan_at), FakeCPE(), FakeMimi(levels), helpers


def voice():
    return torch.full((5, LDIM), 0.1)


def progress_controller(max_frames, sustain=2):
    cfg = preset_config("C", max_frames=max_frames, min_frames=0, progress_sustain=sustain)
    return StreamingController(cfg)


def test_off_parity_vs_bridge_latents_waveform_rng():
    from runtime.cpe.neon_cpe.serving_bridge import generate_with_cpe

    flow_a, cpe_a, mimi_a, _ = make_env()
    ret = generate_with_cpe(flow_a, cpe_a, "hi", voice(), mimi=mimi_a,
                            eos_threshold=100.0, max_frames=8, seed=7)
    rng_a = torch.get_rng_state()

    flow_b, cpe_b, mimi_b, _ = make_env()
    wav, receipt = generate_with_cpe_mr2(
        flow_b, cpe_b, "hi", voice(), mimi=mimi_b, mr2=None,
        eos_threshold=100.0, max_frames=8, seed=7)
    rng_b = torch.get_rng_state()

    assert torch.equal(ret["latents_raw"], receipt["latents_raw"])
    np.testing.assert_array_equal(ret["waveform"], wav)
    assert ret["frames"] == receipt["frames"] == 8
    assert torch.equal(rng_a, rng_b)  # identical RNG draws (count + order)
    assert receipt["mr2_enabled"] is False
    assert receipt["termination_reason"] == "FAILED_BOUNDED"
    assert receipt["trail"] == [] and receipt["controller_state"] is None


def test_on_controller_stop_respects_verdict_and_receipt():
    flow, cpe, mimi, _ = make_env()
    mr2 = Mr2Config(controller=progress_controller(10),
                    progress=SeqProgress([0.0], [1.0]))
    wav, receipt = generate_with_cpe_mr2(
        flow, cpe, "hi", voice(), mimi=mimi, mr2=mr2, max_frames=10, seed=3)
    assert receipt["termination_reason"] == "COMPLETE_PROGRESS"
    assert receipt["termination_source"] == "controller"
    assert receipt["completeness"] == "complete"
    assert receipt["controller_frame"] == 1 and receipt["stop_frame"] == 1
    assert receipt["frames"] == 2 and len(wav) == 2 * SPF
    assert [t["frame"] for t in receipt["trail"]] == [0, 1]
    assert all(t["r_cap"] == 0.0 and t["r_frac"] == 1.0 for t in receipt["trail"])
    assert receipt["preset"] == "C" and receipt["resources_released"] is True
    assert set(receipt["overhead_ms"]) >= {"heads", "rms_decode", "controller_step"}
    assert mimi.calls == [2]


def test_on_never_complete_matches_off_latents_and_rng():
    flow_a, cpe_a, mimi_a, _ = make_env()
    wav_off, rec_off = generate_with_cpe_mr2(
        flow_a, cpe_a, "hi", voice(), mimi=mimi_a, mr2=None, max_frames=8, seed=5)
    rng_a = torch.get_rng_state()

    flow_b, cpe_b, mimi_b, _ = make_env()
    mr2 = Mr2Config(controller=progress_controller(8), progress=SeqProgress([1.0]))
    wav_on, rec_on = generate_with_cpe_mr2(
        flow_b, cpe_b, "hi", voice(), mimi=mimi_b, mr2=mr2, max_frames=8, seed=5)
    rng_b = torch.get_rng_state()

    assert torch.equal(rec_off["latents_raw"], rec_on["latents_raw"])
    np.testing.assert_array_equal(wav_off, wav_on)  # fake mimi is chunk-invariant
    assert torch.equal(rng_a, rng_b)  # ON heads/step drew no global RNG
    assert rec_on["frames"] == 8 and len(rec_on["trail"]) == 8
    assert rec_on["termination_reason"] == "FAILED_BOUNDED"


def test_flush_emits_trailing_chunk():
    flow, cpe, mimi, _ = make_env(eos_script=[-10.0, -10.0, -10.0, 10.0])
    mr2 = Mr2Config(controller=progress_controller(10), progress=SeqProgress([1.0]))
    wav, receipt = generate_with_cpe_mr2(
        flow, cpe, "hi", voice(), mimi=mimi, mr2=mr2,
        eos_threshold=0.0, eos_countdown=1, max_frames=10, seed=3,
        native_eos_authority=True)  # Neon B1: native break is opt-in when ON
    assert mimi.calls == [2, 1]  # 2-frame sensing chunk + 1-frame flush
    assert receipt["frames"] == 3 and len(wav) == 3 * SPF
    assert receipt["termination_reason"] == "COMPLETE_NATIVE_EOS"
    assert receipt["termination_source"] == "native_eos"
    assert receipt["completeness"] == "native_eos_unverified"
    assert receipt["native_eos_frame"] == 3
    assert [t["frame"] for t in receipt["trail"]] == [0, 1, 2]
    assert len(receipt["eos_trace"]) == 4  # includes the non-kept EOS-break frame


def test_stream_cancellation_cleans_up():
    flow, cpe, mimi, _ = make_env()
    cleanups = []
    receipt_out: dict = {}
    mr2 = Mr2Config(controller=progress_controller(20), progress=SeqProgress([1.0]),
                    on_cleanup=lambda r: cleanups.append(dict(r)))
    gen = stream_with_cpe_mr2(
        flow, cpe, "hi", voice(), mimi=mimi, mr2=mr2, max_frames=20, seed=3,
        receipt_out=receipt_out)
    first = next(gen)
    assert len(first) == 2 * SPF
    gen.close()
    assert receipt_out["termination_reason"] == "CANCELLED"
    assert receipt_out["termination_source"] == "cancelled"
    assert receipt_out["cancelled"] is True
    assert receipt_out["resources_released"] is True
    assert receipt_out["frames"] == 2 and receipt_out["stop_frame"] == 1
    assert len(receipt_out["trail"]) == 2
    assert len(cleanups) == 1
    with pytest.raises(StopIteration):
        next(gen)


def test_interleaved_generators_isolated():
    flow_a, cpe_a, mimi_a, _ = make_env()
    flow_b, cpe_b, mimi_b, _ = make_env()
    out_a, out_b = {}, {}
    gen_a = stream_with_cpe_mr2(flow_a, cpe_a, "a", voice(), mimi=mimi_a, max_frames=4, seed=1,
                                mr2=Mr2Config(controller=progress_controller(4),
                                              progress=SeqProgress([1.0])),
                                receipt_out=out_a)
    gen_b = stream_with_cpe_mr2(flow_b, cpe_b, "b", voice(), mimi=mimi_b, max_frames=10, seed=1,
                                mr2=Mr2Config(controller=progress_controller(10),
                                              progress=SeqProgress([0.0])),
                                receipt_out=out_b)
    next(gen_a)
    next(gen_b)  # B completes at frame 1 after this chunk
    with pytest.raises(StopIteration):
        next(gen_b)
    next(gen_a)
    with pytest.raises(StopIteration):
        next(gen_a)
    assert out_b["frames"] == 2 and out_b["termination_reason"] == "COMPLETE_PROGRESS"
    assert out_a["frames"] == 4 and out_a["termination_reason"] == "FAILED_BOUNDED"
    assert all(t["r_cap"] == 0.0 for t in out_b["trail"])
    assert all(t["r_cap"] == 1.0 for t in out_a["trail"])
    assert mimi_a.calls == [2, 2] and mimi_b.calls == [2]


def test_validation_fail_closed():
    flow, cpe, mimi, _ = make_env()
    mr2 = Mr2Config(controller=progress_controller(10), progress=SeqProgress([1.0]))
    with pytest.raises(ValueError, match="max_frames"):
        generate_with_cpe_mr2(flow, cpe, "hi", voice(), mimi=mimi, mr2=mr2, max_frames=5, seed=1)

    flow2, cpe2, _m2, _ = make_env()
    rms_ctrl = StreamingController(preset_config("B", max_frames=10))
    with pytest.raises(ValueError, match="RMS"):
        generate_with_cpe_mr2(flow2, cpe2, "hi", voice(), mimi=None,
                              mr2=Mr2Config(controller=rms_ctrl), max_frames=10, seed=1)


def test_numerical_frame_not_emitted_and_unstepped_pending():
    flow, cpe, mimi, _ = make_env(nan_at=3)
    mr2 = Mr2Config(controller=progress_controller(10), progress=SeqProgress([1.0]))
    wav, receipt = generate_with_cpe_mr2(
        flow, cpe, "hi", voice(), mimi=mimi, mr2=mr2, max_frames=10, seed=3)
    assert receipt["termination_reason"] == "FAILED_NUMERICAL"
    assert receipt["termination_source"] == "wrapper_numerical_check"
    # Neon B7: unstepped pending tail is discarded, never yielded
    # unverified (previously this test encoded the defective yield).
    assert receipt["frames"] == 2 and len(wav) == 2 * SPF
    assert [t["frame"] for t in receipt["trail"]] == [0, 1]
    assert receipt["unstepped_frames"] == 1
    assert mimi.calls == [2]  # no drain decode of the discarded tail


def test_batch_per_row_fresh_controllers():
    flow, cpe, mimi, _ = make_env()

    def factory(row):
        if row == 0:
            return Mr2Config(controller=progress_controller(10), progress=SeqProgress([0.0]))
        return Mr2Config(controller=progress_controller(4), progress=SeqProgress([1.0]))

    results = generate_batch_with_cpe_mr2(
        flow, cpe,
        [{"ipa": "a", "voice_latents": voice()}, {"ipa": "b", "voice_latents": voice()}],
        mr2_for_row=factory, mimi=mimi, max_frames=10, seed=9)
    assert results[0][1]["frames"] == 2
    assert results[0][1]["termination_reason"] == "COMPLETE_PROGRESS"
    assert results[1][1]["frames"] == 4
    assert results[1][1]["termination_reason"] == "FAILED_BOUNDED"

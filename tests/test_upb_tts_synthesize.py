"""synthesize() integration tests with a fully mocked model (no checkpoint, no pocket_tts install).

The fake flow decoder puts the scripted per-frame RMS into latent dim 0 and the fake
Mimi renders each latent frame as a constant-amplitude segment, so the RMS stream the
controller sees is exactly the scripted one, identically in the streaming chunk decode
and in the final one-shot decode. EOS logits are scripted per frame. These tests pin
the synthesize()-level contract that helper-level controller tests cannot: OFF-path
isolation (no chunk decode, no Mimi stepping), streaming cadence and Mimi
increment_steps, CFG row batching, native-EOS precedence, cancellation/exception
propagation with instance reuse, per-call isolation and seed determinism.

Torch test: run on a worker through cpu.sh (docs/testing.md), never bare on the Mac.
"""
import importlib.util
import pathlib
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location(
    "upb_tts", pathlib.Path(__file__).resolve().parents[1] / "inference" / "upb_tts.py")
tts = importlib.util.module_from_spec(spec); spec.loader.exec_module(tts)

LDIM, DIM, SR = 4, 6, 2400
SPF = 96          # samples per latent frame: round(SR / frame_rate) with frame_rate=25
RATIO = 4         # round(encoder_frame_rate / frame_rate) = round(100/25)
SPEECH, SILENCE = 0.10, 3e-4


class _Cancelled(Exception):
    pass


class FakeWorld:
    """One scripted universe: fake flow_lm + fake mimi + fake pocket_tts modules."""

    def __init__(self, rms_seq, eos_seq, *, unknown=0, raise_at_transformer=None,
                 mimi_fail_at_chunk=None, mimi_inf_at_chunk=None,
                 mimi_truncate_at_chunk=None, final_inf=False):
        self.rms_seq = [float(x) for x in rms_seq]
        self.eos_seq = [float(x) for x in eos_seq]
        self.unknown = unknown
        self.raise_at_transformer = raise_at_transformer
        self.mimi_fail_at_chunk = mimi_fail_at_chunk
        self.mimi_inf_at_chunk = mimi_inf_at_chunk
        self.mimi_truncate_at_chunk = mimi_truncate_at_chunk
        self.final_inf = final_inf
        self.mimi_inc_at_call = []  # mimi increments already applied when each decode call happens
        # counters / call logs
        self.frame_cursor = 0
        self.eos_cursor = 0
        self.transformer_calls = 0
        self.batches_seen = []
        self.increments = []       # (module_tag, increment)
        self.mimi_calls = []       # (n_frames, transformer_calls_at_call, state)
        self.mimi_states = []      # every Mimi state object created (strong refs, identity-classified)
        self.flow_decode_calls = 0

    # --- pocket_tts.modules.stateful_module fakes ---
    def init_states(self, module, rows, capacity):
        return {"_tag": module, "_rows": rows, "_cap": capacity}

    def increment_steps(self, module, state, increment=1):
        tag = "mimi" if isinstance(module, FakeMimi) else "flow"
        self.increments.append((tag, int(increment)))

    # --- fake flow decode (lsd/ot/drifting/pointwise all map here) ---
    def flow_decode(self, flow_net, noise, n_steps):
        self.flow_decode_calls += 1
        flow_net()  # partial already binds z; real decoders call it with their own step arg ignored here
        idx = min(self.frame_cursor, len(self.rms_seq) - 1)
        self.frame_cursor += 1
        latent = torch.zeros(1, LDIM)
        latent[0, 0] = self.rms_seq[idx]
        return latent

    def next_eos(self):
        idx = min(self.eos_cursor, len(self.eos_seq) - 1)
        self.eos_cursor += 1
        return self.eos_seq[idx]

    def reset_cursors(self):
        self.frame_cursor = 0
        self.eos_cursor = 0
        self.transformer_calls = 0


class FakeFlow:
    def __init__(self, world):
        self._w = world
        self.ldim = LDIM
        self.flow_type = "lsd"
        self.bos_emb = torch.zeros(1, 1, DIM)
        self.bos_before_voice = torch.zeros(1, 2, DIM)
        self.speaker_proj_weight = torch.eye(DIM)
        self.emb_std = torch.ones(LDIM)
        self.emb_mean = torch.zeros(LDIM)
        self.z_proj = None

    def input_linear(self, x):
        return x

    def out_norm(self, x):
        return x

    def flow_net(self, z):
        return z

    def transformer(self, inp, state):
        w = self._w
        w.transformer_calls += 1
        w.batches_seen.append(int(inp.shape[0]))
        if w.raise_at_transformer is not None and w.transformer_calls == w.raise_at_transformer:
            raise _Cancelled("caller cancelled mid-generation")
        out = torch.zeros(inp.shape[0], inp.shape[1], DIM)
        out[:, -1, 0] = 1.0
        return out

    def out_eos(self, z):
        return torch.tensor([[self._w.next_eos()]])


class FakeMimi:
    encoder_frame_rate = 100.0
    frame_rate = 25.0
    sample_rate = SR

    def __init__(self, world):
        self._w = world

    def parameters(self):
        return iter([torch.zeros(1)])

    def decode_from_latent(self, lat, state):
        w = self._w
        n_frames = int(lat.shape[1])
        w.mimi_calls.append((n_frames, w.transformer_calls, state))
        w.mimi_inc_at_call.append(sum(1 for tag, _v in w.increments if tag == "mimi"))
        # per-state call number: chunk calls share the streaming state object
        chunk_no = sum(1 for c in w.mimi_calls[:-1] if c[2] is state) + 1
        is_chunk = state is not w.mimi_states[-1] or len(w.mimi_states) == 1 and n_frames == 2
        if is_chunk and w.mimi_fail_at_chunk is not None and chunk_no == w.mimi_fail_at_chunk:
            raise RuntimeError("mimi decode boom")
        audio = torch.zeros(1, 1, n_frames * SPF)
        for f in range(n_frames):
            audio[0, 0, f * SPF:(f + 1) * SPF] = float(lat[0, f, 0])
        if is_chunk and w.mimi_inf_at_chunk is not None and chunk_no == w.mimi_inf_at_chunk:
            audio[0, 0, 0] = float("inf")
        if is_chunk and w.mimi_truncate_at_chunk is not None and chunk_no == w.mimi_truncate_at_chunk:
            return audio[:, :, : int(1.5 * SPF)]
        if not is_chunk and w.final_inf:
            audio[0, 0, 0] = float("inf")
        return audio


class FakeEncoder:
    def __init__(self, world):
        self._w = world
        self.cfg = types.SimpleNamespace(boundary_mode="none")

    def featurize_texts(self, texts, languages):
        return {"lengths": torch.tensor([3]), "stats": {"unknown_symbol": self._w.unknown}}

    def forward(self, pack):
        return torch.zeros(1, 3, DIM)


def install_fake_pocket_tts(world, monkeypatch):
    flow_mod = types.ModuleType("pocket_tts.models.flow_lm")
    for name in ("lsd_decode", "ot_decode", "drifting_decode", "pointwise_decode"):
        setattr(flow_mod, name, world.flow_decode)
    sm_mod = types.ModuleType("pocket_tts.modules.stateful_module")
    sm_mod.init_states = world.init_states
    sm_mod.increment_steps = world.increment_steps
    models_pkg = types.ModuleType("pocket_tts.models"); models_pkg.flow_lm = flow_mod
    modules_pkg = types.ModuleType("pocket_tts.modules"); modules_pkg.stateful_module = sm_mod
    pkg = types.ModuleType("pocket_tts"); pkg.models = models_pkg; pkg.modules = modules_pkg
    for name, mod in [("pocket_tts", pkg), ("pocket_tts.models", models_pkg),
                      ("pocket_tts.models.flow_lm", flow_mod),
                      ("pocket_tts.modules", modules_pkg),
                      ("pocket_tts.modules.stateful_module", sm_mod)]:
        monkeypatch.setitem(sys.modules, name, mod)


def make_tts(world):
    flow = FakeFlow(world)
    mimi = FakeMimi(world)
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(mimi=types.SimpleNamespace(sample_rate=SR)),
        flow_lm=flow, mimi=mimi)
    return tts.UPBTTS(model, FakeEncoder(world), ["it", "en"])


def track_chunk_states(world, monkeypatch):
    """Mark states created for the mimi module type so chunk calls are identifiable."""
    orig_init = world.init_states

    def init_states(module, rows, capacity):
        st = orig_init(module, rows, capacity)
        if isinstance(module, FakeMimi):
            world.mimi_states.append(st)
        return st
    monkeypatch.setattr(world, "init_states", init_states)
    install_fake_pocket_tts(world, monkeypatch)


VOICE = torch.zeros(4, DIM)
IPA = "a b c"


def setup(world, monkeypatch):
    track_chunk_states(world, monkeypatch)
    return make_tts(world)


def test_off_path_never_chunk_decodes_or_steps_mimi(monkeypatch):
    # OFF parity contract: with controller=None the loop must not decode chunks
    # nor advance any Mimi streaming state; only the final one-shot decode runs.
    world = FakeWorld([SPEECH] * 30 + [SILENCE] * 30, [-5.0] * 60)
    t = setup(world, monkeypatch)
    wav, info = t.synthesize(IPA, VOICE, "it", seed=3, max_frames=40)
    assert info["termination_reason"] == "max_frames" and info["frames"] == 40
    assert len(wav) == 40 * SPF
    assert [(c[0], c[1]) for c in world.mimi_calls] == [(40, 40)]
    assert world.mimi_calls[0][2] is world.mimi_states[-1]  # the only Mimi state is the final decode
    assert [inc for inc in world.increments if inc[0] == "mimi"] == []
    assert "ctrl_frames_fed" not in info and info["stopped_by_controller"] is False


def test_on_stops_after_hangover_with_exact_off_prefix(monkeypatch):
    rms = [SPEECH] * 30 + [SILENCE] * 40
    world = FakeWorld(rms, [-5.0] * 80)  # below EOS threshold, above the -10 veto
    t = setup(world, monkeypatch)
    wav_on, info_on = t.synthesize(IPA, VOICE, "it", seed=3, max_frames=70,
                                   controller="rms12v2", return_latents=True)
    assert info_on["termination_reason"] == "controller_silence"
    assert info_on["stopped_by_controller"] is True
    n_on = info_on["frames"]
    assert 30 + 12 <= n_on < 60  # hangover 12 on the fresh (even-pair) cadence
    assert len(wav_on) == n_on * SPF
    # same seed, controller off: kept latents are an exact prefix of the OFF run
    world2 = FakeWorld(rms, [-5.0] * 80)
    t2 = setup(world2, monkeypatch)
    _, info_off = t2.synthesize(IPA, VOICE, "it", seed=3, max_frames=70, return_latents=True)
    assert info_off["frames"] == 70
    for a, b in zip(info_on["kept_latents"], info_off["kept_latents"]):
        assert torch.equal(a, b)
    # streaming: chunk decodes interleave with generation, final decode is last
    chunk_state, final_state = world.mimi_states[0], world.mimi_states[-1]
    chunk_calls = [c for c in world.mimi_calls if c[2] is chunk_state]
    assert chunk_calls and all(c[0] == 2 for c in chunk_calls)
    assert world.mimi_calls[-1][2] is final_state and world.mimi_calls[-1][0] == n_on
    assert chunk_calls[0][1] == 2  # first chunk decoded right after frame 2


def test_streaming_mimi_increment_steps_every_chunk(monkeypatch):
    # Regression for the neon3 blocker: chunked Mimi decode must advance the
    # streaming state (increment_steps on the mimi side) exactly once per chunk.
    world = FakeWorld([SPEECH] * 30 + [SILENCE] * 40, [-5.0] * 80)
    t = setup(world, monkeypatch)
    _, info = t.synthesize(IPA, VOICE, "it", seed=3, max_frames=70, controller="rms12v2")
    mimi_incs = [v for tag, v in world.increments if tag == "mimi"]
    chunk_state = world.mimi_states[0]
    n_chunks = sum(1 for c in world.mimi_calls if c[2] is chunk_state)
    assert mimi_incs == [RATIO * 2] * n_chunks
    assert info["ctrl_seconds_decode"] >= 0.0 and info["ctrl_veto_disabled"] is False


def test_native_eos_wins_over_controller_during_countdown(monkeypatch):
    # EOS crosses the threshold while the silence hangover is already satisfied:
    # suppress_stop during the countdown must keep the controller silent.
    rms = [SPEECH] * 30 + [SILENCE] * 40
    eos = [-5.0] * 40 + [0.0] * 30  # crosses at frame 40; hangover reached at frame 41 (fresh)
    world = FakeWorld(rms, eos)
    t = setup(world, monkeypatch)
    _, info = t.synthesize(IPA, VOICE, "it", seed=3, max_frames=70, eos_countdown=3,
                           controller="rms12v2")
    assert info["termination_reason"] == "native_eos"
    assert info["stopped_by_eos"] is True


def test_cfg_row_batching_and_cfg1_veto_disabled(monkeypatch):
    world = FakeWorld([SPEECH] * 10, [-5.0] * 10)
    t = setup(world, monkeypatch)
    t.synthesize(IPA, VOICE, "it", seed=1, max_frames=6, cfg=2.0)
    assert world.batches_seen and set(world.batches_seen) == {2}
    world2 = FakeWorld([SPEECH] * 30 + [SILENCE] * 30, [-5.0] * 60)
    t2 = setup(world2, monkeypatch)
    _, info = t2.synthesize(IPA, VOICE, "it", seed=1, max_frames=60, cfg=1.0,
                            controller="rms12v2")
    assert set(world2.batches_seen) == {1}
    assert info["ctrl_veto_disabled"] is True


def test_cancellation_propagates_and_instance_stays_usable(monkeypatch):
    world = FakeWorld([SPEECH] * 30, [-5.0] * 30, raise_at_transformer=5)
    t = setup(world, monkeypatch)
    with pytest.raises(_Cancelled):
        t.synthesize(IPA, VOICE, "it", seed=3, max_frames=20)
    world.raise_at_transformer = None
    world.reset_cursors()
    wav, info = t.synthesize(IPA, VOICE, "it", seed=3, max_frames=8)
    assert info["frames"] == 8 and len(wav) == 8 * SPF


def test_mimi_chunk_exception_propagates_and_instance_stays_usable(monkeypatch):
    world = FakeWorld([SPEECH] * 30 + [SILENCE] * 30, [-5.0] * 60, mimi_fail_at_chunk=2)
    t = setup(world, monkeypatch)
    with pytest.raises(RuntimeError, match="mimi decode boom"):
        t.synthesize(IPA, VOICE, "it", seed=3, max_frames=40, controller="rms12v2")
    world.mimi_fail_at_chunk = None
    world.reset_cursors()
    world.mimi_calls.clear()
    _, info = t.synthesize(IPA, VOICE, "it", seed=3, max_frames=40, controller="rms12v2")
    assert info["frames"] == 40 and info["termination_reason"] == "max_frames"


def test_nonfinite_latent_stops_failed_numerical_without_poisoning_frame(monkeypatch):
    rms = [SPEECH] * 20 + [float("inf")] + [SPEECH] * 20
    world = FakeWorld(rms, [-5.0] * 50)
    t = setup(world, monkeypatch)
    wav, info = t.synthesize(IPA, VOICE, "it", seed=3, max_frames=40, controller="rms12v2")
    assert info["termination_reason"] == "failed_numerical"
    assert info["frames"] == 20 and len(wav) == 20 * SPF
    assert info["ctrl_failed"] is True
    assert np.isfinite(wav).all()


def test_nonfinite_chunk_audio_rolls_back_the_chunk(monkeypatch):
    world = FakeWorld([SPEECH] * 40, [-5.0] * 40, mimi_inf_at_chunk=3)
    t = setup(world, monkeypatch)
    wav, info = t.synthesize(IPA, VOICE, "it", seed=3, max_frames=40, controller="rms12v2")
    assert info["termination_reason"] == "failed_numerical"
    assert info["frames"] == 4  # chunks 1-2 kept (4 frames); chunk 3 rolled back
    assert len(wav) == 4 * SPF and np.isfinite(wav).all()


def test_per_call_isolation_and_seed_determinism(monkeypatch):
    rms = [SPEECH] * 30 + [SILENCE] * 40
    world = FakeWorld(rms, [-5.0] * 80)
    t = setup(world, monkeypatch)
    wav1, info1 = t.synthesize(IPA, VOICE, "it", seed=7, max_frames=70, controller="rms12v2")
    world.reset_cursors()
    wav2, info2 = t.synthesize(IPA, VOICE, "it", seed=7, max_frames=70, controller="rms12v2")
    assert np.array_equal(wav1, wav2)
    assert info1["frames"] == info2["frames"]
    assert info2["ctrl_frames_fed"] == info2["frames"]  # fresh controller per call
    # a second instance shares no generation state
    world3 = FakeWorld(rms, [-5.0] * 80)
    t3 = setup(world3, monkeypatch)
    wav3, _ = t3.synthesize(IPA, VOICE, "it", seed=7, max_frames=70, controller="rms12v2")
    assert np.array_equal(wav1, wav3)


def test_rejected_requests_fail_before_rng_is_clobbered(monkeypatch):
    world = FakeWorld([SPEECH] * 10, [-5.0] * 10)
    t = setup(world, monkeypatch)
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    with pytest.raises(ValueError):
        t.synthesize(IPA, VOICE, "it", seed=999, ctrl_hangover=5)  # override, no controller
    with pytest.raises(ValueError):
        t.synthesize(IPA, VOICE, "xx", seed=999)                    # unknown language
    assert torch.equal(torch.rand(3), expected)


def test_immediate_native_eos_yields_empty_audio(monkeypatch):
    world = FakeWorld([SPEECH] * 10, [0.0] * 10)
    t = setup(world, monkeypatch)
    wav, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=10)
    assert info["termination_reason"] == "native_eos" and info["frames"] == 0
    assert len(wav) == 0 and info["duration_s"] == 0.0


def test_unknown_symbols_counted_and_strict_mode_refuses(monkeypatch):
    world = FakeWorld([SPEECH] * 10, [-5.0] * 10, unknown=2)
    t = setup(world, monkeypatch)
    _, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=4)
    assert info["unknown_symbols"] == 2 and "2 of 3 segments" in tts.warnings_of(info, "it")[0]
    world.reset_cursors()
    with pytest.raises(ValueError, match="strict_ipa"):
        t.synthesize(IPA, VOICE, "it", seed=1, max_frames=4, strict_ipa=True)


def test_final_decode_nonfinite_fails_closed_on_and_off(monkeypatch):
    world = FakeWorld([SPEECH] * 10, [-5.0] * 10, final_inf=True)
    t = setup(world, monkeypatch)
    _, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=6, controller="rms12v2")
    assert info["termination_reason"] == "failed_numerical" and info["ctrl_failed"] is True
    world2 = FakeWorld([SPEECH] * 10, [-5.0] * 10, final_inf=True)
    t2 = setup(world2, monkeypatch)
    _, info2 = t2.synthesize(IPA, VOICE, "it", seed=1, max_frames=6)
    assert info2["termination_reason"] == "failed_numerical"  # main() exits 2 on this


def test_partial_chunk_audio_fails_and_rolls_back(monkeypatch):
    world = FakeWorld([SPEECH] * 20, [-5.0] * 20, mimi_truncate_at_chunk=2)
    t = setup(world, monkeypatch)
    wav, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=20, controller="rms12v2")
    assert info["termination_reason"] == "failed_numerical"
    assert info["frames"] == 2 and len(wav) == 2 * SPF


def test_chunk_feed_overflow_rolls_back_atomically(monkeypatch):
    # finite 1e20 latent on frame idx3 (chunk2,_j=1): float32 RMS overflows to
    # inf inside feed_frame; snapshot restore must leave no half-fed state.
    rms = [SPEECH, SPEECH, SPEECH, 1e20] + [SPEECH] * 10
    world = FakeWorld(rms, [-5.0] * 20)
    t = setup(world, monkeypatch)
    wav, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=14, controller="rms12v2")
    assert info["termination_reason"] == "failed_numerical"
    assert info["frames"] == 2 and info["ctrl_frames_fed"] == 2
    assert np.isfinite(wav).all()


def test_increment_steps_runs_after_decode_never_before(monkeypatch):
    # decode call k must observe exactly k-1 prior mimi increments.
    world = FakeWorld([SPEECH] * 30 + [SILENCE] * 40, [-5.0] * 80)
    t = setup(world, monkeypatch)
    t.synthesize(IPA, VOICE, "it", seed=3, max_frames=70, controller="rms12v2")
    chunk_state = world.mimi_states[0]
    seen = [n for n, c in zip(world.mimi_inc_at_call, world.mimi_calls) if c[2] is chunk_state]
    assert seen == list(range(len(seen)))


def test_odd_frame_count_leaves_last_frame_unfed(monkeypatch):
    rms = [SPEECH] * 12
    eos = [-5.0] * 5 + [0.0] * 7  # native stop after 5 kept frames (odd)
    world = FakeWorld(rms, eos)
    t = setup(world, monkeypatch)
    _, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=12, controller="rms12v2")
    assert info["frames"] == 5 and info["ctrl_frames_fed"] == 4


def test_sticky_veto_runs_to_max_frames_under_validated_preset(monkeypatch):
    world = FakeWorld([SPEECH] * 30 + [SILENCE] * 60, [-15.0] * 100)
    t = setup(world, monkeypatch)
    _, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=70, controller="rms12v2")
    assert info["termination_reason"] == "max_frames" and info["frames"] == 70
    assert info["ctrl_veto_blocked"] > 0


def test_veto_cap_override_stops_vetoed_silence(monkeypatch):
    world = FakeWorld([SPEECH] * 30 + [SILENCE] * 60, [-15.0] * 100)
    t = setup(world, monkeypatch)
    _, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=70, controller="rms12v2",
                           ctrl_veto_cap_silence=22)
    assert info["termination_reason"] == "controller_silence"
    assert info["frames"] <= 54  # silence_run cap 22, on the fresh cadence


def test_eos_inf_is_failed_numerical_not_native_eos(monkeypatch):
    world = FakeWorld([SPEECH] * 10, [float("inf")] * 10)
    t = setup(world, monkeypatch)
    _, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=8, controller="rms12v2")
    assert info["termination_reason"] == "failed_numerical" and info["frames"] == 0


def test_invalid_cfg_and_temp_rejected(monkeypatch):
    world = FakeWorld([SPEECH] * 10, [-5.0] * 10)
    t = setup(world, monkeypatch)
    for kw in ({"cfg": float("nan")}, {"cfg": -1.0}, {"temp": -0.1}, {"temp": float("inf")}):
        with pytest.raises(ValueError):
            t.synthesize(IPA, VOICE, "it", seed=1, max_frames=4, **kw)
    # off-calibration cfg with controller: runs, but warns via warnings_of
    _, info = t.synthesize(IPA, VOICE, "it", seed=1, max_frames=4, cfg=1.5, controller="rms12v2")
    assert any("cfg=1.5" in w for w in tts.warnings_of(info, "it"))

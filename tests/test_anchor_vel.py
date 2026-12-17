"""r8 anchor-velocity distillation (Neon Q4): parent velocity matching on replay rows.

Zero-at-identity, full-path gradient attribution (contrast with a_z), row isolation, RNG
non-interference / backward compatibility, the keep_text=False null pass, CLI validation, and
mutation sensitivity (each mutation is monkeypatched in and must break the assertion that guards it).
Torch is required; run on a worker through cpu.sh (never bare pytest on the development machine).
"""
import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1]))
from upbn import objective3 as O  # noqa: E402
from upbn import acquire3 as A3  # noqa: E402

C = D = 4
B, T, L = 3, 5, 2
ROWS = [False, True, True]                                  # row 0 = donor, rows 1-2 = replay (anchor rows)
MASK = [[True] * 5, [True, True, True, False, False], [True, True, True, True, False]]


class _Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, D)

    def forward(self, pack):
        return self.lin(pack["feats"].float())


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D, D)

    def forward(self, x, model_state=None):
        return x + torch.tanh(self.lin(x))


class _FlowNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D + 3 * C, C)                  # conditioning, s, t, x_t

    def forward(self, c, s, t, x):
        return self.lin(torch.cat([c, torch.broadcast_to(s, x.shape), torch.broadcast_to(t, x.shape), x], dim=-1))


class _FlowLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("emb_mean", torch.zeros(C))
        self.register_buffer("emb_std", torch.ones(C))
        self.register_buffer("z_shift", torch.zeros(D))
        self.transformer = _Transformer()
        self.out_norm = nn.LayerNorm(D)
        self.z_proj = nn.Linear(D, D)
        self.out_eos = nn.Linear(D, 1)
        self.flow_net = _FlowNet()


class _Flow(nn.Module):
    def loss(self, v_t, x_0, x_1):
        t = torch.rand((x_1.shape[0], 1), device=x_1.device)
        d = (v_t(t, t, t * x_1 + (1 - t) * x_0) - (x_1 - x_0)).square().mean(-1)
        return d, {"flow_diag": d.mean()}, t


def _assemble_factory(recorder=None):
    def assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice):
        if recorder is not None:
            recorder.append(keep_text.clone())
        txt = text_emb.float().mean(1) * keep_text.float().to(text_emb.device)[:, None]
        return history.float() + fl.z_shift + txt.unsqueeze(1), torch.zeros(history.shape[0], dtype=torch.long)
    return assemble


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"latents": torch.randn(B, T, C, generator=g), "mask": torch.tensor(MASK),
            "pack": {"feats": torch.randn(B, L, 2, generator=g), "lengths": torch.tensor([L] * B)},
            "voice": torch.randn(B, 2, C, generator=g), "voice_frames": torch.ones(B, dtype=torch.long)}


def _world(seed=0, perturb=False):
    """Student, frozen teacher (exact clone taken before any perturbation), encoders, batch."""
    torch.manual_seed(seed)
    student = nn.Module(); student.flow_lm, student.flow = _FlowLM(), _Flow()
    enc = _Enc()
    teacher, t_enc = copy.deepcopy(student), copy.deepcopy(enc)
    for p in list(teacher.parameters()) + list(t_enc.parameters()):
        p.requires_grad_(False)
    if perturb:
        with torch.no_grad():
            student.flow_lm.transformer.lin.weight.add_(0.3)
            student.flow_lm.flow_net.lin.weight.add_(0.2)
            student.flow_lm.flow_net.lin.bias.add_(0.1)
            enc.lin.weight.add_(0.3)
    student.train(); enc.train()
    return student, enc, teacher, t_enc, _batch()


def _anchor(teacher, t_enc, *, z=0.0, eos=0.0, vel=None, null=None):
    a = {"model": teacher, "enc": t_enc, "rows": torch.tensor(ROWS), "z_weight": z, "eos_weight": eos}
    if vel is not None:
        a["vel_weight"] = vel
    if null is not None:
        a["vel_null_prob"] = null
    return a


def _run(student, enc, batch, anchor=None, seed=7, assemble=None, text_dropout=0.3, voice_dropout=0.3, **kw):
    torch.manual_seed(seed)
    return O.native_loss3(student, enc, batch, assemble=assemble or _assemble_factory(), anchor=anchor,
                          text_dropout=text_dropout, voice_dropout=voice_dropout, **kw)


# --- helper-level: identity, rel diagnostic, empty selection -----------------------------------------------------
def test_anchor_vel_term_zero_at_identity_and_zero_grads():
    student, _, teacher, _, batch = _world(perturb=False)
    torch.manual_seed(3)
    z = torch.randn(B, T, D, requires_grad=True)
    tz = z.detach().clone()
    rows = torch.tensor(ROWS)
    n = int((batch["mask"] & rows[:, None]).sum())
    term, rel = O.anchor_vel_term(student, teacher, z, tz, batch["latents"], batch["mask"], rows,
                                  noise=torch.randn(n, C), t=torch.rand(n, 1))
    assert float(term.detach()) < 1e-6 and float(rel) == 0.0
    term.backward()
    assert z.grad is not None and float(z.grad.abs().sum()) == 0.0
    assert all(p.grad is None for p in teacher.parameters())


def test_anchor_vel_term_rel_is_term_over_teacher_mean_square():
    student, _, teacher, _, batch = _world(perturb=True)
    torch.manual_seed(3)
    z, tz = torch.randn(B, T, D), torch.randn(B, T, D)
    rows = torch.tensor(ROWS)
    sel = batch["mask"] & rows[:, None]
    n = int(sel.sum())
    noise, t = torch.randn(n, C), torch.rand(n, 1)
    term, rel = O.anchor_vel_term(student, teacher, z, tz, batch["latents"], batch["mask"], rows, noise=noise, t=t)
    x_t = t * batch["latents"][sel].float() + (1 - t) * noise
    v_t = teacher.flow_lm.flow_net(tz[sel].float(), t, t, x_t)
    assert float(term.detach()) > 0 and rel is not None
    assert float(rel) == pytest.approx(float(term.detach()) / float(v_t.square().mean()))


def test_anchor_vel_term_zero_teacher_velocity_has_no_rel():
    student, _, teacher, _, batch = _world(perturb=True)
    with torch.no_grad():
        teacher.flow_lm.flow_net.lin.weight.zero_(); teacher.flow_lm.flow_net.lin.bias.zero_()
    rows = torch.tensor(ROWS)
    n = int((batch["mask"] & rows[:, None]).sum())
    term, rel = O.anchor_vel_term(student, teacher, torch.randn(B, T, D), torch.randn(B, T, D),
                                  batch["latents"], batch["mask"], rows, noise=torch.randn(n, C), t=torch.rand(n, 1))
    assert float(term.detach()) > 0 and rel is None            # exact-zero denominator: no meaningful ratio


def test_anchor_vel_term_empty_selection_is_zero_without_rel():
    student, _, teacher, _, batch = _world()
    term, rel = O.anchor_vel_term(student, teacher, torch.randn(B, T, D), torch.randn(B, T, D),
                                  batch["latents"], batch["mask"], torch.zeros(B, dtype=torch.bool),
                                  noise=torch.zeros(0, C), t=torch.zeros(0, 1))
    assert float(term.detach()) == 0.0 and rel is None


# --- integration: identity through native_loss3 ------------------------------------------------------------------
def test_anchor_vel_zero_at_identity_through_native_loss():
    student, enc, teacher, t_enc, batch = _world(perturb=False)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0), eos_weight=0.0)
    assert m["anchor_vel"] < 1e-6 and m["anchor_vel_rel"] == 0.0 and m["anchor_vel_ratio"] == 0.0
    assert m["anchor_z"] == 0.0 and m["anchor_eos"] == 0.0     # the conditioned teacher pass really ran


def test_anchor_vel_positive_after_perturbation_and_ratios_consistent():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=2.0), eos_weight=0.1)
    assert m["anchor_vel"] > 0 and m["anchor_vel_rel"] > 0
    assert m["anchor_vel_ratio"] == pytest.approx(m["anchor_vel"] / m["flow"])
    assert m["anchor_vel_weighted_ratio"] == pytest.approx(2.0 * m["anchor_vel_ratio"])


# --- gradient attribution: grads of the anchor term alone (on minus off, identical seeds/copies) ------------------
def _sub(a, b):
    if a is None and b is None:
        return None
    if a is None:
        return -b
    if b is None:
        return a
    return a - b


def _diff_grads(make_anchor):
    outs = {}
    for on in (False, True):
        student, enc, teacher, t_enc, batch = _world(perturb=True)
        loss, _ = _run(student, enc, batch, anchor=make_anchor(teacher, t_enc, on), eos_weight=0.0)
        loss.backward()
        outs[on] = {f"model.{n}": (p.grad.detach().clone() if p.grad is not None else None)
                    for n, p in student.named_parameters()}
        outs[on].update({f"cpe.{n}": (p.grad.detach().clone() if p.grad is not None else None)
                         for n, p in enc.named_parameters()})
    return {k: _sub(outs[True][k], outs[False][k]) for k in outs[True]}


def _assert_vel_attribution(g):
    for name in ("cpe.lin.weight", "model.flow_lm.transformer.lin.weight", "model.flow_lm.out_norm.weight",
                 "model.flow_lm.z_proj.weight", "model.flow_lm.flow_net.lin.weight"):
        v = g[name]
        assert v is not None and float(v.abs().sum()) > 0, name
    v = g["model.flow_lm.out_eos.weight"]
    assert v is None or float(v.abs().sum()) == 0.0, "a_vel must not touch out_eos"


def test_anchor_vel_gradients_cover_the_whole_path_but_not_out_eos():
    g = _diff_grads(lambda teacher, t_enc, on: _anchor(teacher, t_enc, vel=1.0 if on else 0.0))
    _assert_vel_attribution(g)


def test_anchor_z_contrast_has_no_flow_net_gradient():
    g = _diff_grads(lambda teacher, t_enc, on: _anchor(teacher, t_enc, z=1.0 if on else 0.0))
    v = g["model.flow_lm.flow_net.lin.weight"]
    assert v is None or float(v.abs().sum()) == 0.0            # a_z cannot see the flow net (the r8 gap)
    v = g["model.flow_lm.transformer.lin.weight"]
    assert v is not None and float(v.abs().sum()) > 0          # power: the diff really is a_z's gradient


def test_frozen_teacher_gets_no_grads_from_anchor_vel():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    loss, _ = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0))
    loss.backward()
    assert all(p.grad is None for p in list(teacher.parameters()) + list(t_enc.parameters()))


# --- row isolation --------------------------------------------------------------------------------------------------
def test_anchor_terms_ignore_non_anchor_rows_bit_exactly():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    anchor = _anchor(teacher, t_enc, z=1.0, eos=1.0, vel=1.0)
    _, m1 = _run(student, enc, batch, anchor=anchor)
    hit = copy.deepcopy(batch)                                 # perturb the donor row (row 0) only
    hit["latents"] = hit["latents"].clone(); hit["latents"][0] += 10.0
    hit["pack"] = {**hit["pack"], "feats": hit["pack"]["feats"].clone()}
    hit["pack"]["feats"][0] += 10.0
    hit["voice"] = hit["voice"].clone(); hit["voice"][0] += 10.0
    _, m2 = _run(student, enc, hit, anchor=anchor)
    for k in ("anchor_vel", "anchor_z", "anchor_eos"):
        assert m2[k] == m1[k], k                               # bit-identical
    miss = copy.deepcopy(batch)                                # power: perturbing an anchor row does move a_vel
    miss["latents"] = miss["latents"].clone(); miss["latents"][1] += 10.0
    _, m3 = _run(student, enc, miss, anchor=anchor)
    assert m3["anchor_vel"] != m1["anchor_vel"]


# --- RNG non-interference and backward compatibility --------------------------------------------------------------
def _snapshot(student, enc, batch, anchor, seed=11):
    total, m = _run(student, enc, batch, anchor=anchor, seed=seed)
    return float(total.detach()), m, torch.rand(4)


def test_vel_zero_is_bit_identical_to_the_pre_r8_anchor_dict():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    snaps = []
    for anchor in (_anchor(teacher, t_enc, z=0.3, eos=0.2),                    # pre-r8 shape: no vel keys at all
                   _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=0.0),           # explicit off
                   _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=0.0, null=0.0)):
        total, m, post = _snapshot(student, enc, batch, anchor)
        snaps.append((total, m, post))
        assert "anchor_vel" not in m                           # off means the r8 keys are absent, as before r8
    for total, m, post in snaps[1:]:
        assert total == snaps[0][0] and m == snaps[0][1] and torch.equal(post, snaps[0][2])


def test_vel_positive_leaves_native_terms_and_stream_bit_identical():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    t0, m0, p0 = _snapshot(student, enc, batch, _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=0.0))
    t1, m1, p1 = _snapshot(student, enc, batch, _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=1.7))
    for k in ("flow", "eos", "flow_diag", "anchor_z", "anchor_eos"):
        assert m1[k] == m0[k], k                               # native terms untouched by the velocity draws
    assert torch.equal(p1, p0)                                 # student's stream bit-identical
    assert m1["anchor_vel"] > 0
    assert t1 == pytest.approx(t0 + 1.7 * m1["anchor_vel"], rel=1e-6)
    t2, m2, p2 = _snapshot(student, enc, batch, _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=1.7))
    assert m2["anchor_vel"] == m1["anchor_vel"] and torch.equal(p2, p0)   # deterministic draws


# --- vel_null_prob: unconditional velocity pass ----------------------------------------------------------------------
def _assert_null_applied(recorder):
    assert len(recorder) == 4                                  # student cond, teacher cond, student null, teacher null
    assert recorder[0].tolist() == [True, True, True]          # conditioned passes are full-batch, text kept
    assert recorder[1].tolist() == [True, True, True]
    for rec in recorder[2:]:                                   # sliced null passes: only the 2 drawn anchor rows
        assert rec.tolist() == [False, False]


def test_anchor_vel_null_forces_keep_text_off_on_anchor_rows_only():
    recorder = []
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0),
                assemble=_assemble_factory(recorder), text_dropout=0.0)
    _assert_null_applied(recorder)
    assert m["anchor_vel_null"] > 0 and m["anchor_vel_null_rows"] == 2 and m["anchor_vel_null_frac"] == 1.0
    assert m["anchor_vel"] > 0                                 # the conditioned term runs too


def test_anchor_vel_null_is_zero_at_identity():
    student, enc, teacher, t_enc, batch = _world(perturb=False)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0))
    assert m["anchor_vel"] == 0.0 and m["anchor_vel_null"] == 0.0


def test_anchor_vel_null_leaves_conditioned_terms_and_stream_bit_identical():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, m0 = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, z=0.3, eos=0.2, vel=1.3, null=0.0))
    p0 = torch.rand(4)
    _, m1 = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, z=0.3, eos=0.2, vel=1.3, null=1.0))
    p1 = torch.rand(4)
    for k in ("flow", "eos", "anchor_z", "anchor_eos", "anchor_vel"):
        assert m1[k] == m0[k], k                               # conditioned velocity drawn before the null draws
    assert torch.equal(p1, p0)
    assert "anchor_vel_null" not in m0 and m1["anchor_vel_null"] > 0


def test_objective_rejects_bad_vel_keys():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    with pytest.raises(ValueError, match="vel_weight"):
        _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=-1.0))
    with pytest.raises(ValueError, match="vel_null_prob"):
        _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.5))
    with pytest.raises(ValueError, match="vel_null_prob"):
        _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=0.0, null=0.5))   # null needs vel (CLI refuses too)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="vel_weight"):
            _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=bad))
        with pytest.raises(ValueError, match="vel_null_prob"):
            _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=bad))


# --- Neon #8: dropout-active identity, null attribution/isolation, fractional prob, sliced==full --------------------
class _Drop(nn.Module):
    """Dropout wrapper preserving each wrapped module's call signature (forwards *a/**k)."""

    def __init__(self, inner, p=0.5):
        super().__init__()
        self.inner, self.p = inner, p

    def forward(self, *a, **k):
        return torch.nn.functional.dropout(self.inner(*a, **k), self.p, self.training)


def _dropout_world():
    student, enc, teacher, t_enc, batch = _world(perturb=False)
    for model in (student, teacher):
        model.flow_lm.transformer = _Drop(model.flow_lm.transformer)
        model.flow_lm.flow_net = _Drop(model.flow_lm.flow_net)
    enc, t_enc = _Drop(enc), _Drop(t_enc)
    for m in (student, teacher, enc, t_enc):
        m.train()
    return student, enc, teacher, t_enc, batch


def test_dropout_active_identity_is_exact_and_rng_neutral():
    """With dropout in enc/transformer/flow_net (train mode), student==parent must give a_vel==0 exactly:
    enc_rng/body_rng sharing covers enc+backbone, the helper's snapshot guard covers flow_net."""
    student, enc, teacher, t_enc, batch = _dropout_world()
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0))
    assert m["anchor_vel"] == 0.0 and m["anchor_vel_null"] == 0.0
    torch.manual_seed(7)
    _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0))
    post_on = torch.rand(3)
    torch.manual_seed(7)
    _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=0.0))
    assert torch.equal(post_on, torch.rand(3))                         # vel draws never shift the stream


def test_mutation_unguarded_flow_net_calls_break_dropout_identity(monkeypatch):
    """Mutation: anchor_vel_term without the RNG snapshot guard around the flow_net calls."""
    def unguarded(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
        sel = mask & rows[:, None]
        z_s, z_t, x1 = z[sel].float(), tz[sel].float(), normalized[sel].float()
        x_t = t * x1 + (1 - t) * noise
        v_s = model.flow_lm.flow_net(z_s, t, t, x_t)
        with torch.no_grad():
            v_t = t_model.flow_lm.flow_net(z_t, t, t, x_t)
        return (v_s - v_t).square().mean(), None
    monkeypatch.setattr(O, "anchor_vel_term", unguarded)
    student, enc, teacher, t_enc, batch = _dropout_world()
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0))
    with pytest.raises(AssertionError):
        assert m["anchor_vel"] == 0.0                                  # dropout draws desync: must be caught


def test_anchor_vel_null_grad_attribution_text_dropped():
    """a_vel_null (null=1 vs null=0 at vel=1, same seed): no gradient to the encoder (text dropped),
    nonzero to transformer/out_norm/z_proj/flow_net, zero to out_eos."""
    g = _diff_grads(lambda teacher, t_enc, on: _anchor(teacher, t_enc, vel=1.0, null=1.0 if on else 0.0))
    v = g["cpe.lin.weight"]
    assert v is None or float(v.abs().sum()) == 0.0
    for name in ("model.flow_lm.transformer.lin.weight", "model.flow_lm.out_norm.weight",
                 "model.flow_lm.z_proj.weight", "model.flow_lm.flow_net.lin.weight"):
        v = g[name]
        assert v is not None and float(v.abs().sum()) > 0, name
    v = g["model.flow_lm.out_eos.weight"]
    assert v is None or float(v.abs().sum()) == 0.0


def test_anchor_vel_null_isolation_and_differs_from_conditioned():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    anchor = _anchor(teacher, t_enc, vel=1.0, null=1.0)
    _, m1 = _run(student, enc, batch, anchor=anchor, text_dropout=0.0)
    assert m1["anchor_vel_null"] != m1["anchor_vel"]                   # different branch, different value
    hit = copy.deepcopy(batch)                                         # donor row: sliced pass never sees it
    hit["latents"] = hit["latents"].clone(); hit["latents"][0] += 10.0
    hit["pack"] = {**hit["pack"], "feats": hit["pack"]["feats"].clone()}; hit["pack"]["feats"][0] += 10.0
    _, m2 = _run(student, enc, hit, anchor=anchor, text_dropout=0.0)
    assert m2["anchor_vel_null"] == m1["anchor_vel_null"]
    miss = copy.deepcopy(batch)                                        # power: an anchor row moves it
    miss["latents"] = miss["latents"].clone(); miss["latents"][1] += 10.0
    _, m3 = _run(student, enc, miss, anchor=anchor, text_dropout=0.0)
    assert m3["anchor_vel_null"] != m1["anchor_vel_null"]


def test_anchor_vel_null_fractional_prob_keys_and_weight_scaling():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    saw_zero = saw_pos = False
    for seed in range(20):
        t_off, m_off = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=0.0), seed=seed)
        t_on, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=0.5), seed=seed)
        for k in ("anchor_vel_null", "anchor_vel_null_ratio", "anchor_vel_null_weighted_ratio",
                  "anchor_vel_null_rel", "anchor_vel_null_rows", "anchor_vel_null_frac"):
            assert k in m, (seed, k)                                   # consistent keys at any draw
        assert m["anchor_vel"] == m_off["anchor_vel"]                  # conditioned term identical
        assert m["anchor_vel_null_rows"] in (0, 1, 2)
        assert m["anchor_vel_null_frac"] == m["anchor_vel_null_rows"] / 2
        if m["anchor_vel_null_rows"] == 0:
            saw_zero = True
            assert m["anchor_vel_null"] is None and m["anchor_vel_null_ratio"] == 0.0
            assert float(t_on.detach()) == pytest.approx(float(t_off.detach()))
        else:
            saw_pos = True
            assert m["anchor_vel_null"] is not None and m["anchor_vel_null"] >= 0.0
            assert float(t_on.detach()) == pytest.approx(
                float(t_off.detach()) + 1.0 * m["anchor_vel_null_frac"] * m["anchor_vel_null"], rel=1e-6)
    assert saw_zero and saw_pos                                        # both branches exercised deterministically


def test_anchor_vel_null_sliced_term_equals_full_batch_reference(monkeypatch):
    """The sliced null pass must reproduce the full-batch masked reference term bit-exactly (same draws)."""
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    captured = {}
    real = O.anchor_vel_term

    def spy(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
        if z.shape[0] == 2:                                            # the sliced null call (cond call has 3 rows)
            captured.update(noise=noise, t=t)
        return real(model, t_model, z, tz, normalized, mask, rows, noise=noise, t=t)
    monkeypatch.setattr(O, "anchor_vel_term", spy)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0),
                text_dropout=0.0, voice_dropout=0.0)
    assert captured, "sliced null call not observed"
    normalized = batch["latents"]                                      # emb_mean 0 / emb_std 1 in the fake
    keep_null = torch.tensor([True, False, False])
    keep_voice = torch.ones(B, dtype=torch.bool)
    assemble = _assemble_factory()
    text_emb, t_emb = enc(batch["pack"]), t_enc(batch["pack"])
    kx, kp = assemble(student.flow_lm, normalized, text_emb, batch["pack"]["lengths"],
                      batch["voice"], batch["voice_frames"], keep_null, keep_voice)
    kz = O._backbone_z(student.flow_lm, kx, kp, T)
    with torch.no_grad():
        ktx, ktp = assemble(teacher.flow_lm, normalized, t_emb, batch["pack"]["lengths"],
                            batch["voice"], batch["voice_frames"], keep_null, keep_voice)
        ktz = O._backbone_z(teacher.flow_lm, ktx, ktp, T)
    term, _ = real(student, teacher, kz, ktz, normalized, batch["mask"], torch.tensor(ROWS),
                   noise=captured["noise"], t=captured["t"])
    assert float(term.detach()) == m["anchor_vel_null"]


# --- mutations (monkeypatched; each must break the assertion that guards it) -----------------------------------------
def test_mutation_desynchronised_interpolant_breaks_zero_at_identity(monkeypatch):
    """Mutation: the teacher reads a different interpolant point than the student."""
    def desync(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
        sel = mask & rows[:, None]
        z_s, z_t, x1 = z[sel].float(), tz[sel].float(), normalized[sel].float()
        with torch.no_grad():
            v_t = t_model.flow_lm.flow_net(z_t, t, t, t * x1 + (1 - t) * noise.flip(0))
        v_s = model.flow_lm.flow_net(z_s, t, t, t * x1 + (1 - t) * noise)
        return (v_s - v_t).square().mean(), None
    monkeypatch.setattr(O, "anchor_vel_term", desync)
    student, enc, teacher, t_enc, batch = _world(perturb=False)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0))
    with pytest.raises(AssertionError):
        assert m["anchor_vel"] < 1e-6                          # the identity assertion must catch this


def test_mutation_detaching_student_z_breaks_grad_attribution(monkeypatch):
    """Mutation: .detach() on the student's z inside anchor_vel_term."""
    real = O.anchor_vel_term

    def detached(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
        return real(model, t_model, z.detach(), tz, normalized, mask, rows, noise=noise, t=t)
    monkeypatch.setattr(O, "anchor_vel_term", detached)
    g = _diff_grads(lambda teacher, t_enc, on: _anchor(teacher, t_enc, vel=1.0 if on else 0.0))
    with pytest.raises(AssertionError):
        _assert_vel_attribution(g)                             # enc/transformer grads vanish: must be caught


def test_mutation_ignoring_rows_breaks_row_isolation(monkeypatch):
    """Mutation: the selection ignores `rows` (all valid frames anchor)."""
    student, _, teacher, _, batch = _world(perturb=True)
    torch.manual_seed(3)
    z, tz = torch.randn(B, T, D), torch.randn(B, T, D)
    rows = torch.tensor(ROWS)
    n_all = int(batch["mask"].sum())

    real = O.anchor_vel_term

    def mutated(model, t_model, zz, tt, normalized, mask, rr, *, noise, t):
        return real(model, t_model, zz, tt, normalized, mask, torch.ones_like(rr), noise=noise, t=t)
    # control: the real helper (anchor-sized draws) is insensitive to the donor row
    n_anchor = int((batch["mask"] & rows[:, None]).sum())
    c_noise, c_t = torch.randn(n_anchor, C), torch.rand(n_anchor, 1)
    c1, _ = real(student, teacher, z, tz, batch["latents"], batch["mask"], rows, noise=c_noise, t=c_t)
    z2 = z.clone(); z2[0] += 5.0                               # donor-row perturbation
    c2, _ = real(student, teacher, z2, tz, batch["latents"], batch["mask"], rows, noise=c_noise, t=c_t)
    assert float(c2.detach()) == float(c1.detach())
    monkeypatch.setattr(O, "anchor_vel_term", mutated)
    noise, t = torch.randn(n_all, C), torch.rand(n_all, 1)
    term1, _ = mutated(student, teacher, z, tz, batch["latents"], batch["mask"], rows, noise=noise, t=t)
    term2, _ = mutated(student, teacher, z2, tz, batch["latents"], batch["mask"], rows, noise=noise, t=t)
    with pytest.raises(AssertionError):
        assert float(term2.detach()) == float(term1.detach())  # isolation must catch the leak


def _skip_restores_from(monkeypatch, first_skipped):
    real_restore = O.rng_restore
    calls = {"n": 0}

    def skipping(state):
        calls["n"] += 1
        if calls["n"] >= first_skipped:
            return
        return real_restore(state)
    monkeypatch.setattr(O, "rng_restore", skipping)


def test_mutation_drawing_velocity_after_the_restore_shifts_the_stream(monkeypatch):
    """Mutation: velocity draws are not undone (restore calls from the post-draw restore on are skipped:
    1=enc_rng, 2=body_rng, 3=after pre-draw, 4=after post-draw)."""
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, _, expected = _snapshot(student, enc, batch, _anchor(teacher, t_enc, vel=1.0))
    _skip_restores_from(monkeypatch, 4)
    _, _, post = _snapshot(student, enc, batch, _anchor(teacher, t_enc, vel=1.0))
    with pytest.raises(AssertionError):
        assert torch.equal(post, expected)


def test_mutation_removing_the_after_restore_shifts_the_stream(monkeypatch):
    """Mutation: rng_restore(after) removed entirely (every restore from the pre-draw one on is skipped)."""
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, _, expected = _snapshot(student, enc, batch, _anchor(teacher, t_enc, vel=1.0))
    _skip_restores_from(monkeypatch, 3)
    _, _, post = _snapshot(student, enc, batch, _anchor(teacher, t_enc, vel=0.0))
    with pytest.raises(AssertionError):
        assert torch.equal(post, expected)


def test_mutation_not_forcing_keep_text_off_breaks_the_null_pass():
    """Mutation: assemble never drops the text (the keep_text=False forcing is undone inside it)."""
    recorder = []
    base = _assemble_factory()

    def mutated(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice):
        used = torch.ones_like(keep_text)                      # what assemble actually uses under the mutation
        recorder.append(used)
        return base(fl, history, text_emb, lens, voice, vframes, used, keep_voice)
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0), assemble=mutated, text_dropout=0.0)
    with pytest.raises(AssertionError):
        _assert_null_applied(recorder)


# --- CLI --------------------------------------------------------------------------------------------------------------
REQUIRED = ["--parent", "p", "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
            "--donor-dev-manifest", "dd", "--donor-language", "fr", "--replay-manifest", "rp",
            "--replay-dev-manifest", "rd", "--out", "o", "--scope", "joint"]


def _argv(tmp_path, *extra):
    return ["--parent", str(tmp_path / "p" / "x.pt"), "--model-dir", "m", "--pocket-root", "r",
            "--donor-manifest", "d", "--donor-dev-manifest", "dd", "--donor-language", "fr",
            "--replay-manifest", "rp", "--replay-dev-manifest", "rd", "--out", str(tmp_path / "o"),
            "--scope", "joint", "--device", "cpu", *extra]


def test_cli_anchor_vel_defaults_off_and_is_resume_locked():
    a = A3.parse(REQUIRED)
    assert a.anchor_vel_weight == 0.0 and a.anchor_vel_null_prob == 0.0
    assert "anchor_vel_weight" in A3.RESUME_LOCKED and "anchor_vel_null_prob" in A3.RESUME_LOCKED
    assert A3.locked_options(a)["anchor_vel_weight"] == 0.0
    a = A3.parse(REQUIRED + ["--anchor-vel-weight", "1.5", "--anchor-vel-null-prob", "0.25"])
    assert a.anchor_vel_weight == 1.5 and a.anchor_vel_null_prob == 0.25
    assert A3.locked_options(a)["anchor_vel_null_prob"] == 0.25


def test_pre_r8_checkpoint_options_read_the_vel_keys_as_off():
    stored = A3.locked_options(A3.parse(REQUIRED))
    del stored["anchor_vel_weight"], stored["anchor_vel_null_prob"]      # a pre-r8 checkpoint's record
    assert A3.options_diff(stored, A3.parse(REQUIRED)) == {}
    diff = A3.options_diff(stored, A3.parse(REQUIRED + ["--anchor-vel-weight", "0.5"]))
    assert diff["anchor_vel_weight"] == (0.0, 0.5)


def test_cli_refuses_negative_vel_weight(tmp_path):
    with pytest.raises(SystemExit, match="anchor-vel-weight"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight=-0.5"))


def test_cli_refuses_vel_without_replay_rows(tmp_path):
    with pytest.raises(SystemExit, match="replay rows"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--donor-share", "1.0"))
    with pytest.raises(SystemExit, match="donor-share must be in"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--donor-share", "1.5"))


def test_cli_refuses_null_prob_without_vel_or_out_of_range(tmp_path):
    with pytest.raises(SystemExit, match="anchor-vel-null-prob"):
        A3.main(_argv(tmp_path, "--anchor-vel-null-prob", "0.5"))
    with pytest.raises(SystemExit, match="anchor-vel-null-prob"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--anchor-vel-null-prob", "1.5"))
    with pytest.raises(SystemExit, match="anchor-vel-null-prob"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--anchor-vel-null-prob=-0.1"))


def test_cli_refuses_nan_and_inf_vel_weights(tmp_path):
    with pytest.raises(SystemExit, match="anchor-vel"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight=nan"))
    with pytest.raises(SystemExit, match="anchor-vel"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--anchor-vel-null-prob=inf"))

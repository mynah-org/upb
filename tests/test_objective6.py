"""Revision-6 objective terms (audit ledger D12-16): the hinge with a detached twin, the local anchor of the plain
twin to the stage-start model, retention by edited text. CPU torch, the toy world of test_objective3 (lab host)."""
import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parent))
from upbn import objective3 as O  # noqa: E402
from upbn.train import assemble  # noqa: E402
from test_objective3 import world  # noqa: E402


def setup():
    model, enc, batch = world()
    O.fix_flow_weight(model)
    twin_pack = {**batch["pack"], "features": batch["pack"]["features"].roll(1, dims=1)}
    t_model, t_enc = copy.deepcopy(model), copy.deepcopy(enc)
    for p in list(t_model.parameters()) + list(t_enc.parameters()):
        p.requires_grad_(False)
    t_model.train(); t_enc.train()
    return model, enc, batch, twin_pack, {"model": t_model, "enc": t_enc}


def grads(model, enc, loss):
    for p in list(model.parameters()) + list(enc.parameters()):
        p.grad = None
    loss.backward()
    return {n: p.grad.clone() for n, p in list(model.named_parameters()) + [("enc." + k, v) for k, v in enc.named_parameters()] if p.grad is not None}


def test_options_off_draw_and_return_exactly_what_revision5_did():
    """The defaults must not change a number or a random draw: revision-5 arms stay reproducible."""
    model, enc, batch, twin_pack, _ = setup()
    torch.manual_seed(4); a, sa = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, frame_frac=0.5); ra = torch.rand(3)
    torch.manual_seed(4); b, sb = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, frame_frac=0.5,
                                                    detach_twin=False, keep=None); rb = torch.rand(3)
    assert torch.equal(a, b) and sa == sb and torch.equal(ra, rb)
    assert "twin_keep" not in sa and "twin_err_twin" not in sa and "keep_term" not in sa


def test_revision6_options_leave_the_value_and_the_random_stream_unchanged():
    """Detaching changes gradients, not the hinge's value; the teacher pass must not shift the stream after it."""
    model, enc, batch, twin_pack, teacher = setup()
    torch.manual_seed(4); a, _ = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0, voice_dropout=0.5, history_noise=0.3); ra = torch.rand(3)
    torch.manual_seed(4); b, sb = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0, voice_dropout=0.5, history_noise=0.3,
                                                    detach_twin=True, keep=teacher); rb = torch.rand(3)
    assert torch.allclose(a, b, atol=1e-7) and torch.equal(ra, rb)
    assert sb["twin_err_twin"] - sb["twin_err_true"] == pytest.approx(sb["twin_gap"], abs=1e-5)


def test_detached_twin_cannot_be_met_by_changing_the_twin_branch():
    """The defect: the hinge's gradient raised the twin text's error, by any means. Detached, with every row active
    the hinge's gradient is the gradient of the true text's error alone: it does not depend on the twin text at all.
    The revision-5 form does depend on it (the control that this test can see the difference)."""
    model, enc, batch, twin_a, _ = setup()
    twin_b = {**batch["pack"], "features": batch["pack"]["features"].roll(2, dims=1)}
    out = {}
    for name, twin_pack in (("a", twin_a), ("b", twin_b)):
        for detach in (False, True):
            torch.manual_seed(2)
            term, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0, detach_twin=detach)
            assert st["twin_active"] == 1.0
            out[name, detach] = grads(model, enc, term)
    for k in out["a", True]:
        assert torch.allclose(out["a", True][k], out["b", True][k], atol=1e-6), k
    assert any(not torch.allclose(out["a", False][k], out["b", False][k], atol=1e-6) for k in out["a", False])
    assert any(not torch.allclose(out["a", False][k], out["a", True][k], atol=1e-6) for k in out["a", True])


def test_keep_is_zero_at_the_stage_start_and_pulls_the_twin_branch_back():
    model, enc, batch, twin_pack, teacher = setup()
    torch.manual_seed(6)
    _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, history_noise=0.3, frame_frac=0.5, detach_twin=True, keep=teacher)
    assert st["twin_keep"] == 0.0                              # identical student: same draws, same inputs, exactly zero
    with torch.no_grad():
        model.flow_lm.transformer.layers[1].lin.weight.add_(0.05)
    torch.manual_seed(6)
    _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, history_noise=0.3, frame_frac=0.5, detach_twin=True, keep=teacher)
    assert st["twin_keep"] > 0
    g = grads(model, enc, st["keep_term"])
    assert g["flow_lm.transformer.layers.1.lin.weight"].abs().sum() > 0
    assert "flow_lm.flow_net.lin.weight" not in g or g["flow_lm.flow_net.lin.weight"].abs().sum() == 0   # the anchor is on z, not on the flow head
    assert all(p.grad is None for p in teacher["model"].parameters())


def test_keep_acts_only_on_the_selected_valid_frames():
    z = torch.zeros(2, 4, 3); tz = torch.ones(2, 4, 3)
    sel = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    z2 = z.clone(); z2[0, 1:] = 50.0; z2[1] = -9.0             # changes outside the selection: no effect
    assert torch.equal(O.local_anchor(z, tz, sel), O.local_anchor(z2, tz, sel))
    assert float(O.local_anchor(z, tz, sel)) == pytest.approx(1.0)
    assert float(O.local_anchor(z, tz, torch.zeros_like(sel))) == 0.0     # nothing selected: zero, not NaN


def test_retention_is_zero_at_the_stage_start_local_and_teacher_selected():
    model, enc, batch, edit_pack, teacher = setup()
    torch.manual_seed(8)
    term, st = O.retain_terms(model, enc, batch, edit_pack, teacher, assemble=assemble, voice_dropout=0.5, frame_frac=0.25, history_noise=0.3)
    assert float(term) == 0.0 and st["retain_teacher_separation"] > 0 and 0 < st["retain_frames"] < 1
    with torch.no_grad():
        model.flow_lm.transformer.layers[2].lin.weight.add_(0.05)
    torch.manual_seed(8)
    term, st2 = O.retain_terms(model, enc, batch, edit_pack, teacher, assemble=assemble, voice_dropout=0.5, frame_frac=0.25, history_noise=0.3)
    assert float(term) > 0 and st2["retain_frames"] == st["retain_frames"]       # the selection is the teacher's: unchanged by the student
    g = grads(model, enc, term)
    assert g["flow_lm.transformer.layers.2.lin.weight"].abs().sum() > 0
    assert all(p.grad is None for p in teacher["model"].parameters())


def test_retention_refuses_an_edit_that_changes_the_segment_count():
    model, enc, batch, edit_pack, teacher = setup()
    bad = {**edit_pack, "lengths": edit_pack["lengths"] - 1}
    with pytest.raises(ValueError):
        O.retain_terms(model, enc, batch, bad, teacher, assemble=assemble)


@pytest.mark.parametrize("opts,match", [(["--retain-weight", "1"], "go together"), (["--retain-pairs", "z:zˤ"], "go together"),
                                        (["--twin-detach"], "margin pass"), (["--twin-keep-weight", "1"], "margin pass"),
                                        (["--twin-keep-weight", "-1", "--twin-weight", "1"], ">= 0")])
def test_trainer_refuses_inconsistent_revision6_options(tmp_path, opts, match):
    from upbn import acquire3 as A3
    argv = ["--parent", str(tmp_path / "p" / "x.pt"), "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
            "--donor-dev-manifest", "d", "--donor-language", "kab", "--replay-manifest", "r", "--replay-dev-manifest", "r",
            "--out", str(tmp_path / "o"), "--scope", "joint", "--device", "cpu"]
    with pytest.raises(SystemExit, match=match):
        A3.main(argv + opts)

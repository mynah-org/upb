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


def det_setup():
    """Deterministic world (evaluation mode: no dropout draw anywhere), student moved away from the teacher."""
    model, enc, batch, twin_pack, teacher = setup()
    with torch.no_grad():
        model.flow_lm.transformer.layers[1].lin.weight.add_(0.05)
        for p_ in enc.parameters():
            p_.add_(0.01 * torch.randn_like(p_))
    model.eval(); enc.eval(); teacher["model"].eval(); teacher["enc"].eval()
    return model, enc, batch, twin_pack, teacher


def z_of(model, enc, batch, pack):
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    keep = torch.ones(B, dtype=torch.bool)
    x, prefix = assemble(fl, normalized, enc(pack), batch["pack"]["lengths"], batch["voice"], batch["voice_frames"], keep, keep)
    return O._backbone_z(fl, x, prefix, Ta), normalized


def null_lang(pack):
    return {**pack, "lang_ids": torch.zeros_like(pack["lang_ids"])}


def test_options_off_draw_and_return_exactly_what_revision5_did():
    """The defaults must not change a number or a random draw (the bit-for-bit comparison of whole runs against the
    pinned revision 5 is the worker validation of the stage; this is the unit-level part, with every option of the
    pass in use)."""
    model, enc, batch, twin_pack, _ = setup()
    kw = dict(assemble=assemble, margin=0.05, voice_dropout=0.5, frame_frac=0.5, history_noise=0.3)
    torch.manual_seed(4); a, sa = O.contrast_terms3(model, enc, batch, twin_pack, **kw); ra = torch.rand(3)
    torch.manual_seed(4); b, sb = O.contrast_terms3(model, enc, batch, twin_pack, detach_twin=False, keep=None, terms=None, **kw); rb = torch.rand(3)
    assert torch.equal(a, b) and sa == sb and torch.equal(ra, rb)
    assert not {"twin_keep", "twin_err_twin", "keep_term"} & set(sa)
    ga = grads(model, enc, a)
    torch.manual_seed(4); c, _ = O.contrast_terms3(model, enc, batch, twin_pack, **kw)
    gc = grads(model, enc, c)
    assert all(torch.equal(ga[k], gc[k]) for k in ga)


def test_revision6_options_leave_the_value_and_the_random_stream_unchanged():
    """Detaching changes gradients, not the hinge's value; the extra student and teacher passes of the anchor must
    not shift the stream after the call; the metrics stay plain numbers (the term travels in `terms`)."""
    import json
    model, enc, batch, twin_pack, teacher = setup()
    kw = dict(assemble=assemble, margin=10.0, voice_dropout=0.5, history_noise=0.3, frame_frac=0.5)
    torch.manual_seed(4); a, _ = O.contrast_terms3(model, enc, batch, twin_pack, **kw); ra = torch.rand(3)
    terms = {}
    torch.manual_seed(4); b, sb = O.contrast_terms3(model, enc, batch, twin_pack, detach_twin=True, keep=teacher, terms=terms, **kw); rb = torch.rand(3)
    assert torch.allclose(a, b, atol=1e-7) and torch.equal(ra, rb)
    assert sb["twin_err_twin"] - sb["twin_err_true"] == pytest.approx(sb["twin_gap"], abs=1e-5)
    json.dumps(sb)                                              # no tensor in the metrics
    assert set(terms) == {"keep"} and terms["keep"].requires_grad
    with pytest.raises(ValueError):
        O.contrast_terms3(model, enc, batch, twin_pack, keep=teacher, **kw)


def test_detached_twin_cannot_be_met_by_changing_the_twin_branch():
    """The defect: the hinge's gradient raised the twin text's error, by any means. Detached, the gradient is that of
    the true text's error on the selected frames and nothing else — checked against an independent computation, with
    the frame selection of the pilot (a share of the frames). The revision-5 form differs (control)."""
    model, enc, batch, twin_pack, _ = det_setup()
    frac = 0.5
    torch.manual_seed(2)
    new, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0, frame_frac=frac, detach_twin=True)
    assert st["twin_active"] == 1.0
    g_new = grads(model, enc, new)
    z_true, normalized = z_of(model, enc, batch, batch["pack"])
    with torch.no_grad():
        z_twin, _ = z_of(model, enc, batch, twin_pack)
    sel = O.frame_selection(z_true, z_twin, batch["mask"], frac)
    target = normalized[sel].float()
    torch.manual_seed(2); noise = torch.randn_like(target); t = model.flow.sample_t(target)
    e_true = O.flow_diag_frames(model, z_true[sel].float(), target, noise, t)
    B = sel.shape[0]
    rows = torch.arange(B)[:, None].expand_as(sel)[sel]
    per_row = 0.75 * torch.zeros(B, dtype=e_true.dtype).index_add_(0, rows, e_true) / sel.sum(1).clamp_min(1)
    g_ref = grads(model, enc, per_row.mean())
    assert set(g_new) == set(g_ref)
    for k in g_ref:
        assert torch.allclose(g_new[k], g_ref[k], atol=1e-6), k
    torch.manual_seed(2)
    old, _ = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0, frame_frac=frac)
    g_old = grads(model, enc, old)
    assert any(not torch.allclose(g_old[k], g_ref[k], atol=1e-6) for k in g_ref)


def test_keep_anchors_the_twin_text_under_the_null_language_on_the_hinge_frames():
    """Independent computation of the anchor: the student's z for the TWIN text with the NULL language against the
    teacher's for the same, on the frames the hinge selected. Anchoring the true text, the donor language or other
    frames gives another number (each checked)."""
    model, enc, batch, twin_pack, teacher = det_setup()
    frac, terms = 0.5, {}
    torch.manual_seed(6)
    _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, frame_frac=frac, detach_twin=True, keep=teacher, terms=terms)
    with torch.no_grad():
        z_true, _ = z_of(model, enc, batch, batch["pack"]); z_twin, _ = z_of(model, enc, batch, twin_pack)
        sel = O.frame_selection(z_true, z_twin, batch["mask"], frac)
        zs, _ = z_of(model, enc, batch, null_lang(twin_pack)); zt, _ = z_of(teacher["model"], teacher["enc"], batch, null_lang(twin_pack))
        want = O.local_anchor(zs, zt, sel)
        wrong = [O.local_anchor(z_of(model, enc, batch, null_lang(batch["pack"]))[0], z_of(teacher["model"], teacher["enc"], batch, null_lang(batch["pack"]))[0], sel),
                 O.local_anchor(z_twin, z_of(teacher["model"], teacher["enc"], batch, twin_pack)[0], sel),
                 O.local_anchor(zs, zt, batch["mask"] & ~sel)]
    assert float(terms["keep"]) == pytest.approx(float(want), rel=1e-5) and st["twin_keep"] == pytest.approx(float(want), rel=1e-5)
    assert all(abs(float(w) - float(want)) > 1e-6 for w in wrong)
    g = grads(model, enc, terms["keep"])
    assert g["flow_lm.transformer.layers.1.lin.weight"].abs().sum() > 0
    assert any(k.startswith("enc.") and v.abs().sum() > 0 for k, v in g.items())                      # the encoder is trained by it
    assert all(v.abs().sum() == 0 for k, v in g.items() if "flow_net" in k or "out_eos" in k)         # the anchor is on z only
    assert all(p_.grad is None for p_ in list(teacher["model"].parameters()) + list(teacher["enc"].parameters()))


def test_keep_is_exactly_zero_at_the_stage_start_with_every_random_option_on():
    model, enc, batch, twin_pack, teacher = setup()
    terms = {}
    torch.manual_seed(6)
    _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, history_noise=0.3, frame_frac=0.5,
                              detach_twin=True, keep=teacher, terms=terms)
    assert st["twin_keep"] == 0.0                              # identical student: same draws, same inputs


def test_local_anchor_is_scale_free_and_acts_only_on_the_selected_frames():
    z = torch.zeros(2, 4, 3); tz = torch.full((2, 4, 3), 5.0)
    sel = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    z2 = z.clone(); z2[0, 1:] = 50.0; z2[1] = -9.0             # changes outside the selection: no effect
    assert torch.equal(O.local_anchor(z, tz, sel), O.local_anchor(z2, tz, sel))
    assert float(O.local_anchor(z, tz, sel)) == pytest.approx(1.0)        # 25 / 25: divided by the teacher's mean square
    assert float(O.local_anchor(z, 2 * tz, sel)) == pytest.approx(1.0)
    assert float(O.local_anchor(z, tz, torch.zeros_like(sel))) == 0.0     # nothing selected: zero, not NaN


def test_retention_anchors_the_edited_text_on_the_frames_the_teacher_separates():
    """Independent computation: the student's z for the EDITED text against the teacher's, on the frames where the
    TEACHER's z differs most between edited and true text. The true text, or the student's own selection, give
    another number."""
    model, enc, batch, edit_pack, teacher = det_setup()
    frac = 0.25
    term, st = O.retain_terms(model, enc, batch, edit_pack, teacher, assemble=assemble, frame_frac=frac)
    with torch.no_grad():
        tz_edit, _ = z_of(teacher["model"], teacher["enc"], batch, edit_pack); tz_true, _ = z_of(teacher["model"], teacher["enc"], batch, batch["pack"])
        z_edit, _ = z_of(model, enc, batch, edit_pack); z_true, _ = z_of(model, enc, batch, batch["pack"])
        sel_t = O.frame_selection(tz_edit, tz_true, batch["mask"], frac)
        sel_s = O.frame_selection(z_edit, z_true, batch["mask"], frac)
        want = O.local_anchor(z_edit, tz_edit, sel_t)
        wrong = [O.local_anchor(z_true, tz_true, sel_t), O.local_anchor(z_edit, tz_edit, batch["mask"] & ~sel_t)]
    assert float(term) == pytest.approx(float(want), rel=1e-5)
    assert all(abs(float(w) - float(want)) > 1e-6 for w in wrong)
    if not torch.equal(sel_t, sel_s):                          # where the two selections differ, the teacher's is the one used
        assert abs(float(O.local_anchor(z_edit, tz_edit, sel_s)) - float(want)) > 1e-9
    assert 0 < st["retain_frames"] < 1 and st["retain_teacher_separation"] > 0
    g = grads(model, enc, term)
    assert g["flow_lm.transformer.layers.1.lin.weight"].abs().sum() > 0 and any(k.startswith("enc.") and v.abs().sum() > 0 for k, v in g.items())
    assert all(v.abs().sum() == 0 for k, v in g.items() if "flow_net" in k or "out_eos" in k)
    assert all(p_.grad is None for p_ in list(teacher["model"].parameters()) + list(teacher["enc"].parameters()))


def test_retention_is_zero_at_the_stage_start_keeps_the_stream_and_survives_an_empty_selection():
    import json
    import math
    model, enc, batch, edit_pack, teacher = setup()
    kw = dict(assemble=assemble, voice_dropout=0.5, frame_frac=0.25, history_noise=0.3)
    torch.manual_seed(8); term, st = O.retain_terms(model, enc, batch, edit_pack, teacher, **kw); a = torch.rand(3)
    assert float(term.detach()) == 0.0
    torch.manual_seed(8)                                        # the stream after the call is the student's own: replay its draws
    B = batch["latents"].shape[0]
    _ = torch.rand(B); _ = torch.randn_like(batch["latents"]); _ = enc(edit_pack); b = torch.rand(3)
    assert torch.equal(a, b)
    empty = {**batch, "mask": torch.zeros_like(batch["mask"])}
    term, st = O.retain_terms(model, enc, empty, edit_pack, teacher, assemble=assemble, frame_frac=0.25)
    assert float(term.detach()) == 0.0 and not math.isnan(st["retain_teacher_separation"])
    json.dumps(st)
    for extra in ({"frame_frac": 0.0}, {"voice_dropout": 1.0}):
        term, st = O.retain_terms(model, enc, batch, edit_pack, teacher, **{**kw, **extra})
        assert float(term.detach()) == 0.0


def test_retention_refuses_an_edit_that_changes_the_segment_count():
    model, enc, batch, edit_pack, teacher = setup()
    bad = {**edit_pack, "lengths": edit_pack["lengths"] - 1}
    with pytest.raises(ValueError):
        O.retain_terms(model, enc, batch, bad, teacher, assemble=assemble)


def test_resume_is_refused_in_both_directions():
    """Asking for revision-6 terms on a resume, and resuming a checkpoint trained with them (it would silently
    continue with the revision-5 gradient and no anchors)."""
    from types import SimpleNamespace
    from upbn import acquire3 as A3
    off = SimpleNamespace(twin_detach=False, twin_keep_weight=0.0, retain_pairs="", retain_weight=0.0)
    assert A3.revision6_resume_problem({"twin_weight": 1.0}, off) is None                               # a revision-5 checkpoint: fine
    assert A3.revision6_resume_problem({"twin_detach": False, "twin_keep_weight": 0.0, "retain_pairs": "", "retain_weight": 0.0}, off) is None
    for stored in ({"twin_detach": True}, {"twin_keep_weight": 1.0}, {"retain_weight": 0.5, "retain_pairs": "z:zˤ"}):
        assert "cannot be continued" in A3.revision6_resume_problem(stored, off)
    for on in (dict(twin_detach=True), dict(twin_keep_weight=1.0), dict(retain_weight=1.0, retain_pairs="z:zˤ")):
        assert "resume contract" in A3.revision6_resume_problem({}, SimpleNamespace(**{**vars(off), **on}))


def test_pairs_are_validated():
    from upbn import acquire3 as A3
    assert A3.parse_pairs("z:zˤ, s:sˤ", "x") == {"z": "zˤ", "s": "sˤ"}
    for bad in ("z:z", "z", "z:zˤ:q", ":zˤ", "z:zˤ,z:sˤ", " , "):
        with pytest.raises(SystemExit):
            A3.parse_pairs(bad, "x")


@pytest.mark.parametrize("opts,match", [(["--retain-weight", "1"], "go together"), (["--retain-pairs", "z:zˤ"], "go together"),
                                        (["--twin-detach"], "margin pass"), (["--twin-keep-weight", "1"], "margin pass"),
                                        (["--twin-keep-weight", "-1", "--twin-weight", "1"], ">= 0"),
                                        (["--retain-weight", "1", "--retain-pairs", "z:zˤ", "--donor-share", "0"], "donor rows"),
                                        (["--retain-weight", "1", "--retain-pairs", "zˤ:z"], "direction reversed"),
                                        (["--retain-weight", "1", "--retain-pairs", "z:z"], "self-mapping"),
                                        (["--retain-weight", "1", "--retain-pairs", "z:zˤ", "--retain-frame-frac", "1.5"], r"\[0, 1\]"),
                                        (["--twin-detach", "--twin-weight", "1", "--resume", "x.pt"], "resume contract")])
def test_trainer_refuses_inconsistent_revision6_options(tmp_path, opts, match):
    from upbn import acquire3 as A3
    argv = ["--parent", str(tmp_path / "p" / "x.pt"), "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
            "--donor-dev-manifest", "d", "--donor-language", "kab", "--replay-manifest", "r", "--replay-dev-manifest", "r",
            "--out", str(tmp_path / "o"), "--scope", "joint", "--device", "cpu"]
    with pytest.raises(SystemExit, match=match):
        A3.main(argv + opts)

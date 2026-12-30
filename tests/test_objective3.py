"""Revision-3 objective: regression tests for the trainer defects verified on 2026-12-10 (CPU torch, toy backbone,
real encoder; run on a lab host). Each test names the defect it guards."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1]))
from upbn import objective3 as O  # noqa: E402
from upbn.acquire3 import ClipStats, fresh_encoder, module_list, module_params, set_scope, truncate_log  # noqa: E402
from upbn import acquire3 as A3  # noqa: E402
from upbn.encoder import UPBEncoder  # noqa: E402
from upbn.train import assemble, collate  # noqa: E402

C, D = 8, 64
ROWS = [{"ipa": "hɛlˈoʊ wˈɜːld ɡˈʊd", "language": "en"}, {"ipa": "t͡ʃˈaːo bˈɛlla ɲˈɔkki", "language": "it"},
        {"ipa": "ᵑǁʰˈaːla kʼˈuɓa", "language": "xh"}, {"ipa": "bá wò ni ɡ͡bɔ̀", "language": "yo"}]


class Layer(nn.Module):
    def __init__(self):
        super().__init__(); self.lin = nn.Linear(D, D)

    def forward(self, x):
        ctx = x.cumsum(1) / torch.arange(1, x.shape[1] + 1, device=x.device)[None, :, None]   # causal context
        return x + torch.tanh(self.lin(ctx))


class Transformer(nn.Module):
    def __init__(self):
        super().__init__(); self.layers = nn.ModuleList([Layer(), Layer(), Layer()])

    def forward(self, x, model_state=None):
        for layer in self.layers:
            x = layer(x)
        return x


class FlowNet(nn.Module):
    def __init__(self):
        super().__init__(); self.lin = nn.Linear(D + 2 + C, C)

    def forward(self, c, s, t, x):
        return self.lin(torch.cat([c, s, t, x], dim=-1))


class FlowLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("emb_mean", torch.zeros(C)); self.register_buffer("emb_std", torch.ones(C))
        self.bos_emb = nn.Parameter(torch.randn(C) * 0.1)
        self.bos_before_voice = nn.Parameter(torch.randn(1, D) * 0.1)
        self.speaker_proj_weight = nn.Parameter(torch.randn(D, C) * 0.3)
        self.input_linear = nn.Linear(C, D)
        self.transformer, self.out_norm, self.out_eos, self.flow_net = Transformer(), nn.LayerNorm(D), nn.Linear(D, 1), FlowNet()
        self.z_proj = None
        self.conditioner = nn.Module(); self.conditioner.embed = nn.Embedding(4, D)


class Flow(nn.Module):
    """The parts of the real objective that matter here: zero-initialised learned log-variance, private skip generator."""

    def __init__(self):
        super().__init__()
        self.w_s_t = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1))
        for m in self.w_s_t:
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self._skip_rng = torch.Generator().manual_seed(0)
        self.calls = 0
        self.p_equal = 0.75

    def sample_t(self, x):
        return torch.sigmoid(torch.randn_like(x[..., :1]) + 0.4)

    def loss(self, v_t, x_0, x_1):
        self.calls += 1
        t = self.sample_t(x_1)
        d = (v_t(t, t, t * x_1 + (1 - t) * x_0) - (x_1 - x_0)).square().sum(-1)
        metrics = {"flow_diag": d.mean()}
        lv = self.w_s_t(torch.cat([t, t], -1)).squeeze(-1)
        loss = 0.75 * (d * lv.exp() / x_0.shape[-1] - lv)
        if not self.training or float(torch.rand((), generator=self._skip_rng)) < 0.25:
            metrics["flow_distill"] = d.mean() * 0.5
            loss = loss + 0.25 * metrics["flow_distill"] / x_0.shape[-1]
        return loss, metrics, t


def world(arm="hybrid_v3", seed=0):
    torch.manual_seed(seed)
    enc = UPBEncoder.build_for_corpus(arm, ROWS, seed=7, d_model=D, d_enc=32, lang_rank=4)
    with torch.no_grad():
        for p in enc.parameters():
            p.add_(torch.randn_like(p) * 0.05)                 # make every path live (zero initialisations)
    model = nn.Module(); model.flow_lm, model.flow = FlowLM(), Flow()
    items = []
    for i, r in enumerate(ROWS):
        pk = enc.featurize_texts([r["ipa"]], [r["language"]], device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        items.append({"latents": torch.randn(6 + i, C), "voice": torch.randn(3 + i, C),
                      "pack": {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}})
    model.train(); enc.train()
    return model, enc, collate(items, torch.device("cpu"))


# --- loss weight -------------------------------------------------------------------------------------------------
def test_fixed_weight_has_no_parameters_and_keeps_checkpoint_keys():
    model, _, _ = world()
    before = copy.deepcopy(model.state_dict())
    info = O.fix_flow_weight(model)
    assert info["present"] and not info["already_fixed"] and info["reference_logvar"] == 0.0
    assert not [n for n, _ in model.named_parameters() if "w_s_t" in n]      # cannot enter optimiser, clip or EMA
    assert set(model.state_dict()) == set(before)                              # both revisions load each other
    model.load_state_dict(before, strict=True)
    assert O.fix_flow_weight(model)["already_fixed"]


def test_fixed_weight_is_constant_whatever_the_stored_values():
    model, _, _ = world()
    with torch.no_grad():
        model.flow.w_s_t[2].bias.fill_(0.0752)                 # the drifted value found in the 8K parent
    O.fix_flow_weight(model)
    out = model.flow.w_s_t(torch.rand(5, 1), torch.rand(5, 1))
    assert out.shape == (5, 1) and torch.all(out == 0.0)


def test_flow_loss_gets_no_gradient_from_the_weight_and_logs_unweighted_terms():
    model, enc, batch = world()
    with torch.no_grad():
        model.flow.w_s_t[2].bias.fill_(0.0752)                 # a drifted stored weight, as in the revision-2 parents:
    O.fix_flow_weight(model)                                   # without this call the identity below does not hold
    model.eval()                                               # the distillation term is always computed in eval
    loss, m = O.native_loss3(model, enc, batch, assemble=assemble)
    loss.backward()
    assert not list(model.flow.parameters())                   # nothing of the loss weight can take a gradient
    assert all(not b.requires_grad and b.grad is None for b in model.flow.w_s_t.buffers())
    assert float(model.flow.state_dict()["w_s_t.2.bias"]) == pytest.approx(0.0752)   # stored value kept, inert
    assert {"flow", "eos", "flow_diag", "flow_distill", "total"} <= set(m) and m["flow_distill"] is not None
    assert abs(m["total"] - (m["flow"] + 0.1 * m["eos"])) < 1e-6
    assert abs(m["flow"] - (0.75 * m["flow_diag"] + 0.25 * m["flow_distill"])) < 1e-5   # weight exactly 1, offset 0


# --- contrast pass -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ["hybrid_v3", "flat_v2"])
def test_contrast_shares_every_random_draw_between_true_and_twin(arm):
    """Defect: true and twin were encoded with independent language / interaction dropout draws. With the twin text
    equal to the true text every row's gap must be exactly zero, in train mode with all dropouts active."""
    model, enc, batch = world(arm)
    O.fix_flow_weight(model)
    assert enc.training and enc.cfg.lang_dropout > 0
    for seed in range(5):
        torch.manual_seed(seed)
        _, st = O.contrast_terms3(model, enc, batch, batch["pack"], assemble=assemble, margin=0.05, voice_dropout=0.5)
        assert st["twin_gap"] == 0.0 and abs(st["twin"] - 0.05) < 1e-7


def test_unsynchronised_encoding_is_detected_by_the_same_probe():
    """Power of the test above: two independent encoder calls (the old behaviour) do differ."""
    model, enc, batch = world("hybrid_v3")
    torch.manual_seed(0)
    assert not torch.equal(enc(batch["pack"]), enc(batch["pack"]))


def test_contrast_respects_voice_dropout_and_never_calls_the_full_objective():
    """Defects: the contrast pass always kept the voice; the margin went through the self-distillation term."""
    model, enc, batch = world()
    O.fix_flow_weight(model)
    calls = model.flow.calls
    torch.manual_seed(1)
    twin_pack = {**batch["pack"], "features": batch["pack"]["features"].roll(1, dims=1)}
    a, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=1.0)
    assert st["twin_dropped_voice"] == batch["latents"].shape[0] and model.flow.calls == calls
    other = {**batch, "voice": torch.randn_like(batch["voice"])}
    torch.manual_seed(1)
    b, _ = O.contrast_terms3(model, enc, other, twin_pack, assemble=assemble, margin=0.05, voice_dropout=1.0)
    assert torch.equal(a, b)                                   # the voice is really absent from the pass
    torch.manual_seed(1)
    c, st0 = O.contrast_terms3(model, enc, other, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.0)
    assert st0["twin_dropped_voice"] == 0 and not torch.equal(a, c)


def test_contrast_gradient_reaches_encoder_and_flow_head():
    model, enc, batch = world()
    O.fix_flow_weight(model)
    twin_pack = {**batch["pack"], "features": batch["pack"]["features"].roll(1, dims=1)}
    twin, _ = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0)
    twin.backward()
    assert model.flow_lm.flow_net.lin.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())


def test_frame_selection_keeps_the_most_changed_valid_frames():
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    z_true = torch.zeros(2, 5, 3); z_twin = torch.zeros(2, 5, 3)
    z_twin[0, 2] = 5.0; z_twin[0, 4] = 9.0; z_twin[1, 1] = 1.0       # (0, 4) is padding: must never be chosen
    sel = O.frame_selection(z_true, z_twin, mask, 0.25)
    assert sel.tolist() == [[False, False, True, False, False], [False, True, False, False, False]]
    assert torch.equal(O.frame_selection(z_true, z_twin, mask, 0.0), mask)


# --- function-space anchor -----------------------------------------------------------------------------------------
def test_anchor_is_zero_against_an_identical_parent_and_positive_after_a_change():
    """The frozen copy must see the student's dropout draws: identical weights give exactly zero in train mode."""
    model, enc, batch = world()
    O.fix_flow_weight(model)
    t_model, t_enc = copy.deepcopy(model), copy.deepcopy(enc)
    for p in list(t_model.parameters()) + list(t_enc.parameters()):
        p.requires_grad_(False)
    rows = torch.tensor([False, False, True, True])
    anchor = {"model": t_model, "enc": t_enc, "rows": rows, "z_weight": 1.0, "eos_weight": 1.0}
    torch.manual_seed(3)
    _, m = O.native_loss3(model, enc, batch, assemble=assemble, text_dropout=0.3, voice_dropout=0.3, anchor=anchor)
    assert m["anchor_z"] == 0.0 and m["anchor_eos"] == 0.0
    with torch.no_grad():
        model.flow_lm.transformer.layers[1].lin.weight.add_(0.05)
    torch.manual_seed(3)
    loss, m = O.native_loss3(model, enc, batch, assemble=assemble, text_dropout=0.3, voice_dropout=0.3, anchor=anchor)
    assert m["anchor_z"] > 0 and m["anchor_eos"] > 0
    loss.backward()
    assert all(p.grad is None for p in t_model.parameters())


def test_anchor_does_not_shift_the_training_random_stream():
    model, enc, batch = world()
    O.fix_flow_weight(model)
    anchor = {"model": copy.deepcopy(model), "enc": copy.deepcopy(enc), "rows": torch.ones(4, dtype=torch.bool),
              "z_weight": 1.0, "eos_weight": 1.0}
    torch.manual_seed(5); O.native_loss3(model, enc, batch, assemble=assemble, voice_dropout=0.3); a = torch.rand(3)
    model.flow._skip_rng.manual_seed(0)
    torch.manual_seed(5); O.native_loss3(model, enc, batch, assemble=assemble, voice_dropout=0.3, anchor=anchor); b = torch.rand(3)
    assert torch.equal(a, b)


def test_history_noise_touches_inputs_only_and_only_in_training():
    model, enc, batch = world()
    O.fix_flow_weight(model)
    model.eval(); enc.eval()
    torch.manual_seed(2); _, a = O.native_loss3(model, enc, batch, assemble=assemble)
    torch.manual_seed(2); _, b = O.native_loss3(model, enc, batch, assemble=assemble, history_noise=0.5)
    assert a == b
    seen = {}
    original = model.flow.loss

    def spy(v_t, x_0, x_1):
        seen.setdefault("targets", []).append(x_1.detach().clone())
        return original(v_t, x_0, x_1)

    model.flow.loss = spy
    model.train(); enc.eval()                                  # encoder dropout off: the only difference is the noise
    out = []
    for noise in (0.0, 0.5):
        torch.manual_seed(2); model.flow._skip_rng.manual_seed(0)
        out.append(O.native_loss3(model, enc, batch, assemble=assemble, history_noise=noise)[1])
    assert out[0]["total"] != out[1]["total"]                  # same draws elsewhere: the noise alone changes the loss
    fl = model.flow_lm
    clean = ((batch["latents"] - fl.emb_mean) / fl.emb_std)[batch["mask"]].float()
    assert len(seen["targets"]) == 2 and all(torch.equal(t, clean) for t in seen["targets"])   # targets never noised


def _history_spy(fn):
    """assemble wrapped to record the history tensor of every call."""
    seen = []

    def spy(fl, history, *rest):
        seen.append(history.detach().clone())
        return fn(fl, history, *rest)
    return spy, seen


def test_contrast_history_noise_is_one_shared_draw_on_inputs_only_and_only_in_training():
    """Audit ledger NA-I03 (revision 4): the contrast pass always used the clean history. With history noise it must
    give ONE noised history to the true and the twin text, noise the valid frames only, leave the targets clean, do
    nothing in evaluation mode or with the option off, and report the level it really applied. Checked on the tensor
    the backbone receives (independent review 2026-12-10: a loss that merely changes proves nothing, the extra draw
    shifts every later draw)."""
    model, enc, batch = world()
    O.fix_flow_weight(model)
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    mask = batch["mask"]
    assert bool((~mask).any())                                   # the batch has padding frames
    twin_pack = {**batch["pack"], "features": batch["pack"]["features"].roll(1, dims=1)}
    targets = []
    original = O.flow_diag_frames

    def target_spy(m, z_sel, target, noise, t):
        targets.append(target.detach().clone())
        return original(m, z_sel, target, noise, t)

    O.flow_diag_frames = target_spy
    try:
        for frac in (0.0, 0.25):
            for seed in range(3):
                spy, seen = _history_spy(assemble)
                targets.clear()
                torch.manual_seed(seed)
                _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=spy, margin=0.05, voice_dropout=0.5, history_noise=0.5, frame_frac=frac)
                assert len(seen) == 2 and torch.equal(seen[0], seen[1])                         # one draw for both texts
                delta = seen[0] - normalized
                assert bool((delta[~mask] == 0).all())                                             # padding frames untouched
                rms = float(delta[mask].float().square().mean().sqrt())
                assert 0.4 < rms < 0.6 and abs(rms - st["twin_history_rms"]) < 1e-6                # the level applied is the level reported
                assert len(targets) == 2 and torch.equal(targets[0], targets[1])
                assert all(bool((t.unsqueeze(1) == normalized[mask].float().unsqueeze(0)).all(-1).any(1).all()) for t in targets)   # every target row is a clean valid frame
                if frac == 0.0:
                    assert torch.equal(targets[0], normalized[mask].float())
        spy, seen = _history_spy(assemble)                       # option off: the clean history, level 0
        torch.manual_seed(0)
        _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=spy, margin=0.05, voice_dropout=0.5)
        assert torch.equal(seen[0], normalized) and torch.equal(seen[1], normalized) and st["twin_history_rms"] == 0.0
        model.eval()                                             # evaluation mode: never noised
        spy, seen = _history_spy(assemble)
        torch.manual_seed(0)
        _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=spy, margin=0.05, history_noise=0.5)
        assert torch.equal(seen[0], normalized) and torch.equal(seen[1], normalized) and st["twin_history_rms"] == 0.0
    finally:
        O.flow_diag_frames = original
    model.train()
    torch.manual_seed(1)                                         # identical texts: no gap, whatever the noise
    _, st = O.contrast_terms3(model, enc, batch, batch["pack"], assemble=assemble, margin=0.05, voice_dropout=0.5, history_noise=0.5)
    assert st["twin_gap"] == 0.0


def test_contrast_without_history_noise_draws_exactly_what_revision3_drew():
    """Revision 4 must be revision 3 when the option is off. The reference is NOT the function itself (a call compared
    with itself proves nothing, independent review 2026-12-10) but the list of draws revision 3 made, replayed here:
    the voice-dropout decision, the flow noise, the flow time. Encoder dropout off, toy backbone without dropout."""
    model, enc, batch = world()
    O.fix_flow_weight(model)
    enc.eval()
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    target = normalized[batch["mask"]].float()
    twin_pack = {**batch["pack"], "features": batch["pack"]["features"].roll(1, dims=1)}
    for mode in ("train", "eval"):
        getattr(model, mode)()
        torch.manual_seed(5)
        torch.rand(normalized.shape[0]); torch.randn_like(target); model.flow.sample_t(target)      # revision 3's draws, in order
        expected = torch.rand(3)
        for sigma in ((0.0,) if mode == "train" else (0.0, 0.5)):                                 # in evaluation mode the option must draw nothing either
            torch.manual_seed(5)
            O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, history_noise=sigma)
            assert torch.equal(torch.rand(3), expected), (mode, sigma)
    model.train()
    torch.manual_seed(5)
    O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, history_noise=0.5)
    assert not torch.equal(torch.rand(3), expected)              # power: with the option on, in training, the stream does move


def test_resume_across_revisions_is_refused_when_the_margin_history_would_change():
    """Independent review 2026-12-10: revisions 3 and 4 take the same options with another meaning (history noise +
    margin). A revision-3 checkpoint (no marker in its configuration) must not be continued with both on."""
    argv = ["--parent", "p.pt", "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d", "--donor-dev-manifest", "d",
            "--donor-language", "kab", "--replay-manifest", "r", "--replay-dev-manifest", "r", "--out", "o", "--scope", "joint"]
    both = A3.parse(argv + ["--twin-weight", "1.0", "--history-noise", "0.15"])
    rev3, rev4 = {"recipe_revision": 3}, {"recipe_revision": 3, "contrast_history": A3.CONTRAST_HISTORY}
    assert "clean history" in A3.contrast_history_problem(rev3, both) and "clean history" in A3.contrast_history_problem(None, both)
    assert A3.contrast_history_problem(rev4, both) is None
    for harmless in (["--twin-weight", "1.0"], ["--history-noise", "0.15", "--donor-share", "0"], ["--history-noise", "0.15", "--twin-weight", "0"]):
        assert A3.contrast_history_problem(rev3, A3.parse(argv + harmless)) is None, harmless   # same meaning in both revisions


# --- scope and telemetry ---------------------------------------------------------------------------------------------
def test_scopes_isolate_modules_and_never_train_the_loss_weight():
    model, _, _ = world()
    O.fix_flow_weight(model)
    fl = model.flow_lm
    ids = lambda ps: {id(p) for p in ps}  # noqa: E731
    sel = set_scope(model, "selective", [2], module_list("flow_net,out_eos"), [])
    assert ids(sel) == ids(list(fl.transformer.layers[2].parameters()) + list(fl.flow_net.parameters()) + list(fl.out_eos.parameters()))
    joint = set_scope(model, "joint", [], [], module_list("speaker_proj,flow_net"))
    assert id(fl.speaker_proj_weight) not in ids(joint) and not ids(fl.flow_net.parameters()) & ids(joint)
    assert id(fl.conditioner.embed.weight) not in ids(joint) and id(fl.input_linear.weight) in ids(joint)
    assert set_scope(model, "encoder", [], [], []) == []
    with pytest.raises(SystemExit):
        module_list("flow_net,nonsense")


def test_gradient_report_groups_and_clip_statistics():
    assert O.group_of("model.flow_lm.transformer.layers.7.lin.weight") == "layer_07"
    assert O.group_of("model.flow_lm.flow_net.lin.weight") == "flow_net"
    assert O.group_of("model.flow_lm.speaker_proj_weight") == "speaker_proj_weight"
    assert O.group_of("model.flow.w_s_t.6.bias") == "flow_objective" and O.group_of("cpe.additive.weight") == "upb_encoder"
    assert O.group_of("model.flow_lm.bos_emb") == "other_backbone"
    model, enc, batch = world()
    O.fix_flow_weight(model)
    loss, _ = O.native_loss3(model, enc, batch, assemble=assemble)
    loss.backward()
    named = {f"model.{k}": p for k, p in model.named_parameters()} | {f"cpe.{k}": p for k, p in enc.named_parameters()}
    rep = O.grad_report(named)
    assert "flow_objective" not in rep and rep["flow_net"] > 0 and rep["upb_encoder"] > 0 and "layer_00" in rep
    cs = ClipStats(1.0)
    for g in (0.5, 1.5, 2.0, 0.9):
        cs.add("backbone", g)
    r = cs.report()
    assert r["backbone"] == {"steps": 4, "clipped_share": 0.5, "max_norm": 2.0} and cs.report() == {}


def test_per_row_voice_dropout_hits_donor_rows_only_and_keeps_the_random_stream():
    model, enc, batch = world()
    O.fix_flow_weight(model)
    probs = torch.tensor([1.0, 1.0, 0.0, 0.0])                 # donor rows always dropped, replay rows never
    reset = lambda: (model.flow._skip_rng.manual_seed(0), torch.manual_seed(4))  # noqa: E731  (the objective's own generator too)
    reset(); _, m = O.native_loss3(model, enc, batch, assemble=assemble, voice_dropout=0.2, voice_dropout_rows=probs)
    a = torch.rand(3)
    assert m["dropped_voice"] == 2
    reset(); _, m2 = O.native_loss3(model, enc, batch, assemble=assemble, voice_dropout=0.2)
    assert torch.equal(a, torch.rand(3))                       # same number of draws either way
    other = {**batch, "voice": torch.cat([torch.randn_like(batch["voice"][:2]), batch["voice"][2:]])}
    reset(); _, m3 = O.native_loss3(model, enc, other, assemble=assemble, voice_dropout=0.2, voice_dropout_rows=probs)
    assert m3["total"] == m["total"]                           # the dropped rows' voices do not enter


def test_adding_a_language_to_the_student_leaves_the_parent_configuration_loadable():
    # GPU smoke 2026-12-10: the student's add_language mutated the checkpoint configuration, so the anchor teacher
    # was built with one language more than its stored weights
    _, enc, _ = world()
    cfg_json, state = copy.deepcopy(enc.cfg.to_json()), {k: v.clone() for k, v in enc.state_dict().items()}
    n = len(cfg_json["languages"])
    student = fresh_encoder(cfg_json, state)
    student.add_language("zz")
    assert len(cfg_json["languages"]) == n and "zz" not in cfg_json.get("profiles", {})
    teacher = fresh_encoder(cfg_json, state)                    # strict load: fails if the configuration grew
    teacher.add_language("zz")
    assert teacher.lang_film.w.shape == student.lang_film.w.shape


def test_contrast_margin_is_in_objective_units():
    # audit D-10: the margin must be on p_equal * flow_diag (the main loss's flow_diag term at the fixed weight)
    model, enc, batch = world()
    O.fix_flow_weight(model)
    twin = dict(batch["pack"]); twin["features"] = batch["pack"]["features"].roll(1, 0)
    torch.manual_seed(5); _, a = O.contrast_terms3(model, enc, batch, twin, assemble=assemble, margin=0.05)
    assert a["twin_scale"] == 0.75 and a["twin_gap"] == pytest.approx(0.75 * a["twin_gap_diag"], rel=1e-5)
    model.flow.p_equal = 0.5
    torch.manual_seed(5); _, b = O.contrast_terms3(model, enc, batch, twin, assemble=assemble, margin=0.05)
    assert b["twin_gap_diag"] == pytest.approx(a["twin_gap_diag"], rel=1e-5) and b["twin_gap"] == pytest.approx(0.5 * b["twin_gap_diag"], rel=1e-5)


def test_contrast_refuses_a_twin_with_other_segment_counts():
    model, enc, batch = world()
    twin = dict(batch["pack"]); twin["lengths"] = batch["pack"]["lengths"] - 1
    with pytest.raises(ValueError):
        O.contrast_terms3(model, enc, batch, twin, assemble=assemble, margin=0.05)


class _DropLayer(nn.Module):
    def __init__(self, inner):
        super().__init__(); self.inner = inner

    def forward(self, x, *a, **k):
        return torch.nn.functional.dropout(self.inner(x, *a, **k), 0.5, self.training)


def test_backbone_dropout_is_shared_between_twins_and_with_the_anchor_teacher():
    # audit D-10 / item 4: latent desynchronisation if the backbone ever has a stochastic layer
    model, enc, batch = world()
    O.fix_flow_weight(model)
    model.flow_lm.transformer = _DropLayer(model.flow_lm.transformer)
    model.train(); enc.train()
    torch.manual_seed(3)
    _, c = O.contrast_terms3(model, enc, batch, batch["pack"], assemble=assemble, margin=0.05, voice_dropout=0.5)
    assert c["twin_gap"] == 0.0
    teacher, t_enc = copy.deepcopy(model), copy.deepcopy(enc)
    teacher.train(); t_enc.train()
    rows = torch.ones(batch["latents"].shape[0], dtype=torch.bool)
    torch.manual_seed(4)
    _, m = O.native_loss3(model, enc, batch, assemble=assemble, text_dropout=0.3, voice_dropout=0.3, history_noise=0.2,
                          anchor={"model": teacher, "enc": t_enc, "rows": rows, "z_weight": 1.0, "eos_weight": 1.0})
    assert m["anchor_z"] == 0.0 and m["anchor_eos"] == 0.0


def test_fixed_weight_converts_parameters_at_any_depth_and_on_the_module_itself():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(1))
            self.inner = nn.Sequential(nn.Sequential(nn.Linear(2, 2)), nn.Linear(2, 1))

    model, _, _ = world()
    model.flow.w_s_t = Odd()
    keys = set(model.flow.state_dict())
    O.fix_flow_weight(model)
    assert not list(model.flow.parameters()) and set(model.flow.state_dict()) == keys


def test_bos_module_covers_both_bos_tensors_and_absent_ones_are_tolerated():
    fl = nn.Module()
    fl.bos_emb, fl.bos_before_voice = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(3))
    assert {id(p) for p in module_params(fl, "bos")} == {id(fl.bos_emb), id(fl.bos_before_voice)}
    del fl.bos_before_voice
    assert [id(p) for p in module_params(fl, "bos")] == [id(fl.bos_emb)]
    with pytest.raises(SystemExit):
        module_params(nn.Module(), "bos")


def test_clip_statistics_survive_a_checkpoint():
    c = ClipStats(1.0); c.add("backbone", 2.0); c.add("backbone", 0.5)
    d = ClipStats(1.0); d.load(c.state())
    assert d.report() == c.report() == {"backbone": {"steps": 2, "clipped_share": 0.5, "max_norm": 2.0}}


def test_log_lines_beyond_the_resumed_checkpoint_are_set_aside(tmp_path):
    import json
    log = tmp_path / "train_telemetry.jsonl"
    log.write_text("".join(json.dumps({"step": s}) + "\n" for s in (1, 2, 3, 4, 5)))
    assert truncate_log(log, 3) == 2
    assert [json.loads(x)["step"] for x in log.read_text().splitlines()] == [1, 2, 3]
    assert [json.loads(x)["step"] for x in (tmp_path / "train_telemetry.jsonl.after_step_000003").read_text().splitlines()] == [4, 5]
    assert truncate_log(log, 3) == 0 and truncate_log(tmp_path / "absent.jsonl", 3) == 0


def test_fresh_run_refuses_a_non_empty_directory_before_touching_anything(tmp_path):
    out = tmp_path / "train"; out.mkdir(); (out / "train_telemetry.jsonl").write_text("{}\n")
    argv = ["--parent", str(tmp_path / "p" / "x.pt"), "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
            "--donor-dev-manifest", "d", "--donor-language", "kab", "--replay-manifest", "r", "--replay-dev-manifest", "r",
            "--out", str(out), "--scope", "joint", "--device", "cpu"]
    with pytest.raises(SystemExit, match="non-empty"):
        A3.main(argv)
    assert sorted(p.name for p in out.iterdir()) == ["train_telemetry.jsonl"]


def test_anchor_without_replay_rows_is_refused(tmp_path):
    argv = ["--parent", str(tmp_path / "p" / "x.pt"), "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
            "--donor-dev-manifest", "d", "--donor-language", "kab", "--replay-manifest", "r", "--replay-dev-manifest", "r",
            "--out", str(tmp_path / "o"), "--scope", "joint", "--device", "cpu", "--donor-share", "1.0", "--anchor-z-weight", "0.5"]
    with pytest.raises(SystemExit, match="replay rows"):
        A3.main(argv)


def test_resume_validation_compares_the_options_as_given():
    # second smoke of the corrected trainer, 2026-12-10: the stored configuration holds the PARSED twin pairs, the
    # command line the string; comparing the two refused every resume
    argv = ["--parent", "p.pt", "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d", "--donor-dev-manifest", "d",
            "--donor-language", "kab", "--replay-manifest", "r", "--replay-dev-manifest", "r", "--out", "o", "--scope", "joint",
            "--twin-pairs", "q:k,k:q", "--twin-weight", "1.0"]
    a = A3.parse(argv)
    stored = A3.locked_options(a)
    assert stored["twin_pairs"] == "q:k,k:q" and A3.options_diff(stored, a) == {}
    assert A3.options_diff(stored, A3.parse(argv + ["--stop-at", "3", "--resume", "x.pt"])) == {}     # not experiment-defining
    assert A3.options_diff(stored, A3.parse(argv[:-2] + ["--twin-weight", "0.5"])) == {"twin_weight": (1.0, 0.5)}
    assert "options" in A3.options_diff(None, a)


def test_torn_last_log_line_is_set_aside_and_a_torn_middle_line_stops(tmp_path):
    # second review 2026-12-10: a power cut during an append leaves half a line; the restart must not crash on it
    log = tmp_path / "progress.jsonl"
    log.write_text('{"step": 0, "x": 1}\n{"step": 3, "x": 2}\n{"step": 6, "x"')
    assert truncate_log(log, 3) == 1
    assert log.read_text() == '{"step": 0, "x": 1}\n{"step": 3, "x": 2}\n'
    assert (tmp_path / "progress.jsonl.after_step_000003").read_text() == '{"step": 6, "x"\n'
    assert A3.read_jsonl(log) == ([{"step": 0, "x": 1}, {"step": 3, "x": 2}], [])
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"step": 1}\n{"step": 2\n{"step": 3}\n')
    with pytest.raises(SystemExit):
        truncate_log(bad, 3)


# --- revision 5: atomic vocabulary extension (audit ledger OWN-28) ----------------------------------------------------

def _atomic_world():
    torch.manual_seed(0)
    enc = UPBEncoder.build_for_corpus("atomic_fixed", ROWS, seed=7, d_model=D, d_enc=32, lang_rank=4)
    with torch.no_grad():
        for p in enc.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        enc.atomic.weight[0].zero_()
    enc.eval()
    return enc


def test_atomic_extension_keeps_the_parent_function_and_separates_seen_from_held_out():
    """Without the extension every new donor segment is the single <unk> row: a seen segment cannot be told from a
    held-out one and the margin compares <unk> with the plain twin. With it: each given segment gets its own row, copied
    from <unk> (the encoder's output for EVERY text is bit-identical right after the extension), old rows and ids are
    untouched, a segment that was not given stays <unk>, and after training-like changes the rows are independent."""
    enc = _atomic_world()
    seen, held, known = "aqsˤa", "azˤa", ROWS[0]["ipa"]
    lang = ["en"]
    before = {t: enc.encode_texts([t], lang)[0].clone() for t in (seen, held, known)}
    old_weight, old_ids, n_old = enc.atomic.weight.detach().clone(), dict(enc.seg_to_id), len(enc.cfg.atomic_vocab)
    assert "q" not in enc.seg_to_id and "sˤ" not in enc.seg_to_id and "zˤ" not in enc.seg_to_id
    assert enc.featurize_texts([seen], lang)["stats"]["atomic_unknown"] == 2
    added = enc.add_segments(enc.atomic_keys_of([seen]))
    assert added == ["q", "sˤ"] and enc.cfg.atomic_vocab[-2:] == ["q", "sˤ"] and len(enc.cfg.atomic_vocab) == n_old + 2      # "a" was known: not added again
    assert all(enc.seg_to_id[k] == v for k, v in old_ids.items()) and torch.equal(enc.atomic.weight[:old_weight.shape[0]], old_weight)
    assert torch.equal(enc.atomic.weight[enc.seg_to_id["q"]], old_weight[1]) and torch.equal(enc.atomic.weight[enc.seg_to_id["sˤ"]], old_weight[1])   # copies of <unk> (id 1)
    for t in (seen, held, known):
        assert torch.equal(enc.encode_texts([t], lang)[0], before[t]), t                       # function parity at the moment of the extension
    st = enc.featurize_texts([seen, held], lang * 2)["stats"]
    assert st["atomic_unknown"] == 1                                                             # only the held-out zˤ is still <unk>
    assert enc.add_segments(["q", "sˤ"]) == []                                                    # idempotent
    with torch.no_grad():                                                                         # what training does: the rows move apart
        enc.atomic.weight[enc.seg_to_id["q"]] += 1.0
    assert not torch.equal(enc.encode_texts([seen], lang)[0], before[seen])
    assert torch.equal(enc.encode_texts([held], lang)[0], before[held]) and torch.equal(enc.encode_texts([known], lang)[0], before[known])
    # gradient reaches the new rows and not the others' rows through them
    enc.train(); enc.cfg.unk_dropout = 0.0
    enc.zero_grad(); enc.encode_texts([seen], lang)[0].sum().backward()
    g = enc.atomic.weight.grad
    assert float(g[enc.seg_to_id["q"]].abs().sum()) > 0 and float(g[enc.seg_to_id["sˤ"]].abs().sum()) > 0 and float(g[1].abs().sum()) == 0   # <unk> itself untouched by a text without unknowns


def test_atomic_extension_survives_a_checkpoint_and_is_refused_on_other_encoders():
    enc = _atomic_world()
    enc.add_segments(["q", "sˤ"])
    with torch.no_grad():
        enc.atomic.weight[enc.seg_to_id["q"]] += 0.5
    again = fresh_encoder(copy.deepcopy(enc.cfg.to_json()), copy.deepcopy(enc.state_dict()))   # what a checkpoint load does
    again.eval()
    assert again.seg_to_id == enc.seg_to_id and torch.equal(again.atomic.weight, enc.atomic.weight)
    assert torch.equal(again.encode_texts(["aqsˤa"], ["en"])[0], enc.encode_texts(["aqsˤa"], ["en"])[0])
    parent = _atomic_world()                                     # the parent's own configuration is not touched by a student's extension
    assert "q" not in parent.seg_to_id
    for arm in ("flat_v2", "hybrid_v3"):
        other = UPBEncoder.build_for_corpus(arm, ROWS, seed=7, d_model=D, d_enc=32, lang_rank=4)
        with pytest.raises(ValueError):
            other.add_segments(["q"])


def test_atomic_extension_edges_found_by_the_independent_review():
    """Neon review of revision 5: stressed keys, order, duplicates, the padding row in a padded batch, the shuffled arm,
    a configuration shared with the parent, the random stream, a frozen embedding."""
    enc = _atomic_world()
    with pytest.raises(ValueError):
        enc.add_segments(["ˈq"])                                  # a stressed key would stop falling back to its base row
    assert enc.atomic_keys_of(["ˈsˤa qa", "sˤa"]) == ["sˤ", "a", "q"]                # stress stripped, first-seen order, no duplicate
    parent_cfg = enc.cfg.to_json()
    child = fresh_encoder(parent_cfg, copy.deepcopy(enc.state_dict()))
    shared = enc.cfg.atomic_vocab
    torch.manual_seed(11); before = torch.rand(4)
    torch.manual_seed(11)
    assert enc.add_segments(["sˤ", "q", "sˤ", "", "q"]) == ["sˤ", "q"]             # given order kept (not alphabetical), duplicates and empty dropped
    assert torch.equal(torch.rand(4), before)                    # no random number drawn by the extension
    assert enc.cfg.atomic_vocab[-2:] == ["sˤ", "q"] and "q" not in shared and "q" not in child.seg_to_id and "q" not in parent_cfg["atomic_vocab"]   # nobody else's vocabulary edited
    enc.train(); enc.cfg.unk_dropout = 0.0
    pk = enc.featurize_texts(["aqsˤa", "a"], ["en", "en"])        # a padded batch
    assert bool((pk["seg_ids"] == 0).any())
    enc.zero_grad(); enc(pk).sum().backward()
    assert float(enc.atomic.weight.grad[0].abs().sum()) == 0 and float(enc.atomic.weight[0].abs().sum()) == 0     # the padding row stays zero and untrained
    assert enc.atomic.padding_idx == 0                           # the grown table is still a padded embedding (first worker run: without this line the mutation
                                                                 # that drops padding_idx survived, because masked positions get no gradient either way)
    frozen = _atomic_world(); frozen.atomic.weight.requires_grad_(False)
    frozen.add_segments(["q"])
    assert frozen.atomic.weight.requires_grad is False
    shuf = UPBEncoder.build_for_corpus("hybrid_v3_shuffled", ROWS, seed=7, d_model=D, d_enc=32, lang_rank=4)
    with pytest.raises(ValueError):
        shuf.add_segments(["q"])


def test_atomic_extension_is_checked_before_training_and_on_resume():
    """Neon review of revision 5, findings 1 and 2: a resume without the option left the teacher with the parent's
    vocabulary; a resume with it compared the checkpoint with itself."""
    key = lambda k: k                                             # noqa: E731
    P = lambda **k: A3.atomic_extension_problems(k.get("flag", True), k.get("resume", False), k.get("stored"), k.get("vocab", {"a", "q", "sˤ"}), k.get("donor", ["a", "q", "sˤ"]), k.get("excl", {"zˤ"}), key)  # noqa: E731
    assert P() == []
    assert P(vocab={"a", "q"}) != []                              # a donor segment without a row
    assert P(vocab={"a", "q", "sˤ", "zˤ"}) != [] and P(vocab={"a", "q", "sˤ", "zˤː"}) != []     # the held-out segment (or its geminate) has a row
    stored = {"atomic_segments_added": ["q", "sˤ"]}
    assert P(resume=True, stored=stored) == []
    assert P(resume=True, stored=stored, flag=False) != []        # finding 1: the run extended the vocabulary, the resume does not say so
    assert P(resume=True, stored={}, flag=True) != []             # the option on a run that never extended
    assert P(resume=True, stored=stored, donor=["a", "q"]) != []  # finding 2: the recorded rows are not this command's donor segments
    assert P(flag=False, vocab={"a"}, donor=["a", "q"]) == []     # without the option nothing is required (revision 4 behaviour)


# --- D3 guided-EOS supervision (2026-12-28; Neon review fixes) ----------------------------

def _guided_call(model, enc, batch, **kw):
    td = kw.pop("text_dropout", 0.25)
    vd = kw.pop("voice_dropout", 0.25)
    return O.native_loss3(model, enc, batch, assemble=assemble, text_dropout=td, voice_dropout=vd,
                          eos_weight=kw.pop("eos_weight", 0.1), **kw)


def test_guided_off_is_bit_identical_and_unreported():
    """guided_weight=0 must not add a term, a metric, or consume any RNG draw (the anchor-test pattern)."""
    model, enc, batch = world()
    torch.manual_seed(5)
    l0, m0 = _guided_call(model, enc, batch)
    d0 = torch.rand(3)
    torch.manual_seed(5)
    l1, m1 = _guided_call(model, enc, batch, guided_weight=0.0)
    assert abs(l0.item() - l1.item()) == 0.0 and torch.equal(d0, torch.rand(3))
    assert "eos_guided" not in m0 and "eos_guided" not in m1 and "eos_null" not in m1


def test_guided_pass_does_not_shift_the_stream_and_adds_its_term():
    model, enc, batch = world()
    torch.manual_seed(5)
    l0, _ = _guided_call(model, enc, batch)
    d0 = torch.rand(3)
    torch.manual_seed(5)
    l1, m1 = _guided_call(model, enc, batch, guided_weight=0.3)
    assert torch.equal(d0, torch.rand(3)), "the unconditional pass consumed training-stream draws"
    assert "eos_guided" in m1 and m1["eos_guided"] >= 0.0 and m1["eos_null"] >= 0.0
    assert m1["guided_rows"] > 0
    assert abs(l1.item() - (l0.item() + 0.3 * m1["eos_guided"])) < 1e-6


def test_guided_manual_recompute_kills_null_aliasing():
    """At dropout 0 the guided term must equal a hand-built bos-only recomputation.

    Kills the _nz = z (and _nz = const-folded) mutations that the cfg=1 identity
    cannot see: with real branches differing, eos_guided must differ from eos and
    match _eos_loss(z_null + 2*(z_cond - z_null)) recomputed independently."""
    model, enc, batch = world()
    torch.manual_seed(5)
    href_loss, m = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                                guided_weight=1.0, guided_cfg=2.0)
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T, _ = normalized.shape
    torch.manual_seed(5)                   # replicate the training call's first RNG consumer (the encoder)
    text_emb = enc(batch["pack"])
    lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
    ones = torch.ones(B, dtype=torch.bool)
    false = torch.zeros(B, dtype=torch.bool)
    xc, pc = assemble(fl, normalized, text_emb, lens, voice, vframes, ones, ones)
    zc = O._backbone_z(fl, xc, pc, T)
    xn, pn = assemble(fl, normalized, text_emb, lens, voice, vframes, false, false)
    zn = O._backbone_z(fl, xn, pn, T)
    expected, _ = O._eos_loss(fl, zn + 2.0 * (zc - zn), batch["mask"])
    assert abs(m["eos_guided"] - float(expected)) < 1e-6
    assert abs(m["eos_guided"] - m["eos"]) > 1e-4, "branches coincide: the fixture cannot kill aliasing mutations"
    assert abs(m["eos_null"] - float(O._eos_loss(fl, zn, batch["mask"])[0])) < 1e-6


def test_guided_gradient_matches_finite_difference():
    """Finite-difference check on bos_emb[0]: kills _nz detach mutations (the null
    branch contributes to bos_emb only through the guided term's -1 coefficient)."""
    model, enc, batch = world()
    fl = model.flow_lm

    def total_at(delta):
        with torch.no_grad():
            fl.bos_emb[0] += delta
        model.flow._skip_rng = torch.Generator().manual_seed(0)   # private generator: reseed per call
        torch.manual_seed(7)
        loss, _ = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                               eos_weight=0.0, guided_weight=0.5, guided_cfg=2.0)
        with torch.no_grad():
            fl.bos_emb[0] -= delta
        return float(loss)

    model.flow._skip_rng = torch.Generator().manual_seed(0)
    torch.manual_seed(7)
    loss, _ = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                           eos_weight=0.0, guided_weight=0.5, guided_cfg=2.0)
    loss.backward()
    analytic = float(fl.bos_emb.grad[0])
    h = 1e-3
    fd = (total_at(h) - total_at(-h)) / (2 * h)
    assert abs(analytic - fd) < 5e-3 + 0.05 * abs(fd), (analytic, fd)


def test_guided_dropped_rows_are_excluded():
    """text_dropout=1 leaves no fully conditioned row: the guided term must be
    absent (not supervised on textless branches) and the total bit-identical."""
    model, enc, batch = world()
    torch.manual_seed(5)
    l0, m0 = _guided_call(model, enc, batch, text_dropout=1.0)
    d0 = torch.rand(3)
    torch.manual_seed(5)
    l1, m1 = _guided_call(model, enc, batch, text_dropout=1.0, guided_weight=0.5)
    assert abs(l0.item() - l1.item()) == 0.0 and torch.equal(d0, torch.rand(3))
    assert "eos_guided" not in m1


def test_guided_gradient_reaches_head_and_backbone():
    model, enc, batch = world()
    loss, m = _guided_call(model, enc, batch, eos_weight=0.0, guided_weight=0.5)
    loss.backward()
    head = model.flow_lm.out_eos.weight.grad
    assert head is not None and float(head.norm()) > 0.0
    layer = model.flow_lm.transformer.layers[0].lin.weight.grad
    assert layer is not None and float(layer.norm()) > 0.0


def test_guided_invalid_parameters_raise():
    model, enc, batch = world()
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, guided_weight=-0.1)
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, guided_weight=0.5, guided_cfg=0.0)
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, guided_weight=0.5, guided_cfg=float("inf"))
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, eos_weight=-0.1)


# --- C2 progress supervision (2026-12-29; SHOOTOUT_PREREG) --------------------------------

def _labeled_world(labeled=(0, 1, 3)):
    """world() variant whose items carry C2 labels on the given row indices.

    progress_remaining: linear 1 -> 0 over the row's latent frames;
    acoustic_done: 0 everywhere except the last real frame. Rows not in
    `labeled` carry no label fields at all (unaligned-pool exclusion)."""
    model, enc, _ = world()
    items = []
    for i, r in enumerate(ROWS):
        pk = enc.featurize_texts([r["ipa"]], [r["language"]], device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        it = {"latents": torch.randn(6 + i, C), "voice": torch.randn(3 + i, C),
              "pack": {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}}
        if i in labeled:
            frames = 6 + i
            it["progress_remaining"] = torch.linspace(1.0, 0.0, frames).tolist()
            done = [0.0] * frames; done[-1] = 1.0
            it["acoustic_done"] = done
        items.append(it)
    return model, enc, collate(items, torch.device("cpu")), items


def _c2_heads():
    return {"progress": nn.Linear(D, 1), "ending": nn.Linear(D, 1)}


def _reseed(model, seed=5):
    """Deterministic call pair: global RNG plus the toy Flow's private skip generator
    (manual_seed alone does not reset the Flow instance generator)."""
    torch.manual_seed(seed)
    model.flow._skip_rng.manual_seed(0)


def test_c2_off_is_bit_identical_and_unreported():
    model, enc, batch, _ = _labeled_world()
    _reseed(model)
    l0, m0 = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0)
    d0 = torch.rand(3)
    heads = _c2_heads()
    _reseed(model)
    l1, m1 = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                          progress_heads=heads, progress_weight=0.0, ending_weight=0.0)
    assert abs(l0.item() - l1.item()) == 0.0 and torch.equal(d0, torch.rand(3))
    assert "progress" not in m0 and "progress" not in m1 and "ending_frames" not in m1


def test_c2_terms_add_exactly_and_count_only_labeled_frames():
    model, enc, batch, items = _labeled_world()
    _reseed(model)
    l0, _ = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0)
    heads = _c2_heads()
    _reseed(model)
    l1, m1 = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                          progress_heads=heads, progress_weight=0.7, ending_weight=0.3)
    assert m1["progress"] >= 0.0 and m1["ending"] >= 0.0
    exp_frames = sum(6 + i for i in (0, 1, 3))          # unaligned row 2 contributes nothing
    assert m1["progress_frames"] == exp_frames and m1["ending_frames"] == exp_frames
    assert abs(l1.item() - (l0.item() + 0.7 * m1["progress"] + 0.3 * m1["ending"])) < 1e-6


def test_c2_unaligned_batch_attaches_nothing():
    model, enc, batch, _ = _labeled_world(labeled=())
    _reseed(model)
    l0, _ = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0)
    heads = _c2_heads()
    _reseed(model)
    l1, m1 = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                          progress_heads=heads, progress_weight=1.0, ending_weight=1.0)
    assert abs(l1.item() - l0.item()) == 0.0
    assert m1["progress_frames"] == 0 and m1["progress"] is None and m1["ending"] is None
    l1.backward()
    assert heads["progress"].weight.grad is None and heads["ending"].weight.grad is None


def test_c2_gradients_flow_to_heads_and_backbone():
    """Detach-killing: each head alone must change the backbone gradient vs the
    matched zero-weight pass (a z.detach() mutation in either head fails)."""
    model, enc, batch, _ = _labeled_world()
    heads = _c2_heads()
    bb = model.flow_lm.transformer.layers[0].lin.weight

    def bb_grad(**kw):
        model.zero_grad(set_to_none=True)
        for h in heads.values():
            h.zero_grad(set_to_none=True)
        _reseed(model)
        loss, _ = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                               progress_heads=heads, **kw)
        loss.backward()
        return bb.grad.clone()

    g0 = bb_grad()
    assert bb_grad(progress_weight=1.0).sub(g0).abs().sum() > 0
    assert heads["progress"].weight.grad is not None and heads["progress"].weight.grad.abs().sum() > 0
    assert bb_grad(ending_weight=1.0).sub(g0).abs().sum() > 0
    assert heads["ending"].weight.grad is not None and heads["ending"].weight.grad.abs().sum() > 0


def test_c2_force_null_rows_never_supervise():
    model, enc, batch, _ = _labeled_world()
    _, m = _guided_call(model, enc, batch, force_null=True,
                        progress_heads=_c2_heads(), progress_weight=1.0, ending_weight=1.0)
    assert m["progress_frames"] == 0 and m["ending_frames"] == 0
    assert m["progress"] is None and m["ending"] is None


def test_c2_collate_fails_closed_on_bad_labels():
    _, _, _, items = _labeled_world(labeled=())
    n0 = int(items[0]["latents"].shape[0])
    bad_variants = [
        [0.5] * (n0 + 2),                    # length differs by > 1
        [[0.5] * n0, [0.5] * n0],           # 2-D
        [float("nan")] + [0.5] * (n0 - 1),  # non-finite
        [1.5] + [0.5] * (n0 - 1),           # out of [0, 1]
    ]
    for bad in bad_variants:
        rows = [dict(it) for it in items]
        rows[0] = {**rows[0], "progress_remaining": bad}
        with pytest.raises(ValueError):
            collate(rows, torch.device("cpu"))


_C2_REQUIRED = ["--parent", "p", "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
                "--donor-dev-manifest", "dd", "--donor-language", "fr", "--replay-manifest", "rp",
                "--replay-dev-manifest", "rd", "--out", "o", "--scope", "joint"]


def test_c2_weights_are_resume_locked_with_legacy_defaults():
    assert "progress_weight" in A3.RESUME_LOCKED and "ending_weight" in A3.RESUME_LOCKED
    assert "lr_progress_heads" in A3.RESUME_LOCKED
    a = A3.parse(_C2_REQUIRED)
    assert a.progress_weight == 0.0 and a.ending_weight == 0.0 and a.lr_progress_heads == 1e-3
    stored = A3.locked_options(a)
    assert A3.options_diff(stored, A3.parse(_C2_REQUIRED)) == {}
    legacy = {k: v for k, v in stored.items() if k not in ("progress_weight", "ending_weight", "lr_progress_heads")}
    assert A3.options_diff(legacy, A3.parse(_C2_REQUIRED)) == {}          # pre-C2 checkpoint resumes
    assert A3.options_diff(legacy, A3.parse(_C2_REQUIRED + ["--progress-weight", "0.5"])) != {}


def test_c2_fail_closed_contracts():
    model, enc, batch, _ = _labeled_world()
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, progress_weight=0.5)                       # no heads at all
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, progress_weight=0.5, progress_heads={})    # missing head
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, progress_weight=-0.5, progress_heads=_c2_heads())
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, ending_weight=float("inf"), progress_heads=_c2_heads())
    bare = {k: v for k, v in batch.items() if k != "progress_remaining"}
    with pytest.raises(ValueError):
        _guided_call(model, enc, bare, progress_weight=0.5, progress_heads=_c2_heads())


def test_c2_collate_slices_labels_and_excludes_eos_slot():
    _, _, batch, items = _labeled_world()
    pm = batch["progress_mask"]
    for i, it in enumerate(items):
        n = int(it["latents"].shape[0])
        assert bool(pm[i, n]) is False                     # terminal EOS slot never supervised
        if i == 2:
            assert not bool(pm[i].any())                   # unaligned row: nothing supervised
        else:
            assert int(pm[i].sum()) == n


# --- absorber EOS placement (2026-12-30 preregistration) ------------------------------------------------------
def test_absorber_eos_loss_matches_manual_oracle():
    """Hand-loop oracle: text-kept row positives are slots e..n at weight 1/K
    (sum 1), the dropped row keeps the Dirac terminal slot, denominator is
    shifted.sum() (speech negatives keep Dirac weight)."""
    torch.manual_seed(3)
    fl = SimpleNamespace(out_eos=nn.Linear(D, 1))
    z = torch.randn(2, 7, D)
    mask = torch.zeros(2, 7, dtype=torch.bool); mask[0, :4] = True; mask[1, :5] = True
    loss, logits = O._eos_loss(fl, z, mask, end_frames=torch.tensor([2, 4]),
                               keep_text=torch.tensor([True, False]))
    # manual oracle
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask; is_eos[:, 0] = False
    w = torch.ones(2, 7)
    is_eos[0, 2:5] = True; w[0, 2:5] = 1.0 / 3.0
    import torch.nn.functional as F
    expected = ((is_eos * w * F.softplus(-logits) + (~is_eos) * F.softplus(logits)) * shifted).sum() / shifted.sum()
    assert abs(float(loss) - float(expected)) < 1e-7
    assert float(w[0, 2:5].sum()) == 1.0


def test_absorber_requires_keep_text_and_batch_end_frames():
    fl = SimpleNamespace(out_eos=nn.Linear(D, 1))
    z = torch.randn(1, 5, D); mask = torch.ones(1, 5, dtype=torch.bool)
    with pytest.raises(ValueError, match="keep_text"):
        O._eos_loss(fl, z, mask, end_frames=torch.tensor([3]))
    model, enc, batch = world()
    batch = {k: v for k, v in batch.items() if k != "end_frames"}
    with pytest.raises(ValueError, match="end_frames"):
        O.native_loss3(model, enc, batch, assemble=assemble, absorber_eos=True)


def test_absorber_collate_and_k1_equals_dirac():
    """end_frame == n everywhere (K=1) must reproduce the Dirac eos term exactly."""
    model, enc, batch = world()
    ns = batch["mask"].sum(1)
    batch2 = dict(batch); batch2["end_frames"] = ns.clone()
    torch.manual_seed(11)
    l0, m0 = O.native_loss3(model, enc, batch, assemble=assemble, text_dropout=0.0, voice_dropout=0.0)
    torch.manual_seed(11)
    l1, m1 = O.native_loss3(model, enc, batch2, assemble=assemble, text_dropout=0.0, voice_dropout=0.0,
                            absorber_eos=True)
    assert abs(m0["eos"] - m1["eos"]) < 1e-7
    # and a genuine K=2 placement must move the eos term
    batch3 = dict(batch); batch3["end_frames"] = (ns - 1).clamp_min(1)
    torch.manual_seed(11)
    _, m2 = O.native_loss3(model, enc, batch3, assemble=assemble, text_dropout=0.0, voice_dropout=0.0,
                           absorber_eos=True)
    assert abs(m2["eos"] - m0["eos"]) > 1e-5


def test_collate_rejects_out_of_range_end_frame():
    model, enc, batch = world()
    items = [{"latents": torch.randn(4, C), "voice": torch.randn(2, C),
              "pack": {"features": torch.randn(3, 8), "seg_ids": torch.zeros(3, dtype=torch.long), "lang_id": 0},
              "end_frame": 9}]
    with pytest.raises(ValueError, match="end_frame"):
        collate(items, torch.device("cpu"))

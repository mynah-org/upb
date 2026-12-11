#!/usr/bin/env python3
"""Torch contract tests on CPU with stand-in modules (no Pocket weights, no GPU).

Run on a lab machine: python3 tests/test_torch_contracts.py
They check the pieces that the real run relies on: the embedding modes, the mask/EOS contract,
the loss arithmetic against a hand computation, the gradient paths and the checkpoint round trip.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from tests.test_pure import SEP, toy_tokenizer  # noqa: E402
from upb_iface import torch_core as tc  # noqa: E402
from upb_iface.vocab import ContractError, InterfaceVocab  # noqa: E402

DIM, LDIM = 16, 4
TEXTS = ["pˈerːo", "pˈeɾo", "sa", "pero"]


class FakeConditioner(nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.embed = nn.Embedding(rows, DIM)
        self.proj = None

    def forward(self, ids):
        return self.embed(ids)


class FakeFlowLM(nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.conditioner = FakeConditioner(rows)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([nn.Linear(DIM, DIM) for _ in range(3)])
        self.input_linear = nn.Linear(LDIM, DIM)
        self.out_eos = nn.Linear(DIM, 1)
        self.flow_net = FakeHead()
        self.bos_emb = nn.Parameter(torch.zeros(LDIM))
        self.register_buffer("emb_mean", torch.zeros(LDIM))
        self.register_buffer("emb_std", torch.ones(LDIM))


class FakeHead(nn.Module):
    """Stand-in for SimpleMLPAdaLN: called as head(cond, s, t, x)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(DIM + LDIM, LDIM)

    def forward(self, cond, s, t, x):
        return self.lin(torch.cat([cond, x], dim=-1))


class FakeFlow(nn.Module):
    """Same call contract as training.modules.samplers.FlowType.loss(v_t, x_0, x_1) -> (loss [N], metrics, t)."""

    def loss(self, v_t, x_0, x_1):
        t = torch.zeros_like(x_1[..., :1])
        return (v_t(t, t, x_0) - (x_1 - x_0)).square().sum(-1), {}, t


class FakeModel(nn.Module):
    """Mimics TrainableTTS.backbone_z: z[:, t] depends on the text and on audio frames < t only."""

    def __init__(self, fl):
        super().__init__()
        self.flow_lm, self.flow = fl, FakeFlow()

    def backbone_z(self, module, normalized, text_tokens, voice, voice_frames, cfg_dropout):
        assert all(t.device.type == "cpu" for t in text_tokens)
        text = torch.stack([module.conditioner(t.to(normalized.device)).mean(0) for t in text_tokens])  # [B, D]
        bos = module.bos_emb.view(1, 1, -1).expand(normalized.shape[0], 1, -1)
        audio = module.input_linear(torch.cat([bos, normalized[:, :-1]], 1)).cumsum(1)  # causal
        h = audio + text[:, None, :] + voice.mean(1)[:, None, :1]
        for layer in module.transformer.layers:
            h = h + torch.tanh(layer(h))
        return h


def setup():
    torch.manual_seed(0)
    tok, n = toy_tokenizer()
    vocab = InterfaceVocab.build(TEXTS, tok, n, SEP)
    fl = FakeFlowLM(n + 1)
    model = FakeModel(fl)
    import copy
    teacher = copy.deepcopy(fl).eval()
    for p in list(model.parameters()) + list(teacher.parameters()):
        p.requires_grad_(False)
    return tok, n, vocab, model, teacher


def items(lengths):
    return [{"filename": f"u{i}", "latents": torch.randn(n, LDIM), "voice": torch.randn(3 + i, LDIM)}
            for i, n in enumerate(lengths)]


def test_embedding_modes():
    tok, n, vocab, model, _ = setup()
    pre = model.flow_lm.conditioner.embed.weight.detach().clone()
    ids = torch.arange(n + 1)
    for mode in ("pretrained", "hybrid"):
        e = tc.make_embedding(mode, pre, vocab, 1)
        assert e.num_embeddings == vocab.total_rows and e.embedding_dim == DIM
        assert torch.equal(e(ids), pre), f"{mode}: original ids must be untouched"
        for r in vocab.created:
            assert torch.allclose(e(torch.tensor([r.id]))[0], pre[r.init_ids].mean(0))
        assert torch.equal(e(torch.tensor([vocab.pad_id])), torch.zeros(1, DIM))
    try:
        tc.make_embedding("factorized", pre, vocab, 1)
    except ContractError:
        pass
    else:
        raise AssertionError("factorized accepted a contract that reuses pretrained rows")
    v2 = InterfaceVocab.build(TEXTS, tok, n, SEP, reuse_native=False, languages=["es", "it"])
    seg_ids = torch.tensor(sorted(r.id for r in v2.rows.values()))
    fac = tc.make_embedding("factorized", pre, v2, 1)
    assert torch.equal(fac.atomic_scale[seg_ids], torch.zeros(len(seg_ids), 1))
    assert torch.allclose(fac(seg_ids), fac.features[seg_ids] @ fac.feature_proj)
    assert torch.equal(fac(ids), pre)  # pretrained pieces are still readable
    shuf = tc.make_embedding("factorized_shuffled", pre, v2, 1)
    assert not torch.equal(shuf.features[seg_ids], fac.features[seg_ids])
    assert torch.equal(shuf.features[seg_ids].sum(0), fac.features[seg_ids].sum(0))  # a permutation of rows
    atom = tc.make_embedding("atomic_fresh", pre, v2, 1)
    assert atom.features is None and float(atom(seg_ids).abs().sum()) > 0
    assert float(fac(torch.tensor([v2.lang_tokens["es"]])).abs().sum()) == 0.0  # language tokens start at zero
    back = tc.InterfaceEmbedding.from_export(fac.export(), v2)
    assert torch.equal(back(seg_ids), fac(seg_ids))


def test_mask_and_losses():
    tok, n, vocab, model, teacher = setup()
    fl = model.flow_lm
    fl.conditioner.embed = tc.make_embedding("pretrained", fl.conditioner.embed.weight.detach(), vocab, 1)
    batch = tc.make_batch(items([5, 3]), torch.device("cpu"))
    assert batch.latents.shape == (2, 6, LDIM) and batch.mask.sum(1).tolist() == [5, 3]
    assert batch.voice_frames.tolist() == [3, 4]
    for bad in (torch.tensor([[True, False, True]]), torch.tensor([[True, True]]), torch.tensor([[False, False]])):
        try:
            tc.check_mask(bad)
        except ContractError:
            continue
        raise AssertionError(f"invalid mask accepted: {bad}")
    orig = [torch.tensor(tok.encode(t).ids) for t in ("pero", "sa")]
    comp = [torch.tensor(vocab.compact_ids(t)) for t in ("pero", "sa")]
    torch.manual_seed(1)
    same = tc.interface_losses(model, teacher, batch, orig, orig)
    assert float(same["distill"]) == 0.0 and same["distill_rows"].tolist() == [0.0, 0.0]
    # EOS arithmetic: positions = valid frames plus the first invalid one; the target is 1 only there
    z = model.backbone_z(fl, batch.latents, orig, batch.voice, batch.voice_frames, False)
    logits = fl.out_eos(z).squeeze(-1)
    terms = [F.softplus(logits[0, t]) for t in range(5)] + [F.softplus(-logits[0, 5])]
    terms += [F.softplus(logits[1, t]) for t in range(3)] + [F.softplus(-logits[1, 3])]
    assert torch.allclose(same["eos"], torch.stack(terms).mean(), atol=1e-6)
    diff = tc.interface_losses(model, teacher, batch, comp, orig)
    assert float(diff["distill"]) > 0.0  # compact ids read different rows than the original pieces
    # frames after a row's EOS slot must not influence anything
    batch2 = tc.make_batch(items([5, 3]), torch.device("cpu"))
    batch2.latents[1, 4:] = 99.0
    batch3 = tc.Batch(batch2.latents.clone(), batch2.mask, batch2.voice, batch2.voice_frames, batch2.rows)
    batch3.latents[1, 4:] = -99.0
    torch.manual_seed(2)
    a = tc.interface_losses(model, teacher, batch2, comp, orig)
    torch.manual_seed(2)
    b = tc.interface_losses(model, teacher, batch3, comp, orig)
    assert all(torch.allclose(a[k], b[k]) for k in ("distill", "flow", "eos"))


def test_gradient_paths_and_checkpoint():
    tok, n, vocab, model, teacher = setup()
    fl = model.flow_lm
    fl.conditioner.embed = tc.make_embedding("pretrained", fl.conditioner.embed.weight.detach(), vocab, 1)
    groups = tc.set_trainable(fl, fl.conditioner.embed, [0, 1])
    assert len(groups["layers"]) == 4
    try:
        tc.set_trainable(fl, fl.conditioner.embed, [7])
    except ContractError:
        pass
    else:
        raise AssertionError("nonexistent layer accepted")
    batch = tc.make_batch(items([5, 3]), torch.device("cpu"))
    comp = [torch.tensor(vocab.compact_ids(t)) for t in ("pero", "sa")]
    orig = [torch.tensor(tok.encode(t).ids) for t in ("pero", "sa")]
    losses = tc.interface_losses(model, teacher, batch, comp, orig)
    tc.weighted(losses, {"distill": 1.0, "flow": 1.0, "eos": 0.1}).backward()
    grads = {name for name, p in fl.named_parameters() if p.grad is not None}
    assert grads == {"conditioner.embed.weight", "transformer.layers.0.weight", "transformer.layers.0.bias",
                     "transformer.layers.1.weight", "transformer.layers.1.bias"}, grads
    used = sorted(set(comp[0].tolist() + comp[1].tolist()))
    row_grad = fl.conditioner.embed.weight.grad.abs().sum(1)
    unused = [i for i in range(row_grad.numel()) if i not in used]
    assert all(float(row_grad[i]) > 0 for i in used) and float(row_grad[unused].abs().max()) == 0.0
    assert all(p.grad is None for p in teacher.parameters())
    # checkpoint round trip into a fresh copy of the pretrained model
    with torch.no_grad():
        fl.conditioner.embed.weight[used] += 1.0
        fl.transformer.layers[0].weight += 0.5
    state = tc.export_state(fl, [0, 1])
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "step_000010.safetensors"
        meta = {"contract_sha256": vocab.to_json()["contract_sha256"], "base_model_sha256": "abc", "step": 10}
        tc.save_checkpoint(path, state, meta)
        loaded, meta2 = tc.load_checkpoint(path, vocab, "abc")
        assert meta2["step"] == 10
        for wrong in ("other-model",):
            try:
                tc.load_checkpoint(path, vocab, wrong)
            except ContractError:
                continue
            raise AssertionError("checkpoint from another base model accepted")
        fresh = FakeFlowLM(n + 1)
        fresh.load_state_dict({k: v for k, v in teacher.state_dict().items()})
        tc.install_state(fresh, loaded, vocab, [0, 1])
        ids = torch.tensor(used)
        assert torch.equal(fresh.conditioner(ids), fl.conditioner(ids))
        assert torch.equal(fresh.transformer.layers[0].weight, fl.transformer.layers[0].weight)
        assert torch.equal(fresh.transformer.layers[2].weight, teacher.transformer.layers[2].weight)
        try:
            tc.install_state(FakeFlowLM(n + 1), loaded, vocab, [0])
        except ContractError:
            pass
        else:
            raise AssertionError("layer set mismatch accepted")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: PASS")

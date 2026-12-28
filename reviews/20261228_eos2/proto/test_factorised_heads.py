"""P1 factorised-head tests. Run:
python3 -m pytest -q reviews/20261228_eos2/proto/test_factorised_heads.py

Exact target/loss definitions live in factorised_heads.py docstrings.
Behavioural claims are regime-bound (see run_comparison docstring):
with hard negatives in training all families saturate; under the
compositional holdout the factorised product composes where the joint
head does not. Margins below are the observed seed-0 values minus a
safety buffer, cross-checked on seeds 1-3 during development.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import factorised_heads as H


@pytest.fixture(scope="module")
def saturated():
    return H.run_comparison(seed=0, epochs=250)


@pytest.fixture(scope="module")
def holdout():
    return H.run_comparison(seed=0, epochs=250,
                            train_mix=H.COMPOSITIONAL_HOLDOUT_MIX)


def _batch(n=64, seed=7, c_frac=0.5):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 6, generator=g)
    C = (torch.rand(n, generator=g) < c_frac).float()
    A = (torch.rand(n, generator=g) < 0.5).float()
    return x, C, A, C * A


def test_product_bounds():
    torch.manual_seed(0)
    x, C, A, END = _batch()
    for cls in (H.IndependentModel, H.ConditionalModel):
        out = cls()(x)
        assert torch.all(out["p_end"] <= out["pC"] + 1e-6)
        if out["pA"] is not None:
            assert torch.all(out["p_end"] <= out["pA"] + 1e-6)
        assert torch.all((out["p_end"] >= 0) & (out["p_end"] <= 1))


def test_conditional_mask_blocks_agivenC_grad_without_C1():
    torch.manual_seed(0)
    m = H.ConditionalModel(hidden=8)
    x, C, A, END = _batch(c_frac=0.0)  # no C=1 frames at all
    comp, _ = H.losses(m, x, C, A, END, H.HeadConfig())
    assert float(comp["AgivenC"]) == 0.0
    comp["AgivenC"].backward()
    for p in m.head_AgivenC.parameters():
        assert p.grad is None or torch.all(p.grad == 0)


def test_stopgrad_logitC_protects_C_head():
    torch.manual_seed(0)
    m = H.ConditionalModel(hidden=8)
    x, C, A, END = _batch(c_frac=0.5)
    comp, _ = H.losses(m, x, C, A, END, H.HeadConfig())
    comp["AgivenC"].backward()  # only the conditional aux term
    for p in m.head_C.parameters():
        assert p.grad is None or torch.all(p.grad == 0), "sg(logit_C) violated"
    assert any(p.grad is not None and torch.any(p.grad != 0)
               for p in m.head_AgivenC.parameters())


def test_detach_trunk_twin_blocks_backbone_grads():
    for detach, expect_trunk_grad in ((True, False), (False, True)):
        torch.manual_seed(0)
        m = H.ConditionalModel(hidden=8, detach_trunk=detach)
        x, C, A, END = _batch()
        comp, _ = H.losses(m, x, C, A, END, H.HeadConfig())
        comp["total"].backward()
        trunk_grads = [p.grad for p in m.trunk.parameters()]
        if expect_trunk_grad:
            assert any(g is not None and torch.any(g != 0) for g in trunk_grads)
        else:
            assert all(g is None or torch.all(g == 0) for g in trunk_grads)
            assert any(p.grad is not None and torch.any(p.grad != 0)
                       for p in m.head_C.parameters())


def test_param_counts_ordering():
    torch.manual_seed(0)
    counts = {k: cls(hidden=16).param_count() for k, cls in H.MODELS.items()}
    assert counts["conditional"] > counts["joint"]
    assert counts["independent"] > counts["joint"]
    assert all(v < 1000 for v in counts.values())  # CPU prototype scale


def test_all_families_learn_end(saturated):
    for name, v in saturated.items():
        assert v["auc_end"] > 0.95, name
        assert v["hard_negative_fire_rate"] < 0.15, name


def test_saturation_regime_is_uninformative(saturated):
    # Documented regime: with hard negatives in training, joint matches
    # factorised. If this ever breaks, the holdout test below is the
    # discriminating one -- keep both so the regime stays explicit.
    spread = max(v["hard_negative_fire_rate"] for v in saturated.values()) \
        - min(v["hard_negative_fire_rate"] for v in saturated.values())
    assert spread < 0.05


def test_compositional_holdout_factorised_beats_joint(holdout):
    j, i, c = holdout["joint"], holdout["independent"], holdout["conditional"]
    assert c["auc_end"] > j["auc_end"] + 0.005
    assert c["hard_negative_fire_rate"] < j["hard_negative_fire_rate"] - 0.25
    assert i["hard_negative_fire_rate"] < j["hard_negative_fire_rate"] - 0.20
    assert c["pause_fire_rate"] < j["pause_fire_rate"]


def test_training_reduces_loss():
    torch.manual_seed(0)
    data = H.make_dataset(seed=5, n_utt=32)
    m = H.ConditionalModel(hidden=16)
    hist = H.train_model(m, data, H.HeadConfig(seed=0, epochs=60))
    assert hist[-1] < hist[0] * 0.5

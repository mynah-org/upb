"""Tensor tests of experiments/r9/next/intervene.py on random-weight encoders. Model code: run on a worker (CPU),
never on the laptop:  UPB_MODEL_TESTS=1 python -m pytest tests/test_intervene_torch.py"""
import os
import sys

import pytest

if os.environ.get("UPB_MODEL_TESTS") != "1":
    pytest.skip("model-code tests run on a worker only (set UPB_MODEL_TESTS=1 there)", allow_module_level=True)
torch = pytest.importorskip("torch")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "r9", "next"))
import intervene as iv  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402
from upbn.encoder import EncoderConfig, UPBEncoder  # noqa: E402

TEXTS = ["azˤa zamˤ", "sˤa ˈzˤːi z", "ala"]


def make(arm, seed=0):
    torch.manual_seed(seed)
    enc = UPBEncoder(EncoderConfig(arm=arm, languages=["kab"], d_model=64, d_enc=32, interaction_rank=8,
                                   shuffle_map={"z": "s", "s": "z"} if arm.endswith("shuffled") else {})).eval()
    with torch.no_grad():                                                   # the interaction residual starts at zero: give it a value
        for p in enc.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return enc


def spec(arm="hybrid_v3", **kw):
    return iv.validate({"schema": iv.SCHEMA, "name": "t", "arms": [arm], "select": {"segments": ["zˤ"], "match": "ignore_length"}, **kw})


def run(enc, texts=TEXTS):
    with torch.no_grad():
        return enc.encode_texts(texts, languages=["kab"] * len(texts))[0]


@pytest.mark.parametrize("arm", ["hybrid_v3", "hybrid_v3_shuffled", "flat_v2"])
def test_null_intervention_is_bit_identical(arm):
    ref = run(make(arm))
    for s in (spec(arm), spec(arm, select={"segments": []}, features={("mod_pharyngealized" if arm != "flat_v2" else "pharyngealized"): 0})):
        enc = make(arm); iv.install(enc, s, [])
        assert torch.equal(run(enc), ref)


def test_selecting_an_absent_segment_is_bit_identical():
    ref = run(make("hybrid_v3"))
    enc = make("hybrid_v3"); iv.install(enc, spec(select={"segments": ["ʘ"]}, interaction_scale=0), [])
    assert torch.equal(run(enc), ref)


def test_removing_the_modifier_feature_equals_the_plain_text_at_the_front():
    """front(zˤ with the pharyngeal bit removed) == front(z): the intervention is the textual substitution."""
    enc = make("hybrid_v3"); log = []
    plain = make("hybrid_v3")
    iv.install(enc, spec(features={"mod_pharyngealized": 0}), log)
    with torch.no_grad():
        a = enc.front(enc.featurize_texts(["azˤa"], ["kab"]))
        b = plain.front(plain.featurize_texts(["aza"], ["kab"]))
    assert torch.allclose(a, b, atol=1e-6) and log[0]["selected"] == 1


def test_only_selected_tokens_change_at_the_front():
    enc, ref = make("hybrid_v3"), make("hybrid_v3")
    iv.install(enc, spec(interaction_scale=0.0), [])
    with torch.no_grad():
        pack = enc.featurize_texts(TEXTS, ["kab"] * 3)
        a, b = enc.front(pack), ref.front(ref.featurize_texts(TEXTS, ["kab"] * 3))
    changed = (a != b).any(-1)
    assert torch.equal(changed, pack["iv_mask"]) and int(pack["iv_mask"].sum()) == 2


def test_component_scales_match_the_decomposition():
    enc, ref = make("hybrid_v3"), make("hybrid_v3")
    with torch.no_grad():
        pack = ref.featurize_texts(["zˤ"], ["kab"]); x = pack["features"]
        a, b = v3.LANES["modifier"]
        core = ref.additive(torch.cat([x[..., :a], x[..., b:]], -1))
        mod = ref.mod_scale * ((torch.sigmoid(ref.mod_gate(core)) * x[..., a:b]) @ ref.modifier)
        inter = ref.inter_out(torch.nn.functional.gelu(ref.inter_in(x), approximate="tanh"))
        assert torch.allclose(core + mod + inter, ref.front(pack), atol=1e-6)
        iv.install(enc, spec(modifier_scale=0.5, interaction_scale=0.0), [])
        got = enc.front(enc.featurize_texts(["zˤ"], ["kab"]))
        assert torch.allclose(got, core + 0.5 * mod, atol=1e-6)
        enc2 = make("hybrid_v3"); iv.install(enc2, spec(gate=1.0), [])
        mod1 = ref.mod_scale * (x[..., a:b] @ ref.modifier)
        assert torch.allclose(enc2.front(enc2.featurize_texts(["zˤ"], ["kab"])), core + mod1 + inter, atol=1e-6)


def test_wrong_arm_and_training_mode_are_refused():
    with pytest.raises(iv.SpecError):
        iv.install(make("flat_v2"), spec("hybrid_v3"), [])
    enc = make("hybrid_v3").train()
    with pytest.raises(RuntimeError):
        iv.install(enc, spec(), [])


def test_unknown_feature_name_is_refused_at_install():
    with pytest.raises(iv.SpecError):
        iv.install(make("hybrid_v3"), spec(features={"pharyngealized": 0}), [])      # the v2 name is not a v3 feature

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
    # the shuffled arm refuses operations that name a feature of the selected segment: its non-selecting variant
    # switches the interaction term off instead
    second = {"interaction_scale": 0} if arm == "hybrid_v3_shuffled" else {"features": {("mod_pharyngealized" if arm != "flat_v2" else "pharyngealized"): 0}}
    for s in (spec(arm), spec(arm, select={"segments": []}, **second)):
        enc = make(arm); iv.install(enc, s, [])
        assert torch.equal(run(enc), ref)


def test_the_shuffled_arm_refuses_an_operation_naming_a_feature_even_with_an_empty_selection():
    enc = make("hybrid_v3_shuffled")
    with pytest.raises(iv.SpecError):
        iv.install(enc, spec("hybrid_v3_shuffled", select={"segments": []}, features={"mod_pharyngealized": 0}), [])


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


# ---- regressions from the implementation review (2026-12-11)
def test_random_vector_has_the_norm_of_the_gated_modifier_and_is_orthogonal_to_it():
    enc, ref = make("hybrid_v3"), make("hybrid_v3")
    iv.install(enc, iv.validate({"schema": iv.SCHEMA, "name": "t", "arms": ["hybrid_v3"], "select": {"segments": ["z"]},
                                 "random_vector": {"seed": 5, "norm_like_feature": "mod_pharyngealized"}}), [])
    with torch.no_grad():
        d = enc.front(enc.featurize_texts(["z"], ["kab"])) - ref.front(ref.featurize_texts(["z"], ["kab"]))
        pack = ref.featurize_texts(["zˤ"], ["kab"]); x = pack["features"]
        a, b = v3.LANES["modifier"]; col = v3.FEATURE_INDEX["mod_pharyngealized"] - a
        core = ref.additive(torch.cat([x[..., :a], x[..., b:]], -1))
        want = (ref.mod_scale * torch.sigmoid(ref.mod_gate(core))[..., col] * ref.modifier[col].norm())
    assert torch.allclose(d.norm(dim=-1), want.abs(), rtol=1e-4) and float((d[0, 0] @ ref.modifier[col]).abs()) < 1e-4 * float(d.norm() * ref.modifier[col].norm())


def out_spec(**kw):
    return iv.validate({"schema": iv.SCHEMA, "name": "t", "arms": ["hybrid_v3"], "select": {"segments": []},
                        "out_patch": {"substitute": {"zˤ": "z"}, **kw}})


def test_out_patch_target_equals_the_alternative_at_the_token_and_nothing_else_changes():
    enc, ref = make("hybrid_v3"), make("hybrid_v3")
    iv.install(enc, out_spec(), [])
    got, base, alt = run(enc, ["azˤa zˤːi"]), run(ref, ["azˤa zˤːi"]), run(ref, ["aza zːi"])
    assert torch.equal(got[0, 1], alt[0, 1]) and torch.equal(got[0, 3], alt[0, 3])           # zˤ and its geminate
    keep = [0, 2, 4]
    assert torch.equal(got[0, keep], base[0, keep]) and not torch.equal(base[0, 1], alt[0, 1])


def test_out_patch_neighbours_leaves_the_token_itself():
    enc, ref = make("hybrid_v3"), make("hybrid_v3")
    iv.install(enc, out_spec(positions="neighbours", radius=1), [])
    got, base, alt = run(enc, ["alazˤala"]), run(ref, ["alazˤala"]), run(ref, ["alazala"])
    assert torch.equal(got[0, 3], base[0, 3]) and torch.equal(got[0, 2], alt[0, 2]) and torch.equal(got[0, 4], alt[0, 4])
    assert torch.equal(got[0, [0, 1, 5, 6]], base[0, [0, 1, 5, 6]])


def test_out_patch_dose_endpoints_and_norm():
    ref = make("hybrid_v3")
    base, alt = run(ref, ["azˤa"]), run(ref, ["aza"])
    e0 = make("hybrid_v3"); iv.install(e0, out_spec(alpha=0.0), [])
    assert torch.equal(run(e0, ["azˤa"]), base)
    eh = make("hybrid_v3"); iv.install(eh, out_spec(alpha=0.5), [])
    half = run(eh, ["azˤa"])[0, 1]
    assert torch.isfinite(half).all() and abs(float(half.norm()) - float(base[0, 1].norm())) < 1e-3 * float(base[0, 1].norm())
    cos = torch.nn.functional.cosine_similarity
    assert abs(float(cos(half, base[0, 1], dim=0)) - float(cos(half, alt[0, 1], dim=0))) < 1e-3       # half-way on the sphere


def test_out_patch_on_a_plain_segment_leaves_segments_that_contain_its_symbol():
    enc, ref = make("hybrid_v3"), make("hybrid_v3")
    iv.install(enc, iv.validate({"schema": iv.SCHEMA, "name": "t", "arms": ["hybrid_v3"], "select": {"segments": []}, "out_patch": {"substitute": {"z": "s"}}}), [])
    assert torch.equal(run(enc, ["azˤa"]), run(ref, ["azˤa"]))               # zˤ is not z: nothing substituted, nothing patched
    got, alt, base = run(enc, ["azˤa za"]), run(ref, ["azˤa sa"]), run(ref, ["azˤa za"])
    assert torch.equal(got[0, 3], alt[0, 3]) and torch.equal(got[0, :3], base[0, :3])


def test_language_override_equals_encoding_with_that_language():
    enc, ref = make("hybrid_v3"), make("hybrid_v3")
    iv.install(enc, iv.validate({"schema": iv.SCHEMA, "name": "t", "arms": ["hybrid_v3"], "select": {"segments": []}, "language": None}), [])
    with torch.no_grad():
        assert torch.equal(enc.encode_texts(["aza"], languages=["kab"])[0], ref.encode_texts(["aza"], languages=[None])[0])
    with pytest.raises(iv.SpecError):
        iv.install(make("hybrid_v3"), iv.validate({"schema": iv.SCHEMA, "name": "t", "arms": ["hybrid_v3"], "select": {"segments": []}, "language": "xx"}), [])


def test_batch_of_several_texts_matches_single_texts_under_an_intervention():
    enc = make("hybrid_v3"); iv.install(enc, out_spec(), [])
    both = run(enc, ["azˤa", "ala"])
    one = make("hybrid_v3"); iv.install(one, out_spec(), [])
    assert torch.allclose(both[0, :3], run(one, ["azˤa"])[0], atol=1e-6) and torch.allclose(both[1, :3], run(one, ["ala"])[0], atol=1e-6)


# ---- regressions from the final review (2026-12-11)
def test_one_modifier_of_the_lane_can_be_removed_leaving_length_and_the_interaction_input():
    enc, ref = make("hybrid_v3"), make("hybrid_v3")
    iv.install(enc, spec(modifier_feature_scale={"mod_pharyngealized": 0.0}), [])
    with torch.no_grad():
        pack = ref.featurize_texts(["zˤː"], ["kab"]); x = pack["features"]
        a, b = v3.LANES["modifier"]; col = v3.FEATURE_INDEX["mod_pharyngealized"] - a
        core = ref.additive(torch.cat([x[..., :a], x[..., b:]], -1))
        lane = torch.sigmoid(ref.mod_gate(core)) * x[..., a:b]
        lane[..., col] = 0                                                  # only this modifier; mod_long stays
        inter = ref.inter_out(torch.nn.functional.gelu(ref.inter_in(x), approximate="tanh"))      # reads the UNCHANGED features
        want = core + ref.mod_scale * (lane @ ref.modifier) + inter
        got = enc.front(enc.featurize_texts(["zˤː"], ["kab"]))
        whole = make("hybrid_v3"); iv.install(whole, spec(modifier_scale=0.0), [])
        assert torch.allclose(got, want, atol=1e-6)
        assert not torch.allclose(got, whole.front(whole.featurize_texts(["zˤː"], ["kab"])), atol=1e-4)   # the whole-lane operation also removes length
    with pytest.raises(iv.SpecError):
        iv.install(make("hybrid_v3"), spec(modifier_feature_scale={"e1_voiced": 0.0}), [])


def test_random_vector_survives_a_dtype_change_after_installation():
    enc = make("hybrid_v3")
    iv.install(enc, iv.validate({"schema": iv.SCHEMA, "name": "t", "arms": ["hybrid_v3"], "select": {"segments": ["z"]},
                                 "random_vector": {"seed": 5, "norm_like_feature": "mod_pharyngealized"}}), [])
    enc = enc.to(torch.float64)                                              # the evaluator moves the encoder after it is built
    with torch.no_grad():
        pack = enc.featurize_texts(["aza"], ["kab"]); pack["features"] = pack["features"].double()
        assert torch.isfinite(enc.front(pack)).all()


def test_out_patch_logs_the_patched_positions_per_text():
    enc, log = make("hybrid_v3"), []
    iv.install(enc, out_spec(positions="neighbours", radius=1), log)
    run(enc, ["alazˤala"]); run(enc, ["ala"])
    out = [e for e in log if "patched" in e]
    assert [(e["patched"], e["substituted"]) for e in out] == [(2, 1), (0, 0)]


def test_feature_named_operations_are_refused_on_the_shuffled_arm():
    """There the selected segment carries another segment's vector: a feature name of the selected segment means nothing."""
    for kw in ({"features": {"mod_pharyngealized": 0}}, {"modifier_feature_scale": {"mod_pharyngealized": 0.0}},
               {"random_vector": {"seed": 1, "norm_like_feature": "mod_pharyngealized"}}):
        with pytest.raises(iv.SpecError):
            iv.install(make("hybrid_v3_shuffled"), spec("hybrid_v3_shuffled", **kw), [])
    iv.install(make("hybrid_v3_shuffled"), spec("hybrid_v3_shuffled", interaction_scale=0.0), [])


def test_injection_without_the_interaction_term_is_core_plus_gated_modifier():
    """z_inject_pharyngeal_no_inter: on plain z the front becomes core(z) + the gated pharyngeal modifier, nothing else."""
    enc = make("hybrid_v3")
    marked = enc.featurize_texts(["a zˤ a"], ["kab"])
    with torch.no_grad():
        ref = enc.front(marked)
    a, b = v3.LANES["modifier"]
    x = marked["features"]
    xc = x.clone(); xc[..., a:b] = 0
    with torch.no_grad():
        inter = enc.inter_out(torch.nn.functional.gelu(enc.inter_in(x)))
    iv.install(enc, iv.validate({"schema": iv.SCHEMA, "name": "t", "arms": ["hybrid_v3"], "select": {"segments": ["z"], "match": "ignore_length"},
                                 "features": {"mod_pharyngealized": 1}, "interaction_scale": 0.0}), [])
    with torch.no_grad():
        got = enc.front(enc.featurize_texts(["a z a"], ["kab"]))       # featurised AFTER the installation: the intervened front refuses any other pack
    assert torch.allclose(got[0, 1], (ref - inter)[0, 1], atol=1e-5) and not torch.allclose(got[0, 1], ref[0, 1], atol=1e-4)
    assert torch.equal(got[0, 0], ref[0, 0])

"""Decision rule of the gradient anatomy (imports torch through the module: run on a worker, not on the Mac)."""
import pytest

pytest.importorskip("torch")
from upbn.grad_conflict import decide, group_of, parse_layers  # noqa: E402


def stats(share, dr=0.0, dd=0.02, rr=0.02):
    return {"donor_share": share, "cos_dr": dr, "cos_dd": dd, "cos_rr": rr}


def test_scope_confirmed_when_the_top_layers_are_the_prior():
    prior = parse_layers("0-3,8-15")
    layers = {i: stats(0.08 if i in prior else 0.001) for i in range(24)}
    d = decide(layers, prior)
    assert d["scope"] == "SCOPE_CONFIRMED" and d["data_scope"] == prior and d["conflict"] == "NO_CONFLICT"


def test_scope_differs_needs_three_new_layers():
    prior = parse_layers("0-3,8-15")
    two = {i: stats(0.08 if i in prior else 0.001) for i in range(24)}
    two[20]["donor_share"] = two[21]["donor_share"] = 0.5
    assert decide(two, prior)["scope"] == "SCOPE_CONFIRMED"
    two[22]["donor_share"] = 0.5
    d = decide(two, prior)
    assert d["scope"] == "SCOPE_DIFFERS" and {20, 21, 22} <= set(d["data_scope"]) and len(d["data_scope"]) == 12


def test_conflict_is_read_against_same_task_noise():
    prior = parse_layers("0-3")
    layers = {i: stats(0.04, dr=-0.2, dd=0.15, rr=0.02) for i in range(24)}      # -0.2 is inside 2 x noise
    assert decide(layers, prior)["conflict"] == "NO_CONFLICT"
    for i in (5, 6, 7):
        layers[i] = stats(0.04, dr=-0.2, dd=0.03, rr=0.02)
    d = decide(layers, prior)
    assert d["conflict"] == "CONFLICT" and d["conflict_layers"] == [5, 6, 7]


def test_groups():
    assert group_of("flow_lm.transformer.layers.7.self_attn.in_proj.weight") == "layer_07"
    assert group_of("flow_lm.out_eos.weight") == "out_eos" and group_of("flow_lm.flow_net.x.weight") == "flow_net"

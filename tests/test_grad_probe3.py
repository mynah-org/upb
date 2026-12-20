"""Pure decision-rule tests for the Q5 gradient probe (design fixed pre-data).

decide() is torch-free; the module import pulls torch via upbn.grad_probe3,
so these tests run wherever torch is available (worker or a dev machine
with torch installed) — never bare pytest on the dev machine per AGENTS.
"""
from upbn.grad_probe3 import decide


def _grp(cos_ar_pt=0.0, noise_ar=0.05, noise_pt=0.05, ar_share=0.5):
    return {"cos_ar_pt": cos_ar_pt, "noise_ar": noise_ar, "noise_pt": noise_pt,
            "ar_share": ar_share}


def test_interference_needs_three_groups_below_noise():
    groups = {f"layer_{i:02d}": _grp(cos_ar_pt=-0.20) for i in range(4)}
    d = decide(groups)
    assert d["verdict"] == "INTERFERENCE"
    assert len(d["interference_groups"]) == 4


def test_two_conflict_groups_not_interference():
    groups = {f"layer_{i:02d}": _grp(cos_ar_pt=-0.20) for i in range(2)}
    groups.update({f"layer_{i:02d}": _grp() for i in range(2, 6)})
    assert decide(groups)["verdict"] != "INTERFERENCE"


def test_conflict_below_noise_band_not_counted():
    # cos -0.20 is strong but noise band is wider (0.30): not interference evidence.
    groups = {f"layer_{i:02d}": _grp(cos_ar_pt=-0.20, noise_ar=0.30, noise_pt=0.10)
              for i in range(4)}
    d = decide(groups)
    assert d["verdict"] != "INTERFERENCE"
    assert d["interference_groups"] == []


def test_cos_threshold_is_strict():
    groups = {f"layer_{i:02d}": _grp(cos_ar_pt=-0.05) for i in range(4)}
    assert decide(groups)["verdict"] != "INTERFERENCE"


def test_allocation_dominance():
    groups = {f"layer_{i:02d}": _grp(ar_share=0.9) for i in range(6)}
    d = decide(groups)
    assert d["verdict"] == "ALLOCATION"
    assert d["allocation_groups"] == 6


def test_interference_beats_allocation():
    groups = {f"layer_{i:02d}": _grp(cos_ar_pt=-0.30, ar_share=0.95) for i in range(6)}
    assert decide(groups)["verdict"] == "INTERFERENCE"


def test_interference_exact_three_layer_groups():
    groups = {f"layer_{i:02d}": _grp(cos_ar_pt=-0.20) for i in range(3)}
    groups.update({f"layer_{i:02d}": _grp() for i in range(3, 6)})
    assert decide(groups)["verdict"] == "INTERFERENCE"


def test_interference_counts_layer_groups_only():
    # Review B1: non-layer groups must not count toward the >=3 criterion.
    groups = {g: _grp(cos_ar_pt=-0.30) for g in ("upb_encoder", "out_eos", "flow_net")}
    groups.update({f"layer_{i:02d}": _grp() for i in range(3)})
    d = decide(groups)
    assert d["verdict"] != "INTERFERENCE"
    assert d["interference_groups"] == []
    groups["layer_00"] = _grp(cos_ar_pt=-0.30)
    groups["layer_01"] = _grp(cos_ar_pt=-0.30)
    groups["layer_02"] = _grp(cos_ar_pt=-0.30)
    assert decide(groups)["verdict"] == "INTERFERENCE"


def test_allocation_odd_count_ceil_not_floor():
    # Review B1: 2/5 must NOT pass (>= half means ceil(5/2)=3); 3/5 must.
    groups = {f"layer_{i:02d}": _grp(ar_share=0.9) for i in range(2)}
    groups.update({f"layer_{i:02d}": _grp() for i in range(2, 5)})
    assert decide(groups)["verdict"] == "NO_CONFLICT"
    groups["layer_02"] = _grp(ar_share=0.9)
    assert decide(groups)["verdict"] == "ALLOCATION"


def test_allocation_even_exact_half():
    groups = {f"layer_{i:02d}": _grp(ar_share=0.9) for i in range(3)}
    groups.update({f"layer_{i:02d}": _grp() for i in range(3, 6)})
    assert decide(groups)["verdict"] == "ALLOCATION"


def test_share_threshold_strict():
    groups = {f"layer_{i:02d}": _grp(ar_share=0.8) for i in range(6)}
    assert decide(groups)["verdict"] == "NO_CONFLICT"  # > 0.8 required, not >=


def test_cos_equal_noise_band_not_counted():
    groups = {f"layer_{i:02d}": _grp(cos_ar_pt=-0.10, noise_ar=0.10, noise_pt=0.05)
              for i in range(4)}
    assert decide(groups)["verdict"] != "INTERFERENCE"


def test_noise_pt_can_bind():
    groups = {f"layer_{i:02d}": _grp(cos_ar_pt=-0.20, noise_ar=0.05, noise_pt=0.30)
              for i in range(4)}
    assert decide(groups)["verdict"] != "INTERFERENCE"


def test_no_conflict_default():
    groups = {f"layer_{i:02d}": _grp() for i in range(6)}
    d = decide(groups)
    assert d["verdict"] == "NO_CONFLICT"
    assert d["n_groups"] == 6

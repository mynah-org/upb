"""reviews/20261229_ema/ema_diagnostics.py: exact EMA kernels vs train.py.

Pure stdlib module loaded by path (repo convention). Pins:
- weights sum to 1 exactly (telescoping kernel);
- ramped fresh-fork parent at N=500 is 1.669e-18 (the PREPROCESS_AUDIT P9
  ~1.7e-18 claim, re-derived here), fixed-0.999 parent is 0.999**500;
- the 9-factor closed form matches the direct product, incl. past the
  step-8990 cap crossover;
- post-increment step convention (train.py:619 step+=1 before update);
- resume offset increases parent retention vs a fresh ramped fork;
- mutation guards: a constant decay where the ramp is claimed (and a
  pre-increment index) must change the parent contribution materially.
Grip: tests/test_clone_guard.py style, path-loaded module.
"""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "ema_diagnostics", REPO / "reviews/20261229_ema/ema_diagnostics.py")
ed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ed)

SCENARIOS = [
    dict(decay_rule="upb_ramped"),
    dict(decay_rule="upb_ramped", init="parent_shadow"),
    dict(decay_rule="fixed"),
    dict(decay_rule="upb_ramped", step0=3000),
    dict(decay_rule="fixed", step0=3000),
]


# ---------------------------------------------------------------- convention

def test_decay_convention_is_post_increment():
    # train.py: step += 1 (line 619) happens before ema.update(step) (line 646),
    # so a fresh fork applies ema_decay_at(1), (2), ... not (0), (1), ...
    assert ed.decays_for(3, "upb_ramped") == pytest.approx([2 / 11, 3 / 12, 4 / 13])
    assert ed.decays_for(3, "upb_ramped", first_step_index=0) == pytest.approx(
        [1 / 10, 2 / 11, 3 / 12])
    assert ed.decays_for(2, "upb_ramped", step0=3000) == pytest.approx(
        [3002 / 3011, 3003 / 3012])


def test_fixed_decay_ignores_step():
    assert ed.decays_for(4, "fixed") == [0.999] * 4
    assert ed.decays_for(4, "fixed", step0=3000) == [0.999] * 4


# ------------------------------------------------------------------- weights

@pytest.mark.parametrize("kw", SCENARIOS)
@pytest.mark.parametrize("n", [0, 1, 2, 100, 500, 2000])
def test_weights_sum_to_one(kw, n):
    kern = ed.kernel_weights(n, **kw)
    total = kern["parent"] + sum(kern["steps"])
    assert total == pytest.approx(1.0, abs=1e-12)
    assert len(kern["steps"]) == n
    assert all(0.0 <= w <= 1.0 for w in kern["steps"])


def test_buckets_sum_to_one_and_parent_separate():
    for kw in SCENARIOS:
        buckets = ed.mass_by_age_bucket(500, **kw)
        assert sum(buckets.values()) == pytest.approx(1.0, abs=1e-12)
        assert buckets["parent"] == pytest.approx(
            ed.parent_contribution(500, **kw), rel=1e-12)
        assert buckets[">500"] == 0.0  # no raw step is older than the fork


# ------------------------------------------------------- headline parent terms

def test_ramped_parent_at_500_matches_audit_claim():
    # PREPROCESS_AUDIT P9 claims ~1.7e-18; independent derivation here:
    # prod_{s=1..500} (s+1)/(s+10) telescopes to 9 factors (see module docstring).
    p = ed.parent_contribution(500, "upb_ramped")
    assert p == pytest.approx(1.6690112698344028e-18, rel=1e-9, abs=0.0)
    assert p < 1e-15  # "approximately 0" at acquisition scale


def test_fixed_parent_at_500_is_decay_to_the_n():
    p = ed.parent_contribution(500, "fixed")
    assert p == pytest.approx(0.999 ** 500, rel=1e-12)
    assert p == pytest.approx(0.606379, abs=1e-6)


def test_closed_form_matches_direct_product():
    for n in (1, 100, 500, 4000, 9500):  # 9500 crosses the 8990 cap crossover
        assert ed.parent_contribution_closed_form(n) == pytest.approx(
            ed.parent_contribution(n, "upb_ramped"), rel=1e-9, abs=0.0)
    for step0 in (3000, 8990, 12000):
        assert ed.parent_contribution_closed_form(500, step0=step0) == pytest.approx(
            ed.parent_contribution(500, "upb_ramped", step0=step0), rel=1e-9, abs=0.0)


def test_ramped_parent_decays_polynomially_not_exponentially():
    # 9-factor telescope: W0(N) ~ C * N^-9 while steps are below the cap
    # crossover, so quadrupling N shrinks W0 by roughly 4^9 (exact finite-N
    # value below), whereas a fixed 0.999 decay over the same span shrinks by
    # only 0.999^-750 ~ 2.1x. The orders-of-magnitude gap is the discriminator.
    ratio = ed.parent_contribution(250, "upb_ramped") / ed.parent_contribution(
        1000, "upb_ramped")
    # exact finite-N ratio from the telescope: prod(1002..1010) / prod(252..260)
    import math
    exact = math.prod(range(1002, 1011)) / math.prod(range(252, 261))
    assert ratio == pytest.approx(exact, rel=1e-9, abs=0.0)
    assert ratio > 1e5
    fixed_ratio = ed.parent_contribution(250, "fixed") / ed.parent_contribution(
        1000, "fixed")
    assert fixed_ratio == pytest.approx(0.999 ** -750, rel=1e-9)
    assert fixed_ratio < 3.0


# ------------------------------------------------------------------ boundary

def test_n_zero_is_pure_parent():
    kern = ed.kernel_weights(0, "upb_ramped")
    assert kern["parent"] == 1.0 and kern["steps"] == []
    assert ed.effective_sample_size(0, "upb_ramped") == 1.0
    assert ed.mean_age(0, "upb_ramped") == 0.0
    assert ed.mean_age(0, "upb_ramped", include_parent=False) == 0.0
    assert ed.effective_window(0, "upb_ramped") is None


def test_n_one():
    kern = ed.kernel_weights(1, "upb_ramped")
    assert kern["parent"] == pytest.approx(2 / 11)
    assert kern["steps"] == pytest.approx([9 / 11])
    assert ed.effective_sample_size(1, "upb_ramped") == pytest.approx(
        1.0 / ((2 / 11) ** 2 + (9 / 11) ** 2))
    assert ed.mean_age(1, "upb_ramped") == pytest.approx(
        (2 / 11) * 1 + (9 / 11) * 0)
    kf = ed.kernel_weights(1, "fixed")
    assert kf["parent"] == pytest.approx(0.999)
    assert kf["steps"] == pytest.approx([0.001])


# ----------------------------------------------------------------- monotonic

def test_parent_monotone_decreasing_and_positive():
    ns = [1, 10, 100, 250, 500, 1000, 2000, 4000]
    for rule in ("upb_ramped", "fixed"):
        vals = [ed.parent_contribution(n, rule) for n in ns]
        assert all(b < a for a, b in zip(vals, vals[1:]))
        assert all(0.0 < v < 1.0 for v in vals)


def test_ess_and_mean_age_monotone_in_n():
    ns = [10, 100, 250, 500, 1000, 2000, 4000]
    for rule in ("upb_ramped", "fixed"):
        ess = [ed.effective_sample_size(n, rule) for n in ns]
        assert all(b >= a for a, b in zip(ess, ess[1:]))
        ages = [ed.mean_age(n, rule) for n in ns]
        assert all(b > a for a, b in zip(ages, ages[1:]))


def test_ramped_fresh_mean_age_identity():
    # While all steps sit below the cap crossover, the ramp kernel's mean age
    # is exactly N/10 + 0.1 (parent term counts at age N but carries ~0 mass).
    for n in (100, 500, 1000, 4000):
        assert ed.mean_age(n, "upb_ramped") == pytest.approx(n / 10 + 0.1, abs=1e-6)


# --------------------------------------------------------------------- resume

def test_resume_offset_increases_parent_retention():
    fresh = ed.parent_contribution(500, "upb_ramped", step0=0)
    resumed = ed.parent_contribution(500, "upb_ramped", step0=3000)
    fixed = ed.parent_contribution(500, "fixed")
    assert fresh < resumed < fixed            # ~1.7e-18 << 0.250 << 0.606
    assert resumed == pytest.approx(0.250376, abs=1e-6)
    # ...and a resumed ramp forgets far faster than fixed 0.999 in ESS terms is
    # false: resume retains MORE parent but averages MORE raw steps effectively.
    assert ed.effective_sample_size(500, "upb_ramped", step0=3000) > \
        ed.effective_sample_size(500, "fixed")


def test_shadow_restore_step_reset_kernel_identical_to_fresh():
    # train.py:540 path: same step sequence as a fresh fork, so every kernel
    # number matches (a); only the vector W0 multiplies differs (asserted via
    # the init label, not the numbers).
    for n in (100, 500, 4000):
        a = ed.kernel_weights(n, "upb_ramped", "parent_raw")
        c = ed.kernel_weights(n, "upb_ramped", "parent_shadow")
        assert c["parent"] == a["parent"]
        assert c["steps"] == a["steps"]
        assert c["init"] == "parent_shadow" and a["init"] == "parent_raw"


# --------------------------------------------------------------- sensitivity

def test_sensitivity_profile_last_step_weight():
    prof = ed.sensitivity_profile(500, "upb_ramped")
    assert prof[-1] == pytest.approx(1 - 501 / 510)     # 1 - d_500
    assert ed.sensitivity_profile(500, "fixed")[-1] == pytest.approx(0.001)
    assert ed.sensitivity_profile(500, "upb_ramped", step0=3000)[-1] == \
        pytest.approx(1 - 3501 / 3510)


def test_effective_window_none_when_parent_dominates():
    # Fixed 0.999 at N=500: parent alone is 0.606, so no raw-only window
    # reaches 90% mass.
    assert ed.effective_window(500, "fixed") is None
    w = ed.effective_window(500, "upb_ramped")
    assert w is not None and 0 < w < 500
    # the returned window really holds >= 90% and is minimal
    prof = ed.sensitivity_profile(500, "upb_ramped")
    assert sum(prof[-w:]) >= 0.90 > sum(prof[-(w - 1):]) if w > 1 else sum(prof[-1:]) >= 0.90


# ------------------------------------------------------------- mutation guards

def test_mutation_constant_decay_where_ramped_claimed_differs_materially():
    """Mutation: evaluate the fork with constant 0.999 but claim the UPB ramp.

    The parent contribution at N=500 must differ in the known direction by a
    huge magnitude — a diagnostics module that silently used the wrong rule
    would report a parent-dominated average as a parent-free one.
    """
    claimed_ramped = ed.parent_contribution(500, "upb_ramped")
    mutated_fixed = ed.parent_contribution(500, "fixed")
    assert mutated_fixed > claimed_ramped                 # direction
    assert claimed_ramped < 1e-15 < 0.5 < mutated_fixed   # magnitude ordering
    assert mutated_fixed / claimed_ramped > 1e17          # ~3.6e17x


def test_mutation_preincrement_index_changes_parent_materially():
    """Mutation: first_step_index=0 (pre-increment) instead of train.py's
    post-increment convention shifts the ramped parent at N=500 by ~10x."""
    correct = ed.parent_contribution(500, "upb_ramped", first_step_index=1)
    mutated = ed.parent_contribution(500, "upb_ramped", first_step_index=0)
    assert mutated != pytest.approx(correct, rel=1e-9, abs=0.0)
    assert mutated < correct
    assert correct / mutated == pytest.approx(10.0, rel=0.05)


def test_mutation_dropping_parent_from_ess_is_detected():
    """ESS must include the parent term: with fixed 0.999 at N=500 the parent
    carries 0.606 of the mass, so a steps-only ESS would overstate the
    effective averaging by orders of magnitude."""
    kern = ed.kernel_weights(500, "fixed")
    ess_all = ed.effective_sample_size(500, "fixed")
    ess_steps_only = 1.0 / sum(w * w for w in kern["steps"])
    assert ess_all == pytest.approx(2.717, rel=1e-3)
    assert ess_steps_only > 100 * ess_all


def test_unknown_rule_and_decay_range_rejected():
    with pytest.raises(ValueError):
        ed.kernel_weights(10, "no_such_rule")
    with pytest.raises(ValueError):
        ed.kernel_weights(10, lambda step: 1.5)
    with pytest.raises(ValueError):
        ed.kernel_weights(10, "upb_ramped", init="bogus_init")
    with pytest.raises(ValueError):
        ed.kernel_weights(-1, "upb_ramped")


# ------------------------------------------------------------------ receipt

def test_summarize_receipt_shape_and_scenario_c_equals_a():
    receipt = ed.summarize()
    assert receipt["schema"] == "upb-ema-kernel-diagnostics/1"
    assert receipt["convention"]["first_step_index"] == 1
    sc = receipt["scenarios"]
    assert set(sc) == {
        "a_upb_ramped_fresh_parent_raw",
        "b_fixed_fresh",
        "c_upb_ramped_shadow_restore_step_reset",
        "d_upb_ramped_true_resume_step0_3000",
    }
    for n in ("100", "500", "4000"):
        a = sc["a_upb_ramped_fresh_parent_raw"][n]
        c = sc["c_upb_ramped_shadow_restore_step_reset"][n]
        assert c["parent_contribution"] == a["parent_contribution"]
        assert c["effective_sample_size"] == a["effective_sample_size"]
        assert c["buckets"] == a["buckets"]
        assert c["init"] == "parent_shadow"
    d500 = sc["d_upb_ramped_true_resume_step0_3000"]["500"]
    assert d500["step0"] == 3000
    assert d500["parent_contribution"] == pytest.approx(0.250376, abs=1e-6)
    import json
    json.dumps(receipt)  # receipt must be JSON-serialisable

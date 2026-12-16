"""Pure tests for experiments/prosody/prefix_rollout.py.

No torch and no GPU: schedule planning/anchoring, paired-noise seed derivation,
trace/growth statistics, the F4 reading classifier (incl. the zero-horizon and
5-frame falsifiers), combo/sidecar/resume handling, aggregation and CLI
validation are tested with synthetic traces on the dev machine.  The lazy
torch/GPU loop is SMOKE_UNVERIFIED (see the module docstring) and is not
exercised here.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.prosody import prefix_rollout as pr

REPO = Path(__file__).resolve().parents[1]
T = 10


# --- module imports without torch ------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import prefix_rollout; "
            "assert 'torch' not in sys.modules, 'torch imported at module level'; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_torch_import_in_source():
    src = (REPO / "experiments/prosody/prefix_rollout.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch", "from upbn", "import upbn")), line


def test_help_runs():
    proc = subprocess.run([sys.executable, "experiments/prosody/prefix_rollout.py", "--help"],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--child", "--null-w2", "--null-ctrl2000", "--panel", "--out",
                 "--deltas", "--cfg", "--noise-seed", "--eos-threshold",
                 "--extra-frames", "--eos-countdown", "--stop-tolerance-frames"):
        assert flag in proc.stdout


# --- schedule planning / anchoring ------------------------------------------

def test_parse_deltas_canonical_and_refusals():
    assert pr.parse_deltas("1,3,8,20,T") == ("1", "3", "8", "20", "T")
    assert pr.parse_deltas(["03", "T", "0"]) == ("3", "T", "0")
    assert pr.DEFAULT_DELTAS == ("1", "3", "8", "20", "T")
    for bad in ("", "1,,x", "1,1", "T,T", "-1", "1.5", "full", "3,03"):
        with pytest.raises(ValueError):
            pr.parse_deltas(bad)


def test_resolve_delta_edges():
    assert pr.resolve_delta("1", 10) == {"requested": "1", "delta_eff": 1, "clamped": False, "is_full": False}
    assert pr.resolve_delta("0", 10)["delta_eff"] == 0
    assert pr.resolve_delta("T", 10) == {"requested": "T", "delta_eff": 10, "clamped": False, "is_full": True}
    # delta > T clamps to T and says so (never silently)
    assert pr.resolve_delta("20", 10) == {"requested": "20", "delta_eff": 10, "clamped": True, "is_full": True}
    assert pr.resolve_delta("10", 10)["is_full"] is True
    with pytest.raises(ValueError):
        pr.resolve_delta("x", 10)
    with pytest.raises(ValueError):
        pr.resolve_delta("1", 0)


def test_plan_schedule_end_anchoring():
    sched = pr.plan_schedule(10, "1,3,8,20,T")
    assert [s["delta_eff"] for s in sched] == [1, 3, 8, 10]  # 20 and T merge at eff=T
    by_eff = {s["delta_eff"]: s for s in sched}
    s1 = by_eff[1]
    assert s1["requested"] == ["1"] and s1["tf_frames"] == 9 and s1["free_frame_start"] == 9
    assert s1["free_frames"] == [9] and s1["terminal_step"] == 10 and s1["n_steps"] == 11
    s3 = by_eff[3]
    assert s3["free_frames"] == [7, 8, 9] and s3["tf_frames"] == 7
    s10 = by_eff[10]
    assert s10["requested"] == ["20", "T"] and s10["clamped"] is True and s10["is_full"] is True
    assert s10["tf_frames"] == 0 and s10["free_frames"] == list(range(10))
    assert all(s["free_frames"] == list(range(s["free_frame_start"], 10)) for s in sched)


def test_plan_schedule_zero_and_full():
    sched = pr.plan_schedule(4, "0,T")
    assert [s["delta_eff"] for s in sched] == [0, 4]
    assert sched[0]["free_frames"] == [] and sched[0]["tf_frames"] == 4 and sched[0]["is_full"] is False
    assert sched[1]["requested"] == ["T"] and sched[1]["clamped"] is False


# --- paired noise / flow-loss seeds ------------------------------------------

def test_paired_noise_seed_determinism_and_pairing():
    a = pr.paired_noise_seed(11, "a.wav", 7)
    assert a == pr.paired_noise_seed(11, "a.wav", 7)          # deterministic
    assert 0 <= a < 2 ** 63
    # pairing is by absolute frame: the same (base, filename, frame) seed is the
    # one every delta/generator uses for that frame -- there is no other input.
    assert a != pr.paired_noise_seed(11, "a.wav", 8)          # frame differs
    assert a != pr.paired_noise_seed(12, "a.wav", 7)          # base differs
    assert a != pr.paired_noise_seed(11, "b.wav", 7)          # item differs
    assert a != pr.paired_noise_seed(11, "a.wav", 7, stream="other")
    assert pr.paired_noise_seed("11", "a.wav", 0) == pr.paired_noise_seed(11, "a.wav", 0)


def test_paired_noise_seed_validation():
    with pytest.raises(ValueError):
        pr.paired_noise_seed(11, "a.wav", -1)
    with pytest.raises(ValueError):
        pr.paired_noise_seed(True, "a.wav", 0)
    with pytest.raises(ValueError):
        pr.paired_noise_seed(11, "  ", 0)
    with pytest.raises(ValueError):
        pr.paired_noise_seed(11, "a.wav", 0, stream="")


def test_flow_loss_seed_paired_across_evaluators():
    # No evaluator input exists: w2/child/ctrl losses on one hybrid share this seed.
    s = pr.flow_loss_seed(424242, "a.wav", "child", 8)
    assert s == pr.flow_loss_seed(424242, "a.wav", "child", 8)
    assert s != pr.flow_loss_seed(424242, "a.wav", "w2", 8)     # generator differs
    assert s != pr.flow_loss_seed(424242, "a.wav", "child", 3)  # delta differs
    assert s != pr.flow_loss_seed(424242, "a.wav", "GT", 0)
    assert 0 <= s < 2 ** 63


# --- trace summary: stop-time error, regions, falsifier inputs ----------------

CLEAN = [-5.0] * 10 + [0.5]      # T=10, stops at T (error 0), no earlier crossing
NO_EOS = [-5.0] * 11             # never crosses within the trace
LATE31 = [-5.0] * 31 + [0.5]     # hybrid 31, stop at 31: error +21 (late > tol 20)
CENSORED35 = [-5.0] * 36         # hybrid 35 = T+25, never crosses: censored


def test_countdown_stop_frame_semantics():
    assert pr.countdown_stop_frame(CLEAN) == 10          # countdown 1 == first crossing
    assert pr.countdown_stop_frame(NO_EOS) is None
    # countdown 3 arms at the first crossing and decrements every frame after,
    # completing 2 frames later even though later logits fall back below thr
    assert pr.countdown_stop_frame([-5.0] * 10 + [0.0, -5.0, -5.0], eos_countdown=3) == 12
    assert pr.countdown_stop_frame([-5.0] * 10 + [0.0, -5.0], eos_countdown=3) is None
    # strict > threshold: exactly -1.0 does not arm
    assert pr.countdown_stop_frame([-5.0] * 10 + [-1.0]) is None
    with pytest.raises(ValueError, match="eos_countdown"):
        pr.countdown_stop_frame(CLEAN, eos_countdown=0)


def test_summarize_clean_and_stop_time_error():
    s = pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=2)
    assert s["clean"] is True and s["broken"] is False and s["broken_at_end"] is False
    assert s["logit_at_end"] == 0.5 and s["end_margin"] == 1.5
    assert s["first_crossing_frame"] == 10 and s["stop_frame"] == 10 and s["stop_time_error"] == 0
    assert s["margin_at_stop"] == 1.5 and s["stop_time_error_censored"] is False
    assert s["crossing_region"] == "at_end" and s["hybrid_frames"] == 10


def test_summarize_late_stop():
    s = pr.summarize_rollout_trace(LATE31, n_frames=10, free_start=2)
    assert s["stop_frame"] == 31 and s["stop_time_error"] == 21
    assert s["late_stop"] is True and s["broken"] is True and s["clean"] is False
    assert s["broken_reasons"] == ["late_stop_beyond_tolerance"]
    assert s["margin_at_stop"] == 1.5
    assert s["end_margin"] == -4.0          # continuity: logit at T is still -5
    assert s["broken_at_end"] is True       # legacy criterion also trips here
    assert s["crossing_region"] == "extension" and s["hybrid_frames"] == 31
    # within tolerance: same trace shape with stop at T+3 is clean stop-time
    ok = pr.summarize_rollout_trace([-5.0] * 13 + [0.0], n_frames=10, free_start=9)
    assert ok["stop_time_error"] == 3 and ok["broken"] is False and ok["broken_at_end"] is True


def test_summarize_censored_is_not_zero_error():
    s = pr.summarize_rollout_trace(CENSORED35, n_frames=10, free_start=9)
    assert s["broken"] is True and s["first_crossing_frame"] is None
    assert s["stop_frame"] is None and s["stop_time_error"] is None
    assert s["stop_time_error_censored"] is True and s["margin_at_stop"] is None
    assert s["crossing_region"] is None and s["hybrid_frames"] == 35
    assert s["broken_reasons"] == ["stop_censored_at_cap"]


def test_summarize_early_crossing_regions_and_error():
    # crossing at step 5 with free_start=2 (delta=8): generated history already
    err = pr.summarize_rollout_trace([-5.0] * 5 + [0.0] + [-5.0] * 4 + [0.5],
                                     n_frames=10, free_start=2)
    assert err["first_crossing_frame"] == 5 and err["stop_frame"] == 5 and err["stop_time_error"] == -5
    assert err["crossing_region"] == "free_history" and err["broken"] is True
    assert err["premature_stop"] is True and err["broken_reasons"] == ["premature_stop_before_T"]
    # crossing at step 1 (still consuming GT history): tf_prefix
    tf = pr.summarize_rollout_trace([-5.0, 0.0] + [-5.0] * 8 + [0.5],
                                    n_frames=10, free_start=2)
    assert tf["crossing_region"] == "tf_prefix" and tf["stop_time_error"] == -9
    # step == free_start consumes the LAST GT frame: still tf_prefix
    edge = pr.summarize_rollout_trace([-5.0] * 2 + [0.0] + [-5.0] * 7 + [0.5],
                                       n_frames=10, free_start=2)
    assert edge["crossing_region"] == "tf_prefix"


def test_summarize_countdown_above_one():
    # crossing at T with countdown 3 completes at T+2: error +2, clean
    s = pr.summarize_rollout_trace([-5.0] * 10 + [0.0, -5.0, -5.0, -5.0],
                                   n_frames=10, free_start=9, eos_countdown=3)
    assert s["first_crossing_frame"] == 10 and s["stop_frame"] == 12
    assert s["stop_time_error"] == 2 and s["broken"] is False
    assert s["margin_at_stop"] == -4.0    # logit at the breaking frame, however low


def test_summarize_margin_legacy_vs_stop_broken_and_validation():
    # margin only affects the legacy at-end criterion, not stop-time broken
    s = pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=9, margin=2.0)
    assert s["eos_at_end_clean"] is False and s["broken_at_end"] is True
    assert s["broken"] is False and s["clean"] is True
    at_thr = pr.summarize_rollout_trace([-5.0] * 10 + [-1.0], n_frames=10, free_start=9)
    assert at_thr["first_crossing_frame"] is None and at_thr["stop_time_error_censored"] is True
    assert at_thr["broken"] is True  # censored
    with pytest.raises(ValueError, match="length"):
        pr.summarize_rollout_trace(CLEAN[:5], n_frames=10, free_start=9, hybrid_frames=10)
    with pytest.raises(ValueError, match="hybrid_frames"):
        pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=9, hybrid_frames=9)
    with pytest.raises(ValueError, match="free_start"):
        pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=11)
    with pytest.raises(ValueError, match="margin"):
        pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=9, margin=-1.0)
    with pytest.raises(ValueError, match="stop_tolerance"):
        pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=9, stop_tolerance=-1)
    with pytest.raises(ValueError, match="finite"):
        pr.summarize_rollout_trace([-5.0] * 10 + [float("nan")], n_frames=10, free_start=9)


def test_first_crossing_strict():
    assert pr.first_crossing([-2.0, -1.0, -0.5]) == 2
    assert pr.first_crossing([-2.0, -1.0]) is None
    assert pr.first_crossing([]) is None


# --- growth statistics --------------------------------------------------------

def test_segment_growth_synthetic():
    z = [1.0] * 6 + [2.0] * 5   # steps 0..10, T=10
    g = pr.segment_growth(z, n_frames=10, delta_eff=8)   # free_start=2
    assert g["mean_tf"] == 1.0
    assert g["mean_free"] == pytest.approx((1.0 * 3 + 2.0 * 5) / 8)
    assert g["growth"] == pytest.approx(0.625)
    assert g["terminal"] == 2.0 and g["n_tf_steps"] == 3 and g["n_free_steps"] == 8


def test_segment_growth_extended_trace():
    z = [1.0] * 6 + [2.0] * 26   # steps 0..31 (hybrid 31), T=10, delta=8 (free_start=2)
    g = pr.segment_growth(z, n_frames=10, delta_eff=8)
    assert g["mean_tf"] == 1.0
    assert g["mean_free"] == pytest.approx((3 * 1.0 + 26 * 2.0) / 29)
    assert g["growth"] == pytest.approx(55 / 29 - 1.0)
    assert g["terminal"] == 2.0 and g["last"] == 2.0 and g["n_free_steps"] == 29


def test_segment_growth_edges():
    z = [1.0] * 11
    full = pr.segment_growth(z, n_frames=10, delta_eff=10)   # delta=T: no TF reference
    assert full["mean_tf"] is None and full["growth"] is None and full["mean_free"] == 1.0
    zero = pr.segment_growth(z, n_frames=10, delta_eff=0)
    assert zero["mean_free"] is None and zero["growth"] is None and zero["mean_tf"] == 1.0
    clamp = pr.segment_growth(z, n_frames=10, delta_eff=10)
    assert clamp["n_free_steps"] == 10
    with pytest.raises(ValueError, match="exceeds"):
        pr.segment_growth(z, n_frames=10, delta_eff=11)
    with pytest.raises(ValueError, match="length"):
        pr.segment_growth(z[:5], n_frames=10, delta_eff=3)


def test_delta_lp_curve():
    curve = pr.delta_lp_curve(2.0, {1: 2.1, 8: 2.7, 10: 3.0})
    assert curve == {1: pytest.approx(0.1), 8: pytest.approx(0.7), 10: pytest.approx(1.0)}
    with pytest.raises(ValueError):
        pr.delta_lp_curve(2.0, {})
    with pytest.raises(ValueError):
        pr.delta_lp_curve(float("inf"), {1: 2.0})
    with pytest.raises(ValueError):
        pr.delta_lp_curve(2.0, {1: float("nan")})


# --- F4 classifier (stop-time) ---------------------------------------------------

DELTAS = [1, 3, 8, 20, 47]


def stop_map(child_err=None, w2_err=None, ctrl_err=None, extra=(), deltas=DELTAS):
    """Stop-error map, all zeros (stop exactly at T) except the listed cells.
    ``*_err`` are {delta: error|None} for the own-rollout diagonal; ``extra``
    holds explicit (generator, evaluator, delta, error) entries."""
    m = {g: {e: {d: 0 for d in deltas} for e in pr.MODELS} for g in pr.MODELS}
    for gen, errs in (("child", child_err), ("w2", w2_err), ("ctrl2000", ctrl_err)):
        for d, err in (errs or {}).items():
            m[gen][gen][d] = err
    for (g, e, d, err) in extra:
        m[g][e][d] = err
    return m


BASE_STOP = {"child": 0, "w2": 0, "ctrl2000": 0}
CENS = None  # censored stop-time error


@pytest.mark.parametrize("stop_errors,baseline,label", [
    # baseline stop-time failure precedes any rollout reading
    (stop_map(child_err={1: -5}), {**BASE_STOP, "child": CENS}, "BASELINE_TF_FAILURE"),
    # falsifier 1 (zero-horizon): child censored at delta=1, nulls stop near T
    (stop_map(child_err={1: CENS, 3: CENS, 8: CENS, 20: CENS, 47: CENS}), BASE_STOP,
     "ZERO_HORIZON_FAILURE_AT_DELTA1"),
    # zero-horizon via late stop at delta=1 (error 45 > tolerance 20)
    (stop_map(child_err={1: 45}), None, "ZERO_HORIZON_FAILURE_AT_DELTA1"),
    # zero-horizon via premature stop at delta=1
    (stop_map(child_err={1: -1}), None, "ZERO_HORIZON_FAILURE_AT_DELTA1"),
    # delta=1 harness sanity fails: a null is also censored at delta=1 -> shared
    (stop_map(child_err={1: CENS}, w2_err={1: CENS}), BASE_STOP, "SHARED_HORIZON_EFFECT"),
    (stop_map(child_err={1: 45}, ctrl_err={1: -3}), None, "SHARED_HORIZON_EFFECT"),
    # falsifier 2: first failure at delta=3 (<=5), nulls clean there
    (stop_map(child_err={3: CENS, 8: CENS, 20: CENS, 47: CENS}), BASE_STOP, "EARLY_FAILURE_BY_5"),
    (stop_map(child_err={3: -2, 8: 30}), BASE_STOP, "EARLY_FAILURE_BY_5"),
    # horizon-dependent child-specific: clean <=5, fails >=8, nulls clean
    (stop_map(child_err={8: CENS, 20: CENS, 47: CENS}), BASE_STOP,
     "HORIZON_DEPENDENT_CHILD_SPECIFIC"),
    (stop_map(child_err={8: 21, 20: 25, 47: CENS}, extra=(("child", "w2", 8, CENS),)), BASE_STOP,
     "HORIZON_DEPENDENT_CHILD_SPECIFIC"),
    # late but within tolerance (error 15 <= 20) is NOT a failure
    (stop_map(child_err={8: 15, 20: 15, 47: 20}), BASE_STOP, "NO_ROLLOUT_FAILURE"),
    # shared: a null also fails at the first child-failure delta
    (stop_map(child_err={8: CENS, 20: CENS, 47: CENS}, w2_err={8: CENS}), BASE_STOP,
     "SHARED_HORIZON_EFFECT"),
    (stop_map(child_err={20: CENS, 47: CENS}, ctrl_err={20: 30}), BASE_STOP, "SHARED_HORIZON_EFFECT"),
    # shared: child evaluator fails on a null rollout at that delta
    (stop_map(child_err={8: CENS, 20: CENS, 47: CENS}, extra=(("w2", "child", 8, CENS),)), None,
     "SHARED_HORIZON_EFFECT"),
    # no failure anywhere
    (stop_map(), BASE_STOP, "NO_ROLLOUT_FAILURE"),
    (stop_map(), None, "NO_ROLLOUT_FAILURE"),
    # non-monotone after a late first failure
    (stop_map(child_err={8: CENS, 47: CENS}), BASE_STOP, "INCONCLUSIVE"),
])
def test_classifier_truth_table(stop_errors, baseline, label):
    out = pr.classify_rollout(stop_errors, baseline_stop_errors=baseline)
    assert out["label"] == label
    assert out["reasons"]


def test_classifier_flags_onset_kind_and_parent():
    out = pr.classify_rollout(
        stop_map(child_err={8: CENS, 20: CENS, 47: CENS},
                 extra=(("child", "w2", 8, CENS), ("child", "w2", 20, CENS))),
        baseline_stop_errors=BASE_STOP,
        delta_lp={"child": {8: 0.7}, "w2": {8: 0.0}, "ctrl2000": {8: 0.1}})
    d = out["derived"]
    assert d["child_first_failure_delta"] == 8 and d["child_first_failure_kind"] == "censored"
    # default grid observes 3 then 8: onset vs the 5-frame falsifier is unresolved
    assert d["onset_vs_5"] == "unresolved_between_3_and_8"
    assert d["parent_failing_on_child_roll_at_first_failure"] is True
    assert d["null_self_failing_at_first_failure"] is False
    assert d["nulls_near_clean_at_delta1"] is True
    assert out["flags"]["lp_growth_at_first_failure"] == {"child": 0.7, "w2": 0.0, "ctrl2000": 0.1}
    assert any("parent (W2) evaluator also stop-time-fails" in r for r in out["reasons"])


def test_classifier_zero_horizon_kinds():
    for err, kind in ((None, "censored"), (-4, "premature"), (45, "late")):
        m = stop_map(child_err={1: err}, w2_err={1: 2}, ctrl_err={1: 0})
        out = pr.classify_rollout(m, baseline_stop_errors=BASE_STOP)
        assert out["label"] == "ZERO_HORIZON_FAILURE_AT_DELTA1"
        assert out["derived"]["child_first_failure_kind"] == kind


def test_classifier_onset_resolved_with_delta5_grid():
    deltas = [1, 3, 5, 8]
    out = pr.classify_rollout(stop_map(child_err={5: CENS, 8: CENS}, deltas=deltas))
    assert out["label"] == "EARLY_FAILURE_BY_5" and out["derived"]["onset_vs_5"] == "at_or_before_5"
    out2 = pr.classify_rollout(stop_map(child_err={8: CENS}, deltas=deltas))
    assert out2["label"] == "HORIZON_DEPENDENT_CHILD_SPECIFIC"
    assert out2["derived"]["onset_vs_5"] == "after_5"


def test_classifier_grid_without_small_deltas_is_inconclusive():
    out = pr.classify_rollout(stop_map(child_err={8: CENS, 20: CENS}, deltas=[8, 20]))
    assert out["label"] == "INCONCLUSIVE"
    assert out["derived"]["onset_vs_5"] == "unobserved_at_or_before_5"
    assert out["derived"]["nulls_near_clean_at_delta1"] is None


def test_classifier_mutation_swap_child_null_labels_flips_reading():
    """Swapping child and W2 labels (both indices) flips the reading: the new
    'child' is the old W2, whose own stop errors were clean."""
    orig = stop_map(child_err={8: CENS, 20: CENS, 47: CENS})
    assert pr.classify_rollout(orig, baseline_stop_errors=BASE_STOP)["label"] == \
        "HORIZON_DEPENDENT_CHILD_SPECIFIC"
    swap = {"child": "w2", "w2": "child", "ctrl2000": "ctrl2000"}
    swapped = {g: {e: dict(orig[swap[g]][swap[e]]) for e in pr.MODELS} for g in pr.MODELS}
    assert pr.classify_rollout(swapped, baseline_stop_errors=BASE_STOP)["label"] == \
        "NO_ROLLOUT_FAILURE"
    orig0 = stop_map(child_err={1: CENS, 3: CENS, 8: CENS, 20: CENS, 47: CENS},
                     w2_err={1: 2}, ctrl_err={1: 1})
    swapped0 = {g: {e: dict(orig0[swap[g]][swap[e]]) for e in pr.MODELS} for g in pr.MODELS}
    assert pr.classify_rollout(orig0)["label"] == "ZERO_HORIZON_FAILURE_AT_DELTA1"
    assert pr.classify_rollout(swapped0)["label"] == "NO_ROLLOUT_FAILURE"


def test_classifier_validation():
    with pytest.raises(ValueError, match="missing or"):
        pr.classify_rollout({"child": {"child": {1: 0}}})
    bad = stop_map()
    bad["child"]["child"][3] = True
    with pytest.raises(ValueError, match="int stop-time error or None"):
        pr.classify_rollout(bad)
    bad2 = stop_map()
    bad2["child"]["child"][3] = 1.5
    with pytest.raises(ValueError, match="int stop-time error or None"):
        pr.classify_rollout(bad2)
    mismatch = stop_map()
    del mismatch["w2"]["w2"][47]
    with pytest.raises(ValueError, match="delta sets disagree"):
        pr.classify_rollout(mismatch)
    with pytest.raises(ValueError, match="no 'ctrl2000' cell"):
        pr.classify_rollout(stop_map(), baseline_stop_errors={"child": 0, "w2": 0})
    with pytest.raises(ValueError, match="delta_eff"):
        pr.classify_rollout(stop_map(deltas=[0, 1]))  # 0 belongs in baseline_stop_errors
    with pytest.raises(ValueError, match="stop_tolerance"):
        pr.classify_rollout(stop_map(), stop_tolerance=-1)


# --- panel / manifest ----------------------------------------------------------

def make_panel_rows(tmp_path, items=("b.wav", "a.wav")):
    rows = []
    for fn in items:
        gt = tmp_path / f"gt_{fn}"; gt.write_bytes(b"gt")
        prompt = tmp_path / f"prompt_{fn}"; prompt.write_bytes(b"p")
        rows.append({"filename": fn, "language": "fr", "ipa": "i p a",
                     "audio": str(gt), "prompt_audio": str(prompt), "speaker": "spk"})
    return rows


def test_manifest_sorted_and_refusals(tmp_path):
    rows = make_panel_rows(tmp_path)
    entries = pr.build_item_manifest(rows, "1,3,T")
    assert [e["filename"] for e in entries] == ["a.wav", "b.wav"]
    assert entries[0]["deltas"] == ("1", "3", "T") and entries[0]["language"] == "fr"
    with pytest.raises(ValueError, match="duplicate panel filename"):
        pr.build_item_manifest(rows + [dict(rows[0])], "1")
    with pytest.raises(ValueError, match="no non-empty 'prompt_audio'"):
        pr.build_item_manifest([{**rows[0], "prompt_audio": " "}], "1")
    with pytest.raises(ValueError, match="delta"):
        pr.build_item_manifest(rows, "bogus")


def test_load_panel_rows_refusals(tmp_path):
    good = tmp_path / "panel.jsonl"
    good.write_text('{"filename": "a"}\n\n{"filename": "b"}\n')
    assert [r["filename"] for r in pr.load_panel_rows(good)] == ["a", "b"]
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"filename": "a"}\n{"filename": "a"}\n')
    with pytest.raises(ValueError, match="duplicate panel filename"):
        pr.load_panel_rows(dup)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"filename": "a"}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        pr.load_panel_rows(bad)


def test_item_plan_and_expected_keys(tmp_path):
    rows = make_panel_rows(tmp_path, ("a.wav",))
    entry = pr.build_item_manifest(rows, "1,3,8,20,T")[0]
    plan = pr.build_item_plan(entry, 10, entry["deltas"])
    keys = pr.expected_record_keys(plan)
    # 3 baselines + 3 gen x 3 eval x 4 effs (1,3,8,10)
    assert len(keys) == 3 + 9 * 4
    assert ("a.wav", "GT", "w2", 0) in keys
    assert ("a.wav", "child", "ctrl2000", 10) in keys
    assert len(set(keys)) == len(keys)


# --- combo records / sidecar ----------------------------------------------------

EXTRA = 25  # fixture --extra-frames (censored hybrids have length T+EXTRA)


def rollout_rec(plan, gen, ev, eff, *, ev_trace=None, flow=1.0, requested=None,
                clamped=False, is_full=False, fp=None, hybrid=10,
                gen_trace=None, gen_stop=10, censored=False, extra=EXTRA):
    sched = {int(s["delta_eff"]): s for s in plan["schedule"]}[eff]
    rec = {"record_schema": pr.RECORD_SCHEMA, "kind": "rollout",
           "filename": plan["filename"], "generator": gen, "evaluator": ev,
           "delta_eff": eff, "delta_requested": requested or list(sched["requested"]),
           "delta_clamped": clamped if requested is not None else bool(sched["clamped"]),
           "is_full": is_full if requested is not None else bool(sched["is_full"]),
           "n_frames": plan["n_frames"], "hybrid_frames": hybrid, "extra_frames": extra,
           "eos_countdown": 1, "eos_threshold": -1.0,
           "rollout_stop_frame": gen_stop, "rollout_censored": censored,
           "flow_loss": flow, "eos_loss": 0.25,
           "eos_trace_cond": list(ev_trace if ev_trace is not None else CLEAN),
           "rollout_eos_trace": list(gen_trace if gen_trace is not None else CLEAN),
           "rollout_z_norm": [1.0] * 6 + [2.0] * (hybrid - 5),
           "rollout_x_lat_norm": [0.5] * (hybrid + 1),
           "paired_noise_base_seed": 11,
           "flow_loss_seed": pr.flow_loss_seed(424242, plan["filename"], gen, eff)}
    if fp:
        rec["config_fingerprint"] = fp
    return rec


def baseline_rec(plan, ev, *, flow=1.0, fp=None, trace=None):
    rec = {"record_schema": pr.RECORD_SCHEMA, "kind": "baseline",
           "filename": plan["filename"], "generator": "GT", "evaluator": ev,
           "delta_eff": 0, "n_frames": plan["n_frames"], "flow_loss": flow, "eos_loss": 0.25,
           "eos_trace_cond": list(trace if trace is not None else CLEAN)}
    if fp:
        rec["config_fingerprint"] = fp
    return rec


def make_plan(tmp_path, deltas="1,3,8,20,T", t=T):
    rows = make_panel_rows(tmp_path, ("a.wav",))
    entry = pr.build_item_manifest(rows, deltas)[0]
    return pr.build_item_plan(entry, t, entry["deltas"])


def all_records(plan, *, child_late=(8, 10), child_censored=(),
                parent_censored_on_child=(8,), fp="fp1"):
    """Complete synthetic v2 record set.

    Default hybrid: length T, generator+every evaluator stop at T (error 0).
    Child-generator hybrid at ``child_late`` deltas: length 31, error +21
    (late beyond tolerance 20); the W2 evaluator copy is censored there when
    the delta is in ``parent_censored_on_child``.  Child-generator hybrid at
    ``child_censored`` deltas: length T+EXTRA, censored for every evaluator."""
    recs = []
    base_flow = {"child": 1.5, "w2": 2.0, "ctrl2000": 1.6}
    for e in pr.MODELS:
        recs.append(baseline_rec(plan, e, flow=base_flow[e], fp=fp))
    t = int(plan["n_frames"])
    for sched in plan["schedule"]:
        eff = int(sched["delta_eff"])
        for g in pr.MODELS:
            flow_w2 = 2.0 + (0.1 * eff if g == "child" else 0.0)
            if g == "child" and eff in child_censored:
                hybrid, gen_stop, censored = t + EXTRA, None, True
                gen_trace = [-5.0] * (hybrid + 1)
            elif g == "child" and eff in child_late:
                hybrid, gen_stop, censored = 31, 31, False
                gen_trace = [-5.0] * 31 + [0.5]
            else:
                hybrid, gen_stop, censored = t, t, False
                gen_trace = list(CLEAN)
            for e in pr.MODELS:
                if g == "child" and eff in child_censored:
                    ev_trace = [-5.0] * (hybrid + 1)
                elif g == "child" and eff in child_late and e == "w2" \
                        and eff in parent_censored_on_child:
                    ev_trace = [-5.0] * (hybrid + 1)
                elif hybrid == t:
                    ev_trace = list(CLEAN)
                else:
                    ev_trace = [-5.0] * hybrid + [0.5]
                flow = flow_w2 if e == "w2" else 1.0
                recs.append(rollout_rec(plan, g, e, eff, ev_trace=ev_trace,
                                        gen_trace=gen_trace, hybrid=hybrid,
                                        gen_stop=gen_stop, censored=censored,
                                        flow=flow, fp=fp))
    return recs


def test_validate_combo_record_kinds():
    # build plan without fs panel files: build_item_plan only needs the entry dict
    entry = {"filename": "a.wav", "language": "fr", "deltas": ("1", "3", "8", "20", "T"), "row": {}}
    plan = pr.build_item_plan(entry, 10, entry["deltas"])
    r = pr.validate_combo_record(rollout_rec(plan, "child", "w2", 8))
    assert r["kind"] == "rollout" and r["delta_eff"] == 8 and len(r["rollout_eos_trace"]) == 11
    b = pr.validate_combo_record(baseline_rec(plan, "w2"))
    assert b["generator"] == "GT" and b["delta_requested"] == ["0"]
    assert "rollout_eos_trace" not in b
    # baseline carrying rollout traces is ambiguous and refused
    bad = baseline_rec(plan, "w2"); bad["rollout_eos_trace"] = CLEAN
    with pytest.raises(ValueError, match="must not carry rollout"):
        pr.validate_combo_record(bad)
    bad2 = rollout_rec(plan, "child", "w2", 8); bad2["rollout_z_norm"] = [1.0] * 5
    with pytest.raises(ValueError, match="rollout_z_norm.*length"):
        pr.validate_combo_record(bad2)
    bad3 = rollout_rec(plan, "GT", "w2", 8)
    with pytest.raises(ValueError, match="generator must be one of"):
        pr.validate_combo_record(bad3)
    bad4 = baseline_rec(plan, "w2"); bad4["delta_eff"] = 3
    with pytest.raises(ValueError, match="delta_eff must be 0"):
        pr.validate_combo_record(bad4)
    bad5 = rollout_rec(plan, "child", "w2", 8, requested=["x"])
    with pytest.raises(ValueError, match="delta token"):
        pr.validate_combo_record(bad5)
    bad6 = rollout_rec(plan, "child", "w2", 8); bad6["is_full"] = 1
    with pytest.raises(ValueError, match="must be a boolean"):
        pr.validate_combo_record(bad6)
    # schema v2 is mandatory: v1 records (no record_schema, or /1) are refused
    v1 = rollout_rec(plan, "child", "w2", 8); del v1["record_schema"]
    with pytest.raises(ValueError, match="record_schema"):
        pr.validate_combo_record(v1)
    v1b = rollout_rec(plan, "child", "w2", 8); v1b["record_schema"] = "upb-prefix-rollout-record/1"
    with pytest.raises(ValueError, match="record_schema"):
        pr.validate_combo_record(v1b)
    # tampered generator stop frame fails the recomputation check
    bad_stop = rollout_rec(plan, "child", "w2", 8); bad_stop["rollout_stop_frame"] = 9
    with pytest.raises(ValueError, match="does not match"):
        pr.validate_combo_record(bad_stop)
    # censored record: hybrid must be exactly T+extra, traces length hybrid+1
    cens = rollout_rec(plan, "child", "child", 1, hybrid=35, gen_stop=None, censored=True,
                       gen_trace=[-5.0] * 36, ev_trace=[-5.0] * 36)
    out = pr.validate_combo_record(cens)
    assert out["rollout_censored"] is True and out["hybrid_frames"] == 35
    bad_cens = rollout_rec(plan, "child", "child", 1, hybrid=10, gen_stop=None, censored=True,
                           gen_trace=[-5.0] * 11, ev_trace=[-5.0] * 11)
    with pytest.raises(ValueError, match="censored hybrid_frames"):
        pr.validate_combo_record(bad_cens)
    # late-stop record: stop == hybrid > T
    late = rollout_rec(plan, "child", "child", 8, hybrid=31, gen_stop=31,
                       gen_trace=[-5.0] * 31 + [0.5], ev_trace=[-5.0] * 31 + [0.5])
    assert pr.validate_combo_record(late)["rollout_stop_frame"] == 31
    bad_late = rollout_rec(plan, "child", "child", 8, hybrid=31, gen_stop=30,
                           gen_trace=[-5.0] * 31 + [0.5], ev_trace=[-5.0] * 31 + [0.5])
    with pytest.raises(ValueError, match="stop_frame"):
        pr.validate_combo_record(bad_late)


def test_sidecar_append_load_and_torn_tail(tmp_path):
    plan = make_plan(tmp_path)
    sidecar = tmp_path / "out.items.jsonl"
    recs = all_records(plan)[:5]
    for r in recs:
        pr.append_combo_record(sidecar, r)
    loaded, torn = pr.load_combo_records_jsonl(sidecar)
    assert loaded == [pr.validate_combo_record(r) for r in recs]
    assert torn is False
    with sidecar.open("a") as f:
        f.write('{"kind": "rollout", "filen')  # killed mid-write
    loaded2, torn2 = pr.load_combo_records_jsonl(sidecar)
    assert torn2 is True and len(loaded2) == 5
    pr.rewrite_combo_records(sidecar, loaded2)
    loaded3, torn3 = pr.load_combo_records_jsonl(sidecar)
    assert torn3 is False and len(loaded3) == 5


def test_sidecar_corrupt_middle_line_fails_closed(tmp_path):
    plan = make_plan(tmp_path)
    sidecar = tmp_path / "out.items.jsonl"
    good = json.dumps(baseline_rec(plan, "w2"))
    sidecar.write_text(good + "\nnot json\n" + good + "\n")
    with pytest.raises(ValueError, match="invalid combo record on line 2"):
        pr.load_combo_records_jsonl(sidecar)


def test_validate_resume_records(tmp_path):
    plan = make_plan(tmp_path)
    recs = all_records(plan, fp="fp1")
    done = pr.validate_resume_records([plan], recs, config_fingerprint_value="fp1")
    assert len(done) == 3 + 9 * 4
    with pytest.raises(ValueError, match="config fingerprint"):
        pr.validate_resume_records([plan], recs, config_fingerprint_value="fp2")
    # tampered requested tokens for a scheduled delta fail closed
    bad = [dict(r) for r in recs]
    for r in bad:
        if r["kind"] == "rollout" and r["delta_eff"] == 8:
            r["delta_requested"] = ["8", "T"]
            break
    with pytest.raises(ValueError, match="schedule mismatch"):
        pr.validate_resume_records([plan], bad, config_fingerprint_value="fp1")
    with pytest.raises(ValueError, match="duplicate sidecar"):
        pr.validate_resume_records([plan], recs + [dict(recs[0])], config_fingerprint_value="fp1")
    u = baseline_rec(plan, "w2", fp="fp1"); u["filename"] = "zzz.wav"
    with pytest.raises(ValueError, match="unknown combo"):
        pr.validate_resume_records([plan], [u], config_fingerprint_value="fp1")


def test_config_fingerprint():
    a = pr.config_fingerprint({"weights": "ema", "deltas": ["1", "T"]})
    b = pr.config_fingerprint({"deltas": ["1", "T"], "weights": "ema"})
    assert a == b
    assert a != pr.config_fingerprint({"weights": "raw", "deltas": ["1", "T"]})


# --- aggregation ------------------------------------------------------------------

def test_aggregate_horizon_case(tmp_path):
    plan = make_plan(tmp_path)
    records = pr.aggregate_records([plan], all_records(plan))
    assert len(records) == 1
    rec = records[0]
    assert rec["classification"]["label"] == "HORIZON_DEPENDENT_CHILD_SPECIFIC"
    assert rec["classification"]["derived"]["child_first_failure_delta"] == 8
    assert rec["classification"]["derived"]["parent_failing_on_child_roll_at_first_failure"] is True
    assert rec["classification"]["derived"]["child_first_failure_kind"] == "late"
    # deltaLp: W2 baseline 2.0; child@8 hybrid W2 flow 2.8 -> growth 0.8
    assert rec["delta_lp"]["child"]["8"] == pytest.approx(0.8)
    assert rec["delta_lp"]["w2"]["8"] == pytest.approx(0.0)
    assert rec["rolls"]["child"]["8"]["lp_under_w2"] == pytest.approx(2.8)
    # norm growth for delta=8 (free_start=2, extended hybrid 31) and cursor absent
    zg = rec["rolls"]["child"]["8"]["z_norm_growth"]
    assert zg["growth"] == pytest.approx(55 / 29 - 1.0)
    assert rec["rolls"]["child"]["8"]["cursor_growth"] is None
    # stop-time: child-own @8 stops late (31 -> error +21); W2 copy censored
    cell = rec["rolls"]["child"]["8"]["evaluators"]["child"]
    assert cell["stop_time_error"] == 21 and cell["stop_time_error_censored"] is False
    assert cell["stop_frame"] == 31 and cell["margin_at_stop"] == 1.5
    assert cell["eos_summary"]["end_margin"] == -4.0   # continuity field at T
    assert cell["eos_summary"]["broken_at_end"] is True
    assert rec["rolls"]["child"]["8"]["evaluators"]["w2"]["stop_time_error"] is None
    assert rec["rolls"]["child"]["8"]["generator_stop_frame"] == 31
    assert rec["rolls"]["child"]["8"]["hybrid_frames"] == 31
    assert rec["rolls"]["child"]["8"]["rollout_stop_time_error"] == 21
    assert rec["stop_errors"]["child"]["child"]["8"] == 21
    assert rec["stop_censored"]["child"]["w2"]["8"] is True
    assert rec["broken"]["child"]["child"] == {"1": False, "3": False, "8": True, "10": True}
    assert rec["baseline_broken"] == {"child": False, "w2": False, "ctrl2000": False}
    # full-delta cell records the clamp merge
    assert rec["rolls"]["child"]["10"]["requested"] == ["20", "T"]
    assert rec["rolls"]["child"]["10"]["clamped"] is True


def test_aggregate_zero_horizon_and_baseline_case(tmp_path):
    plan = make_plan(tmp_path)
    # child censored at every delta (hybrid T+EXTRA); nulls stop at T -> zero-horizon
    recs0 = all_records(plan, child_late=(), child_censored=(1, 3, 8, 10),
                        parent_censored_on_child=())
    rec0 = pr.aggregate_records([plan], recs0)[0]
    assert rec0["classification"]["label"] == "ZERO_HORIZON_FAILURE_AT_DELTA1"
    assert rec0["classification"]["derived"]["child_first_failure_kind"] == "censored"
    assert rec0["classification"]["derived"]["nulls_near_clean_at_delta1"] is True
    assert rec0["rolls"]["child"]["1"]["hybrid_frames"] == 35
    assert rec0["rolls"]["child"]["1"]["generator_censored"] is True
    assert rec0["stop_errors"]["child"]["child"]["1"] is None
    # baseline censored on GT for child: no rollout reading is attributable
    recs_b = all_records(plan, child_late=(1,), parent_censored_on_child=())
    for r in recs_b:
        if r["kind"] == "baseline" and r["evaluator"] == "child":
            r["eos_trace_cond"] = list(NO_EOS)
    rec_b = pr.aggregate_records([plan], recs_b)[0]
    assert rec_b["classification"]["label"] == "BASELINE_TF_FAILURE"
    assert rec_b["baseline_stop_errors"]["child"] is None


def test_aggregate_refusals(tmp_path):
    plan = make_plan(tmp_path)
    recs = all_records(plan)
    with pytest.raises(ValueError, match="missing combo records"):
        pr.aggregate_records([plan], recs[:-1])
    with pytest.raises(ValueError, match="duplicate combo"):
        pr.aggregate_records([plan], recs + [dict(recs[0])])
    # generator traces must agree across evaluator copies (this tamper keeps the
    # recomputed stop consistent, so only the cross-copy check can catch it)
    bad = [dict(r) for r in recs]
    for r in bad:
        if r["kind"] == "rollout" and r["generator"] == "child" and r["evaluator"] == "w2" and r["delta_eff"] == 3:
            r["rollout_eos_trace"] = [-5.0] * 10 + [0.0]
    with pytest.raises(ValueError, match="disagree across evaluators"):
        pr.aggregate_records([plan], bad)
    # schedule tamper
    bad2 = [dict(r) for r in recs]
    for r in bad2:
        if r["kind"] == "rollout" and r["delta_eff"] == 10:
            r["delta_requested"] = ["T"]
            break
    with pytest.raises(ValueError, match="schedule mismatch"):
        pr.aggregate_records([plan], bad2)
    # unknown item
    u = baseline_rec(plan, "w2"); u["filename"] = "zzz.wav"
    with pytest.raises(ValueError, match="unknown item"):
        pr.aggregate_records([plan], recs + [u])


def test_summarize_items(tmp_path):
    plan_a = make_plan(tmp_path)
    rec_a = pr.aggregate_records([plan_a], all_records(plan_a))[0]
    # second item, different filename/language, no failure
    rows = make_panel_rows(tmp_path, ("b.wav",))
    entry_b = pr.build_item_manifest(rows, "1,3,8,20,T")[0]
    entry_b["row"]["language"] = "en"
    plan_b = pr.build_item_plan(entry_b, 10, entry_b["deltas"])
    rec_b = pr.aggregate_records([plan_b], all_records(plan_b, child_late=(), child_censored=(),
                                                       parent_censored_on_child=()))[0]
    summary = pr.summarize_items([rec_a, rec_b])
    assert summary["total"] == 2
    assert summary["by_label"]["HORIZON_DEPENDENT_CHILD_SPECIFIC"] == 1
    assert summary["by_label"]["NO_ROLLOUT_FAILURE"] == 1
    assert summary["by_label"]["ZERO_HORIZON_FAILURE_AT_DELTA1"] == 0  # zero-filled
    assert summary["broken_counts"]["child"]["child"]["8"] == 1
    assert summary["stop_error_mean"]["child"]["child"]["8"] == pytest.approx(10.5)  # (21 + 0) / 2
    assert summary["censored_counts"]["child"]["w2"]["8"] == 1
    assert summary["delta_lp_mean"]["child"]["8"] == pytest.approx(0.8)  # both fixtures grow Lp by 0.8 at delta=8
    assert summary["child_own_end_margin_mean"]["1"] == pytest.approx(1.5)


# --- CLI validation (must fail closed pre-torch) ---------------------------------

def cli_argv(tmp_path, **over):
    rows = make_panel_rows(tmp_path, ("a.wav",))
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ckpts = {}
    for name in ("child", "w2", "ctrl"):
        p = tmp_path / f"{name}.pt"; p.write_bytes(b"x"); ckpts[name] = p
    model_dir = tmp_path / "model"; model_dir.mkdir(exist_ok=True)
    pocket = tmp_path / "pocket"; pocket.mkdir(exist_ok=True)
    argv = ["--child", str(ckpts["child"]), "--null-w2", str(ckpts["w2"]),
            "--null-ctrl2000", str(ckpts["ctrl"]), "--panel", str(panel),
            "--model-dir", str(model_dir), "--pocket-root", str(pocket),
            "--out", str(tmp_path / "out.json")]
    for k, v in over.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return argv


def _assert_cli_fails(argv, tmp_path):
    with pytest.raises(SystemExit) as exc:
        pr.main(argv)
    assert exc.value.code != 0
    assert not (tmp_path / "out.json").exists()
    assert not (tmp_path / "out.items.jsonl").exists()


def test_cli_missing_required_args():
    with pytest.raises(SystemExit) as exc:
        pr.main([])
    assert exc.value.code == 2


@pytest.mark.parametrize("mutation", [
    lambda argv, p: argv.__setitem__(argv.index("--child") + 1, argv[argv.index("--null-w2") + 1]),
    lambda argv, p: argv.__setitem__(argv.index("--null-ctrl2000") + 1, argv[argv.index("--child") + 1]),
    lambda argv, p: argv.extend(["--deltas", "1,x"]),
    lambda argv, p: argv.extend(["--deltas", "1,1"]),
    lambda argv, p: argv.extend(["--cfg", "-1"]),
    lambda argv, p: argv.extend(["--cfg", "inf"]),
    lambda argv, p: argv.extend(["--temp", "nan"]),
    lambda argv, p: argv.extend(["--temp", "-0.3"]),
    lambda argv, p: argv.extend(["--margin", "-1"]),
    lambda argv, p: argv.extend(["--n-steps", "0"]),
    lambda argv, p: argv.extend(["--fbm", "0"]),
    lambda argv, p: argv.extend(["--max-items", "-1"]),
    lambda argv, p: argv.extend(["--extra-frames", "-1"]),
    lambda argv, p: argv.extend(["--eos-countdown", "0"]),
    lambda argv, p: argv.extend(["--stop-tolerance-frames", "-1"]),
    lambda argv, p: argv.__setitem__(argv.index("--panel") + 1, "/nonexistent/panel.jsonl"),
    lambda argv, p: argv.__setitem__(argv.index("--child") + 1, "/nonexistent/child.pt"),
])
def test_cli_validation_errors_fail_closed(tmp_path, mutation):
    argv = cli_argv(tmp_path)
    mutation(argv, tmp_path)
    _assert_cli_fails(argv, tmp_path)


def test_cli_refuses_existing_out(tmp_path):
    argv = cli_argv(tmp_path)
    (tmp_path / "out.json").write_text("previous report")
    with pytest.raises(SystemExit) as exc:
        pr.main(argv)
    assert exc.value.code != 0
    assert (tmp_path / "out.json").read_text() == "previous report"


def test_cli_missing_gt_or_prompt_fails_closed(tmp_path):
    argv = cli_argv(tmp_path)
    (tmp_path / "gt_a.wav").unlink()
    _assert_cli_fails(argv, tmp_path)
    argv2 = cli_argv(tmp_path)
    (tmp_path / "prompt_a.wav").unlink()
    _assert_cli_fails(argv2, tmp_path)


def test_preflight_ok_and_max_items(tmp_path):
    argv = cli_argv(tmp_path, max_items=1)
    parser = pr.build_parser()
    a = parser.parse_args(argv)
    entries, sidecar = pr._preflight(parser, a)
    assert [e["filename"] for e in entries] == ["a.wav"]
    assert sidecar.name == "out.items.jsonl"
    assert a.deltas == pr.DEFAULT_DELTAS
    parsed = pr.build_parser().parse_args(cli_argv(tmp_path) + ["--deltas", "1,3,5,8,T"])
    assert parsed.deltas == "1,3,5,8,T"
    assert parsed.extra_frames == 90 and parsed.eos_countdown == 1
    assert parsed.stop_tolerance_frames == 20
    assert pr.SCHEMA == "upb-prefix-rollout/2" and pr.RECORD_SCHEMA.endswith("-record/2")

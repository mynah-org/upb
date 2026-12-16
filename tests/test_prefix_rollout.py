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
                 "--deltas", "--cfg", "--noise-seed", "--eos-threshold"):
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

CLEAN = [-5.0] * 10 + [0.5]      # T=10, terminal clean, no earlier crossing
NO_EOS = [-5.0] * 11             # never crosses


def test_summarize_clean_and_stop_time_error():
    s = pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=2)
    assert s["clean"] is True and s["broken"] is False
    assert s["logit_at_end"] == 0.5 and s["end_margin"] == 1.5
    assert s["first_crossing_frame"] == 10 and s["stop_time_error"] == 0
    assert s["stop_time_error_censored"] is False and s["crossing_region"] == "at_end"


def test_summarize_no_eos_is_censored_not_zero_error():
    s = pr.summarize_rollout_trace(NO_EOS, n_frames=10, free_start=9)
    assert s["broken"] is True and s["first_crossing_frame"] is None
    assert s["stop_time_error"] is None and s["stop_time_error_censored"] is True
    assert s["crossing_region"] is None
    assert s["broken_reasons"] == ["eos_at_end_not_above_threshold_plus_margin"]


def test_summarize_early_crossing_regions_and_error():
    # crossing at step 5 with free_start=2 (delta=8): generated history already
    err = pr.summarize_rollout_trace([-5.0] * 5 + [0.0] + [-5.0] * 4 + [0.5],
                                     n_frames=10, free_start=2)
    assert err["first_crossing_frame"] == 5 and err["stop_time_error"] == -5
    assert err["crossing_region"] == "free_history" and err["broken"] is True
    # crossing at step 1 (still consuming GT history): tf_prefix
    tf = pr.summarize_rollout_trace([-5.0, 0.0] + [-5.0] * 8 + [0.5],
                                    n_frames=10, free_start=2)
    assert tf["crossing_region"] == "tf_prefix" and tf["stop_time_error"] == -9
    # step == free_start consumes the LAST GT frame: still tf_prefix
    edge = pr.summarize_rollout_trace([-5.0] * 2 + [0.0] + [-5.0] * 7 + [0.5],
                                       n_frames=10, free_start=2)
    assert edge["crossing_region"] == "tf_prefix"


def test_summarize_margin_strict_and_validation():
    s = pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=9, margin=2.0)
    assert s["eos_at_end_clean"] is False and s["broken"] is True  # 0.5 not > -1+2
    at_thr = pr.summarize_rollout_trace([-5.0] * 10 + [-1.0], n_frames=10, free_start=9)
    assert at_thr["first_crossing_frame"] is None and at_thr["broken"] is True  # strict >
    with pytest.raises(ValueError, match="length"):
        pr.summarize_rollout_trace(CLEAN[:5], n_frames=10, free_start=9)
    with pytest.raises(ValueError, match="free_start"):
        pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=11)
    with pytest.raises(ValueError, match="margin"):
        pr.summarize_rollout_trace(CLEAN, n_frames=10, free_start=9, margin=-1.0)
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


# --- F4 classifier ------------------------------------------------------------

DELTAS = [1, 3, 8, 20, 47]


def broken_map(child_own_broken=(), w2_own_broken=(), ctrl_own_broken=(),
               extra=(), deltas=DELTAS):
    """All-clean map except the listed own-rollout failures and explicit
    (generator, evaluator, delta) extras."""
    m = {g: {e: {d: False for d in deltas} for e in pr.MODELS} for g in pr.MODELS}
    for d in child_own_broken:
        m["child"]["child"][d] = True
    for d in w2_own_broken:
        m["w2"]["w2"][d] = True
    for d in ctrl_own_broken:
        m["ctrl2000"]["ctrl2000"][d] = True
    for (g, e, d) in extra:
        m[g][e][d] = True
    return m


BASE_CLEAN = {"child": False, "w2": False, "ctrl2000": False}


@pytest.mark.parametrize("broken,baseline,label", [
    # baseline TF failure precedes any rollout reading
    (broken_map(child_own_broken=(1,)), {**BASE_CLEAN, "child": True}, "BASELINE_TF_FAILURE"),
    # falsifier 1: zero-horizon failure at delta=1
    (broken_map(child_own_broken=(1, 3, 8)), BASE_CLEAN, "ZERO_HORIZON_FAILURE_AT_DELTA1"),
    (broken_map(child_own_broken=(1,)), None, "ZERO_HORIZON_FAILURE_AT_DELTA1"),
    # falsifier 2: failure already by the 5-frame horizon (delta=3)
    (broken_map(child_own_broken=(3, 8)), BASE_CLEAN, "EARLY_FAILURE_BY_5"),
    # horizon-dependent, child-specific: clean <=5, broken >=8, nulls clean
    (broken_map(child_own_broken=(8, 20, 47)), BASE_CLEAN, "HORIZON_DEPENDENT_CHILD_SPECIFIC"),
    (broken_map(child_own_broken=(8, 20, 47), extra=(("child", "w2", 8),)), BASE_CLEAN,
     "HORIZON_DEPENDENT_CHILD_SPECIFIC"),
    # shared: a null also fails on its own rollout at the first child delta
    (broken_map(child_own_broken=(8, 20, 47), w2_own_broken=(8,)), BASE_CLEAN, "SHARED_HORIZON_EFFECT"),
    (broken_map(child_own_broken=(20, 47), ctrl_own_broken=(20,)), BASE_CLEAN, "SHARED_HORIZON_EFFECT"),
    # shared: child evaluator broken on a null rollout at that delta
    (broken_map(child_own_broken=(8, 20, 47), extra=(("w2", "child", 8),)), None, "SHARED_HORIZON_EFFECT"),
    # no failure anywhere
    (broken_map(), BASE_CLEAN, "NO_ROLLOUT_FAILURE"),
    (broken_map(), None, "NO_ROLLOUT_FAILURE"),
    # non-monotone after a late first failure
    (broken_map(child_own_broken=(8, 47)), BASE_CLEAN, "INCONCLUSIVE"),
])
def test_classifier_truth_table(broken, baseline, label):
    out = pr.classify_rollout(broken, baseline_broken=baseline)
    assert out["label"] == label
    assert out["reasons"]


def test_classifier_flags_onset_and_parent():
    out = pr.classify_rollout(
        broken_map(child_own_broken=(8, 20, 47), extra=(("child", "w2", 8), ("child", "w2", 20))),
        baseline_broken=BASE_CLEAN,
        delta_lp={"child": {8: 0.7}, "w2": {8: 0.0}, "ctrl2000": {8: 0.1}})
    d = out["derived"]
    assert d["child_first_failure_delta"] == 8
    # default grid observes 3 then 8: onset vs the 5-frame falsifier is unresolved
    assert d["onset_vs_5"] == "unresolved_between_3_and_8"
    assert d["parent_broken_on_child_roll_at_first_failure"] is True
    assert d["null_self_broken_at_first_failure"] is False
    assert out["flags"]["lp_growth_at_first_failure"] == {"child": 0.7, "w2": 0.0, "ctrl2000": 0.1}
    assert any("parent (W2) evaluator also broken" in r for r in out["reasons"])


def test_classifier_onset_resolved_with_delta5_grid():
    deltas = [1, 3, 5, 8]
    out = pr.classify_rollout(broken_map(child_own_broken=(5, 8), deltas=deltas))
    assert out["label"] == "EARLY_FAILURE_BY_5" and out["derived"]["onset_vs_5"] == "at_or_before_5"
    out2 = pr.classify_rollout(broken_map(child_own_broken=(8,), deltas=deltas))
    assert out2["label"] == "HORIZON_DEPENDENT_CHILD_SPECIFIC"
    assert out2["derived"]["onset_vs_5"] == "after_5"


def test_classifier_grid_without_small_deltas_is_inconclusive():
    out = pr.classify_rollout(broken_map(child_own_broken=(8,), deltas=[8, 20]))
    assert out["label"] == "INCONCLUSIVE"
    assert out["derived"]["onset_vs_5"] == "unobserved_at_or_before_5"


def test_classifier_mutation_swap_child_null_labels_flips_reading():
    """Swapping the child and W2 labels (both generator and evaluator indices)
    must flip a child-specific horizon reading: the new 'child' is the old W2,
    which was clean on its own rollouts."""
    orig = broken_map(child_own_broken=(8, 20, 47))
    assert pr.classify_rollout(orig, baseline_broken=BASE_CLEAN)["label"] == \
        "HORIZON_DEPENDENT_CHILD_SPECIFIC"
    swap = {"child": "w2", "w2": "child", "ctrl2000": "ctrl2000"}
    swapped = {g: {e: dict(orig[swap[g]][swap[e]]) for e in pr.MODELS} for g in pr.MODELS}
    out = pr.classify_rollout(swapped, baseline_broken=BASE_CLEAN)
    assert out["label"] == "NO_ROLLOUT_FAILURE"
    # and the zero-horizon case flips the other way: old child@1 becomes the
    # W2-null's own-rollout failure, so the new child reads clean
    orig0 = broken_map(child_own_broken=(1,))
    swapped0 = {g: {e: dict(orig0[swap[g]][swap[e]]) for e in pr.MODELS} for g in pr.MODELS}
    assert pr.classify_rollout(orig0)["label"] == "ZERO_HORIZON_FAILURE_AT_DELTA1"
    assert pr.classify_rollout(swapped0)["label"] == "NO_ROLLOUT_FAILURE"


def test_classifier_validation():
    with pytest.raises(ValueError, match="missing or"):
        pr.classify_rollout({"child": {"child": {1: False}}})
    bad = broken_map()
    bad["child"]["child"][3] = 1
    with pytest.raises(ValueError, match="must be a boolean"):
        pr.classify_rollout(bad)
    mismatch = broken_map()
    del mismatch["w2"]["w2"][47]
    with pytest.raises(ValueError, match="delta sets disagree"):
        pr.classify_rollout(mismatch)
    with pytest.raises(ValueError, match="no 'ctrl2000' cell"):
        pr.classify_rollout(broken_map(), baseline_broken={"child": False, "w2": False})
    with pytest.raises(ValueError, match="delta_eff"):
        pr.classify_rollout(broken_map(deltas=[0, 1]))  # 0 belongs in baseline_broken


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

def rollout_rec(plan, gen, ev, eff, *, trace=None, flow=1.0, requested=None,
                clamped=False, is_full=False, fp=None):
    sched = {int(s["delta_eff"]): s for s in plan["schedule"]}[eff]
    rec = {"kind": "rollout", "filename": plan["filename"], "generator": gen, "evaluator": ev,
           "delta_eff": eff, "delta_requested": requested or list(sched["requested"]),
           "delta_clamped": clamped if requested is not None else bool(sched["clamped"]),
           "is_full": is_full if requested is not None else bool(sched["is_full"]),
           "n_frames": plan["n_frames"], "flow_loss": flow, "eos_loss": 0.25,
           "eos_trace_cond": list(trace if trace is not None else CLEAN),
           "rollout_eos_trace": [-4.0] * 10 + [0.0],
           "rollout_z_norm": [1.0] * 6 + [2.0] * 5,
           "rollout_x_lat_norm": [0.5] * 11,
           "paired_noise_base_seed": 11,
           "flow_loss_seed": pr.flow_loss_seed(424242, plan["filename"], gen, eff)}
    if fp:
        rec["config_fingerprint"] = fp
    return rec


def baseline_rec(plan, ev, *, flow=1.0, fp=None):
    rec = {"kind": "baseline", "filename": plan["filename"], "generator": "GT", "evaluator": ev,
           "delta_eff": 0, "n_frames": plan["n_frames"], "flow_loss": flow, "eos_loss": 0.25,
           "eos_trace_cond": list(CLEAN)}
    if fp:
        rec["config_fingerprint"] = fp
    return rec


def make_plan(tmp_path, deltas="1,3,8,20,T", t=T):
    rows = make_panel_rows(tmp_path, ("a.wav",))
    entry = pr.build_item_manifest(rows, deltas)[0]
    return pr.build_item_plan(entry, t, entry["deltas"])


def all_records(plan, *, child_own_broken=(8, 10), parent_on_child_broken=(8,), fp="fp1"):
    """Complete synthetic record set: child broken on own roll at the given
    deltas, parent evaluator also broken on child@8, Lp growths as noted."""
    recs = []
    base_flow = {"child": 1.5, "w2": 2.0, "ctrl2000": 1.6}
    for e in pr.MODELS:
        recs.append(baseline_rec(plan, e, flow=base_flow[e], fp=fp))
    for sched in plan["schedule"]:
        eff = int(sched["delta_eff"])
        for g in pr.MODELS:
            flow_w2 = 2.0 + (0.1 * eff if g == "child" else 0.0)
            for e in pr.MODELS:
                broken = (g, e) == ("child", "child") and eff in child_own_broken
                broken = broken or ((g, e) == ("child", "w2") and eff in parent_on_child_broken)
                flow = flow_w2 if e == "w2" else 1.0
                recs.append(rollout_rec(plan, g, e, eff,
                                        trace=NO_EOS if broken else CLEAN,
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
    assert rec["classification"]["derived"]["parent_broken_on_child_roll_at_first_failure"] is True
    # deltaLp: W2 baseline 2.0; child@8 hybrid W2 flow 2.8 -> growth 0.8
    assert rec["delta_lp"]["child"]["8"] == pytest.approx(0.8)
    assert rec["delta_lp"]["w2"]["8"] == pytest.approx(0.0)
    assert rec["rolls"]["child"]["8"]["lp_under_w2"] == pytest.approx(2.8)
    # norm growth for delta=8 (free_start=2) and cursor honestly absent
    zg = rec["rolls"]["child"]["8"]["z_norm_growth"]
    assert zg["growth"] == pytest.approx(0.625)
    assert rec["rolls"]["child"]["8"]["cursor_growth"] is None
    # stop-time error: child-own @8 never crosses -> censored
    cell = rec["rolls"]["child"]["8"]["evaluators"]["child"]
    assert cell["stop_time_error"] is None and cell["stop_time_error_censored"] is True
    assert rec["rolls"]["child"]["8"]["rollout_stop_time_error"] == 0  # guided trace crosses at end
    assert rec["broken"]["child"]["child"] == {"1": False, "3": False, "8": True, "10": True}
    assert rec["baseline_broken"] == {"child": False, "w2": False, "ctrl2000": False}
    # full-delta cell records the clamp merge
    assert rec["rolls"]["child"]["10"]["requested"] == ["20", "T"]
    assert rec["rolls"]["child"]["10"]["clamped"] is True


def test_aggregate_zero_horizon_and_baseline_case(tmp_path):
    plan = make_plan(tmp_path)
    recs0 = all_records(plan, child_own_broken=(1, 3, 8, 10), parent_on_child_broken=())
    rec0 = pr.aggregate_records([plan], recs0)[0]
    assert rec0["classification"]["label"] == "ZERO_HORIZON_FAILURE_AT_DELTA1"
    # baseline broken on GT for child: label must become BASELINE_TF_FAILURE
    recs_b = all_records(plan, child_own_broken=(1,), parent_on_child_broken=())
    for r in recs_b:
        if r["kind"] == "baseline" and r["evaluator"] == "child":
            r["eos_trace_cond"] = list(NO_EOS)
    rec_b = pr.aggregate_records([plan], recs_b)[0]
    assert rec_b["classification"]["label"] == "BASELINE_TF_FAILURE"


def test_aggregate_refusals(tmp_path):
    plan = make_plan(tmp_path)
    recs = all_records(plan)
    with pytest.raises(ValueError, match="missing combo records"):
        pr.aggregate_records([plan], recs[:-1])
    with pytest.raises(ValueError, match="duplicate combo"):
        pr.aggregate_records([plan], recs + [dict(recs[0])])
    # generator traces must agree across evaluator copies
    bad = [dict(r) for r in recs]
    for r in bad:
        if r["kind"] == "rollout" and r["generator"] == "child" and r["evaluator"] == "w2" and r["delta_eff"] == 3:
            r["rollout_eos_trace"] = [-9.0] * 11
    with pytest.raises(ValueError, match="rollout traces disagree"):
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
    rec_b = pr.aggregate_records([plan_b], all_records(plan_b, child_own_broken=(), parent_on_child_broken=()))[0]
    summary = pr.summarize_items([rec_a, rec_b])
    assert summary["total"] == 2
    assert summary["by_label"]["HORIZON_DEPENDENT_CHILD_SPECIFIC"] == 1
    assert summary["by_label"]["NO_ROLLOUT_FAILURE"] == 1
    assert summary["by_label"]["ZERO_HORIZON_FAILURE_AT_DELTA1"] == 0  # zero-filled
    assert summary["broken_counts"]["child"]["child"]["8"] == 1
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

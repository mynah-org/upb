"""Pure tests for experiments/prosody/eos_offline_roc.py (synthetic traces, no model).

Run on the dev machine: python3 -m pytest -q tests/test_eos_offline_roc.py
numpy is used only in the optional .npz loader test; everything else is lists.
"""

import json

import pytest

from experiments.prosody import eos_offline_roc as roc


def _item(name, reference, trace, **extra):
    item = {
        "filename": name,
        "eos_cond": list(trace),
        "eos_eos": list(trace),
        "delta_eos": None,
        "x_lat_step_norm": None,
        "primary_stop_frame": None,
        "speech_end_frame": reference,
    }
    item.update(extra)
    return item


# --- (a) crossing ---------------------------------------------------------------

def test_crossing_trigger_finds_planted_ramp():
    trace = [-6.0] * 8 + [-4.0, -2.0, -0.5, 1.0]
    assert roc.trigger_crossing(trace, -1.0) == 10
    assert roc.trigger_crossing(trace, -3.0) == 9
    assert roc.trigger_crossing(trace, -6.0) == 8          # -4 is the first value > -6
    assert roc.trigger_crossing([-6.0, -1.0], -1.0) is None   # strict >
    assert roc.trigger_crossing([], -1.0) is None
    assert roc.trigger_crossing(trace) == 10               # default threshold -1.0


# --- (b) running-median delta -----------------------------------------------------

def test_running_median_ignores_internal_pause_peak_but_fires_at_true_end():
    # baseline -6; internal pause peak -3.5 at frame 8 (only +2.5 over the
    # running median, below delta=4); true end jumps to -1.0 at frame 16 (+5).
    trace = [-6.0] * 8 + [-3.5] + [-6.0] * 7 + [-1.0]
    assert roc.trigger_running_median_delta(trace, delta=4.0, window=5) == 16
    # without the true-end jump the pause peak alone must not fire
    flat = [-6.0] * 8 + [-3.5] + [-6.0] * 7
    assert roc.trigger_running_median_delta(flat, delta=4.0, window=5) is None
    # a delta below the pause excursion does fire at the pause
    assert roc.trigger_running_median_delta(flat, delta=2.0, window=5) == 8


def test_running_median_edges():
    assert roc.trigger_running_median_delta([], delta=1.0) is None
    assert roc.trigger_running_median_delta([5.0], delta=0.0) is None   # no history at t=0
    assert roc.trigger_running_median_delta([0.0, 0.0, 5.0], delta=1.0, window=10) == 2
    with pytest.raises(ValueError):
        roc.trigger_running_median_delta([0.0, 1.0], delta=1.0, window=0)
    with pytest.raises(ValueError):
        roc.trigger_crossing([0.0], thr=float("nan"))


# --- (c) energy / velocity gate -----------------------------------------------------

def _gated_trace_and_norms():
    # spike to -1 at frame 5 (median delta +5) during a high-velocity frame,
    # true end spike at frame 12 during a low-velocity frame
    trace = [-6.0] * 5 + [-1.0] + [-6.0] * 6 + [-1.0] + [-6.0] * 2
    norms = [1.0] * 5 + [10.0] + [1.0] * 6 + [0.1] + [1.0] * 2
    assert len(trace) == len(norms)
    return trace, norms


def test_energy_gate_suppresses_false_trigger_during_high_velocity():
    trace, norms = _gated_trace_and_norms()
    assert roc.trigger_running_median_delta(trace, delta=3.0, window=5) == 5   # ungated false stop
    assert roc.trigger_energy_gated(trace, norms, delta=3.0, window=5, energy_thr=2.0) == 12
    # the quantile gate (median step norm = 1.0 here) suppresses it the same way
    assert roc.trigger_energy_gated(trace, norms, delta=3.0, window=5, energy_quantile=0.5) == 12
    # and the default (quantile 0.5) gate also applies when norms are present
    assert roc.trigger_energy_gated(trace, norms, delta=3.0, window=5) == 12
    # with no step norms available the gate is inactive: ungated behaviour
    assert roc.trigger_energy_gated(trace, None, delta=3.0, window=5, energy_thr=2.0) == 5


def test_energy_gate_rejects_misaligned_norms():
    trace, norms = _gated_trace_and_norms()
    with pytest.raises(ValueError):
        roc.trigger_energy_gated(trace, norms[:-1], delta=3.0, window=5, energy_thr=2.0)


def test_quantile_value():
    assert roc.quantile_value([0.0, 10.0], 0.5) == 5.0
    assert roc.quantile_value([1.0, 2.0, 3.0, 4.0], 0.25) == 1.75
    assert roc.quantile_value([], 0.5) is None
    with pytest.raises(ValueError):
        roc.quantile_value([1.0], 1.5)


# --- ROC sweep counting -------------------------------------------------------------

def test_roc_sweep_counts_premature_miss_late_and_detected():
    detected = _item("det.wav", 11, [-6.0] * 11 + [-2.0, -0.5])        # crosses -1 at 12
    premature = _item("pre.wav", 20, [-6.0] * 10 + [-0.5] + [-6.0] * 5)  # crosses at 10, 10 early
    miss = _item("miss.wav", 15, [-6.0] * 16)                            # never crosses
    late = _item("late.wav", 10, [-6.0] * 20 + [-0.5])                   # crosses at 20, 10 late
    items = [detected, premature, miss, late]

    rows = roc.sweep_evaluation(items, triggers=("crossing",), thresholds=[-1.0])
    assert len(rows) == 1
    row = rows[0]
    assert row["n"] == 4 and row["n_items"] == 4 and row["n_without_reference"] == 0
    assert row["n_detected"] == 1 and row["detection_rate"] == 0.25
    assert row["n_premature"] == 1 and row["premature_stop_rate"] == 0.25
    assert row["n_miss"] == 1 and row["miss_rate"] == 0.25
    assert row["n_late"] == 1 and row["late_rate"] == 0.25
    assert row["n_early_off_window"] == 0
    assert row["mean_abs_timing_error"] == 1.0            # only the detected item: |12-11|
    assert row["mean_abs_timing_error_all_triggered"] == pytest.approx((1 + 10 + 10) / 3)

    detailed = roc.evaluate_trigger(items, "crossing", threshold=-1.0)
    assert [r["category"] for r in detailed["per_item"]] == [
        "detected", "premature", "miss", "late"]
    assert [r["trigger_frame"] for r in detailed["per_item"]] == [12, 10, None, 20]


def test_classify_and_reference_resolution():
    assert roc.classify_trigger(13, 10) == "detected"        # +3 is inside the window
    assert roc.classify_trigger(6, 10) == "early_off_window"  # 4 early: not premature, not detected
    assert roc.classify_trigger(4, 10) == "premature"         # 6 early > 5
    assert roc.classify_trigger(None, 10) == "miss"
    assert roc.classify_trigger(14, 10) == "late"

    item = _item("a.wav", 10, [0.0], primary_stop_frame=20)
    assert roc.reference_frame(item) == 10                                   # speech end first
    assert roc.reference_frame(item, field="primary_stop_frame") == 20
    assert roc.reference_frame(item, {"a.wav": 7}) == 7                      # override wins
    capped = _item("b.wav", None, [0.0], primary_stop_frame=-1)
    assert roc.reference_frame(capped) is None                               # -1 = capped sentinel


def test_sweep_running_median_and_missing_reference_counts():
    # end spike at frame 12 only; reference 12 -> detected at delta 3, miss at delta 6
    item = _item("a.wav", 12, [-6.0] * 12 + [-1.0])
    orphan = _item("orphan.wav", None, [-6.0] * 12 + [-1.0])
    rows = roc.sweep_evaluation([item, orphan], triggers=("running_median",),
                                thresholds=[3.0, 6.0], window=5)
    assert [r["threshold"] for r in rows] == [3.0, 6.0]
    assert rows[0]["n"] == 1 and rows[0]["n_without_reference"] == 1
    assert rows[0]["detection_rate"] == 1.0 and rows[0]["mean_abs_timing_error"] == 0.0
    assert rows[1]["miss_rate"] == 1.0 and rows[1]["mean_abs_timing_error"] is None


# --- loaders -------------------------------------------------------------------------

def test_jsonl_loader_parses_evaluator_style_lines(tmp_path):
    path = tmp_path / "eos_traces.jsonl"
    lines = [
        {"condition": "cfg2", "filename": "a.wav", "seed": 11, "eos": [-5.0, -2.0, -0.5]},
        {"condition": "cfg1", "filename": "b.wav", "seed": 7,
         "eos_cond": [-6.0, -4.0], "eos_uncond": [-7.0, -7.5],
         "x_lat_step_norm": [0.0, 0.3], "speech_end_frame": 9},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines) + "\n")

    items = roc.load_jsonl(path)
    assert len(items) == 2
    first, second = items
    assert first["filename"] == "a.wav" and first["seed"] == 11 and first["condition"] == "cfg2"
    assert first["eos_eos"] == [-5.0, -2.0, -0.5]
    assert first["eos_cond"] == [-5.0, -2.0, -0.5]      # documented alias of the guided trace
    assert first["delta_eos"] is None                    # not logged on evaluator lines
    assert first["primary_stop_frame"] is None and first["speech_end_frame"] is None
    assert second["eos_cond"] == [-6.0, -4.0] and second["eos_eos"] == [-6.0, -4.0]
    assert second["delta_eos"] == [1.0, 3.5]             # computed cond - uncond
    assert second["x_lat_step_norm"] == [0.0, 0.3]
    assert second["speech_end_frame"] == 9
    assert roc.load_traces(path) == items                # dispatch agrees


def test_npz_loader_reads_cfg_tomography_item(tmp_path):
    np = pytest.importorskip("numpy")
    path = tmp_path / "a.wav__C11.npz"
    np.savez(
        path,
        eos_cond=np.asarray([-6.0, -4.0, -0.5], dtype="float32"),
        eos_uncond=np.asarray([-7.0, -7.0, -3.5], dtype="float32"),
        eos_eos=np.asarray([-6.0, -4.0, -0.5], dtype="float32"),
        delta_eos=np.asarray([1.0, 3.0, 3.0], dtype="float32"),
        x_lat_step_norm=np.asarray([0.0, 0.2, 0.1], dtype="float32"),
        primary_stop_frame=np.asarray(2),
        filename=np.asarray("a.wav"),
        pass_name=np.asarray("C11"),
    )
    item = roc.load_npz(path)
    assert item["filename"] == "a.wav" and item["pass_name"] == "C11"
    assert item["eos_cond"] == [-6.0, -4.0, -0.5]
    assert item["delta_eos"] == [1.0, 3.0, 3.0]
    assert item["x_lat_step_norm"] == pytest.approx([0.0, 0.2, 0.1])
    assert item["primary_stop_frame"] == 2
    assert roc.load_traces(path)[0]["eos_eos"] == [-6.0, -4.0, -0.5]

    capped = tmp_path / "b.wav__C11.npz"
    np.savez(capped, eos_cond=np.asarray([-6.0], dtype="float32"),
             primary_stop_frame=np.asarray(-1), filename=np.asarray("b.wav"))
    assert roc.load_npz(capped)["primary_stop_frame"] is None


# --- CLI --------------------------------------------------------------------------------

def test_cli_prints_json_summary_with_reference(tmp_path, capsys):
    traces = tmp_path / "eos_traces.jsonl"
    rows = [
        {"condition": "cfg2", "filename": "a.wav", "seed": 11, "eos": [-6.0] * 11 + [-0.5]},
        {"condition": "cfg2", "filename": "b.wav", "seed": 11, "eos": [-6.0] * 8},
    ]
    traces.write_text("".join(json.dumps(r) + "\n" for r in rows))
    reference = tmp_path / "refs.json"
    reference.write_text(json.dumps({"a.wav": 11, "b.wav": 5}))

    code = roc.main([str(traces), "--reference", str(reference), "--trigger", "crossing",
                     "--thresholds=-1"])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["schema"] == "upb-eos-offline-roc/1"
    assert summary["n_items"] == 2 and summary["n_with_reference"] == 2
    assert len(summary["results"]) == 1
    result = summary["results"][0]
    assert result["trigger"] == "crossing" and result["threshold"] == -1.0
    assert result["n_detected"] == 1 and result["detection_rate"] == 0.5
    assert result["n_miss"] == 1 and result["miss_rate"] == 0.5
    assert "per_item" not in result

"""experiments/prosody/acquisition_cost.py: cost curves + first all-gates pass.

Retention fixtures are hand-built retention_curves reports (schema
upb-retention-curves/1) -- the tool under test must evaluate the caller's
gates file through retention_curves.evaluate_gates, imported by path, so
fixtures carry the paired entries that evaluator reads (mean_change,
interval95, items_paired, at_cap_*).
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "acquisition_cost", REPO / "experiments/prosody/acquisition_cost.py")
ac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ac)


def _paired(mean, lo, hi, *, n=60, cap_cand=0, cap_base=0):
    return {"mean_change": mean, "interval95": [lo, hi], "p_sign": 0.5,
            "items_paired": n, "at_cap_candidate": cap_cand, "at_cap_baseline": cap_base,
            "only_candidate": 0, "only_baseline": 0}


def _report(tmp_path, name, *, fr_mean, fr_ci, macro_mean, macro_ci):
    arm = {
        "status": "OK", "path": "synthetic",
        "languages": {
            "fr": {"corpus_per": 0.10, "paired": _paired(fr_mean, *fr_ci)},
            "cs": {"corpus_per": 0.20, "paired": _paired(0.0, -0.01, 0.01)},
        },
        "calibrated_aggregate": {**_paired(macro_mean, *macro_ci), "languages": ["cs", "fr"]},
        "all": None,
    }
    doc = {"schema": "upb-retention-curves/1",
           "parent": {"name": "W2", "status": "OK", "calibrated_languages": ["cs", "fr"]},
           "calibrated_languages": ["cs", "fr"], "arms": {"CTRL": arm},
           "gates": [], "gates_summary": {"verdict": "NOT_EVALUATED"}}
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


GATES = {
    "acquisition": [{"arm": "CTRL", "language": "fr", "point_max": -0.05, "ci_upper_max": -0.05}],
    "retention_macro": [{"arm": "CTRL", "point_max": 0.008, "ci_upper_max": 0.015}],
}


def _series(tmp_path, rows):
    p = tmp_path / "series.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)


def _run(tmp_path, series_rows, *, gates=GATES, extra_args=()):
    series = _series(tmp_path, series_rows)
    gpath = tmp_path / "gates.json"
    gpath.write_text(json.dumps(gates))
    out = tmp_path / "out.json"
    code = ac.main(["--series", series, "--gates", str(gpath), "--out", str(out), *extra_args])
    report = json.loads(out.read_text()) if out.exists() else None
    return code, report, out


def test_first_pass_is_first_all_gates_checkpoint_not_min_per(tmp_path):
    # step 100: acquisition passes, retention_macro interval straddles -> INCONCLUSIVE blocks.
    # step 500: everything passes -> first pass. step 4000: retention FAILs again.
    r100 = _report(tmp_path, "r100.json", fr_mean=-0.20, fr_ci=(-0.22, -0.18),
                   macro_mean=0.002, macro_ci=(-0.01, 0.020))
    r500 = _report(tmp_path, "r500.json", fr_mean=-0.25, fr_ci=(-0.27, -0.23),
                   macro_mean=0.001, macro_ci=(-0.01, 0.010))
    r4000 = _report(tmp_path, "r4000.json", fr_mean=-0.10, fr_ci=(-0.15, -0.06),
                    macro_mean=0.030, macro_ci=(0.010, 0.050))
    rows = [
        {"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "unique_donor_minutes": 3.0,
         "unique_donor_rows": 200, "exposure_rows": 800, "gpu_seconds": 120.0, "eval_gpu_s": 60.0,
         "budget_minutes": 30.0, "strategy": "titration-a", "retention": r100},
        {"arm": "CTRL", "checkpoint": "c500.pt", "step": 500, "unique_donor_minutes": 12.0,
         "unique_donor_rows": 200, "exposure_rows": 4000, "gpu_seconds": 480.0, "eval_gpu_s": 120.0,
         "budget_minutes": 30.0, "strategy": "titration-a", "retention": r500},
        {"arm": "CTRL", "checkpoint": "c4000.pt", "step": 4000, "unique_donor_minutes": 40.0,
         "unique_donor_rows": 200, "exposure_rows": 32000, "gpu_seconds": 2100.0, "eval_gpu_s": 300.0,
         "budget_minutes": 60.0, "strategy": "titration-b", "retention": r4000},
        {"arm": "OTHER", "checkpoint": "x.pt", "step": 500, "gpu_seconds": 1.0},
    ]
    code, rep, out = _run(tmp_path, rows, extra_args=["--arm", "CTRL"])
    assert code == 0
    assert [c["step"] for c in rep["checkpoints"]] == [100, 500, 4000]
    c100, c500, c4000 = rep["checkpoints"]
    assert c100["gates"]["acquisition:CTRL:fr"] == "PASS"
    assert c100["gates"]["retention_macro:CTRL"] == "INCONCLUSIVE"   # straddle blocks
    assert c100["all_pass"] is False
    assert all(v == "PASS" for v in c500["gates"].values()) and c500["all_pass"] is True
    assert c4000["gates"]["retention_macro:CTRL"] == "FAIL" and c4000["all_pass"] is False
    # cost accounting: incremental + cumulative + marginals
    assert [c["cumulative_gpu_seconds"] for c in rep["checkpoints"]] == [120.0, 600.0, 2700.0]
    assert rep["first_pass"]["step"] == 500
    assert rep["cost_to_first_pass"]["cumulative_gpu_seconds"] == pytest.approx(600.0)
    assert rep["cost_to_first_pass"]["cumulative_gpu_hours"] == pytest.approx(600.0 / 3600.0, abs=1e-6)
    assert rep["marginal"][0] == {"from_step": 100, "to_step": 500,
                                  "delta_unique_donor_minutes": 9.0,
                                  "delta_exposure_rows": 3200.0, "delta_unique_donor_rows": 0.0,
                                  "gpu_seconds": 480.0, "eval_gpu_s": 120.0}
    assert rep["marginal"][1]["delta_unique_donor_minutes"] == 28.0
    # screening candidate at 100 (acquisition PASS, no FAIL, retention INCONCLUSIVE),
    # strict promotion only at 500; first_pass kept as alias of the promotion milestone
    assert rep["first_candidate_step"] == 100
    assert rep["first_candidate"]["screening_tag"] == "underpowered_screening_panel"
    assert rep["first_candidate"]["inconclusive_gates"] == ["retention_macro:CTRL"]
    assert rep["checkpoints"][0]["is_candidate"] is True
    assert rep["checkpoints"][0]["screening_tag"] == "underpowered_screening_panel"
    assert rep["first_promotion_pass_step"] == 500
    assert rep["first_pass"] == rep["first_promotion_pass"]
    assert rep["first_candidate"]["is_promotion_pass"] is False
    assert rep["promotion_pass_window"]["steps"] == [500]
    # physical cost vector passthrough
    assert [c["donor_passes"] for c in rep["checkpoints"]] == [4.0, 20.0, 160.0]
    assert [c["cumulative_eval_gpu_seconds"] for c in rep["checkpoints"]] == [60.0, 180.0, 480.0]
    assert rep["checkpoints"][0]["budget_minutes"] == 30.0
    assert rep["checkpoints"][2]["strategy"] == "titration-b"
    assert rep["cost_to_first_pass"]["donor_passes"] == 20.0
    assert rep["cost_to_first_pass"]["cumulative_eval_gpu_seconds"] == 180.0


def test_candidate_identified_under_retention_arm_remap(tmp_path):
    # Regression (e2e-found): series arm "K1" with retention_arm "CTRL" in the
    # reports and gates -- acquisition identification must follow the effective
    # (report) arm, else first_candidate is null despite a screening pass.
    r100 = _report(tmp_path, "r100.json", fr_mean=-0.20, fr_ci=(-0.22, -0.18),
                   macro_mean=0.002, macro_ci=(-0.01, 0.020))
    r500 = _report(tmp_path, "r500.json", fr_mean=-0.25, fr_ci=(-0.27, -0.23),
                   macro_mean=0.001, macro_ci=(-0.01, 0.010))
    rows = [
        {"arm": "K1", "checkpoint": "k100.pt", "step": 100, "gpu_seconds": 100.0,
         "retention": r100, "retention_arm": "CTRL"},
        {"arm": "K1", "checkpoint": "k500.pt", "step": 500, "gpu_seconds": 400.0,
         "retention": r500, "retention_arm": "CTRL"},
    ]
    code, rep, _ = _run(tmp_path, rows, extra_args=["--arm", "K1"])
    assert code == 0
    assert rep["first_candidate_step"] == 100
    assert rep["first_candidate"]["screening_tag"] == "underpowered_screening_panel"
    assert rep["first_promotion_pass_step"] == 500


def test_candidate_blocked_by_missing_evaluation_not_straddle(tmp_path):
    # Regression (Neon final forms): retention never evaluated (no aggregate
    # in the report) must NOT qualify as a screening candidate, and must not
    # be labelled underpowered_screening_panel.
    doc = {"schema": "upb-retention-curves/1",
           "parent": {"name": "W2", "status": "OK", "calibrated_languages": ["fr"]},
           "calibrated_languages": ["fr"],
           "arms": {"CTRL": {"status": "OK", "path": "synthetic",
                             "languages": {"fr": {"corpus_per": 0.10,
                                                  "paired": _paired(-0.25, -0.27, -0.23)}},
                             "all": None}},
           "gates": [], "gates_summary": {"verdict": "NOT_EVALUATED"}}
    rp = tmp_path / "r100.json"
    rp.write_text(json.dumps(doc))
    rows = [{"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "gpu_seconds": 100.0,
             "retention": str(rp)}]
    code, rep, _ = _run(tmp_path, rows)
    assert code == 1
    assert rep["first_candidate"] is None
    c0 = rep["checkpoints"][0]
    assert c0["is_candidate"] is False and c0["screening_tag"] is None
    assert "retention_macro:CTRL" in c0["inconclusive_missing_evaluation_gates"]
    assert "never evaluated" in rep["first_candidate_reason"]


def test_missing_retention_blocks_first_pass_fail_closed(tmp_path):
    r500 = _report(tmp_path, "r500.json", fr_mean=-0.25, fr_ci=(-0.27, -0.23),
                   macro_mean=0.001, macro_ci=(-0.01, 0.010))
    rows = [
        {"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "gpu_seconds": 10.0,
         "retention": "no-such-report.json"},
        {"arm": "CTRL", "checkpoint": "c500.pt", "step": 500, "gpu_seconds": 20.0, "retention": r500},
    ]
    code, rep, _ = _run(tmp_path, rows)
    assert code == 4                      # recorded pointer error, report still written
    c100 = rep["checkpoints"][0]
    assert c100["all_pass"] is False
    assert set(c100["gates"].values()) == {"INCONCLUSIVE"}   # evaluated against empty arms
    assert rep["first_pass"]["step"] == 500
    assert any("no-such-report" in e for e in rep["errors"])


def test_no_first_pass_and_reason(tmp_path):
    r100 = _report(tmp_path, "r100.json", fr_mean=0.0, fr_ci=(-0.01, 0.01),
                   macro_mean=0.001, macro_ci=(-0.01, 0.010))
    rows = [{"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "gpu_seconds": 10.0, "retention": r100}]
    code, rep, _ = _run(tmp_path, rows)
    assert code == 1 and rep["first_pass"] is None and rep["cost_to_first_pass"] is None
    assert "step 100" in rep["first_pass_reason"] and "acquisition:CTRL:fr" in rep["first_pass_reason"]
    assert rep["first_candidate"] is None and rep["first_candidate_step"] is None
    assert "acquisition" in rep["first_candidate_reason"]
    assert rep["promotion_pass_window"] is None


def test_promotion_pass_window_breaks_at_fail(tmp_path):
    good = dict(fr_mean=-0.25, fr_ci=(-0.27, -0.23), macro_mean=0.001, macro_ci=(-0.01, 0.010))
    r100 = _report(tmp_path, "w100.json", fr_mean=-0.20, fr_ci=(-0.22, -0.18),
                   macro_mean=0.002, macro_ci=(-0.01, 0.020))      # retention INCONCLUSIVE
    r500 = _report(tmp_path, "w500.json", **good)
    r600 = _report(tmp_path, "w600.json", **good)
    r700 = _report(tmp_path, "w700.json", fr_mean=-0.25, fr_ci=(-0.27, -0.23),
                   macro_mean=0.030, macro_ci=(0.010, 0.050))      # retention FAIL: window breaks
    r800 = _report(tmp_path, "w800.json", **good)                    # passes again, outside window
    rows = [
        {"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "gpu_seconds": 100.0, "retention": r100},
        {"arm": "CTRL", "checkpoint": "c500.pt", "step": 500, "gpu_seconds": 400.0, "retention": r500},
        {"arm": "CTRL", "checkpoint": "c600.pt", "step": 600, "gpu_seconds": 80.0, "retention": r600},
        {"arm": "CTRL", "checkpoint": "c700.pt", "step": 700, "gpu_seconds": 80.0, "retention": r700},
        {"arm": "CTRL", "checkpoint": "c800.pt", "step": 800, "gpu_seconds": 80.0, "retention": r800},
    ]
    code, rep, _ = _run(tmp_path, rows)
    assert code == 0
    assert rep["first_promotion_pass_step"] == 500
    window = rep["promotion_pass_window"]
    assert window["steps"] == [500, 600]
    assert window["checkpoints"] == ["c500.pt", "c600.pt"]
    assert window["n_checkpoints"] == 2
    assert window["width_steps"] == 100
    assert window["width_gpu_seconds"] == pytest.approx(80.0)   # cumulative 580 - 500
    assert window["width_seconds"] == window["width_gpu_seconds"]
    # candidate still the underpowered 100-step knee, not the promotion pass
    assert rep["first_candidate_step"] == 100
    assert rep["checkpoints"][2]["is_promotion_pass"] is True
    assert rep["checkpoints"][3]["all_pass"] is False and rep["checkpoints"][3]["is_candidate"] is False


def test_retention_pool_pointer_by_basename_and_step_map(tmp_path):
    r100 = _report(tmp_path, "panel100.json", fr_mean=-0.20, fr_ci=(-0.22, -0.18),
                   macro_mean=0.001, macro_ci=(-0.01, 0.010))
    rows = [{"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "gpu_seconds": 10.0,
             "retention": "panel100.json"}]           # basename only; file passed via --retention
    code, rep, _ = _run(tmp_path, rows, extra_args=["--retention", r100])
    assert code == 0 and rep["first_pass"]["step"] == 100

    rows2 = [{"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "gpu_seconds": 10.0}]
    code2, rep2, _ = _run(tmp_path, rows2, extra_args=["--retention-step", f"100={r100}"])
    assert code2 == 0 and rep2["first_pass"]["step"] == 100


def test_queue_duration_fills_missing_gpu_seconds(tmp_path):
    r100 = _report(tmp_path, "r100.json", fr_mean=-0.20, fr_ci=(-0.22, -0.18),
                   macro_mean=0.001, macro_ci=(-0.01, 0.010))
    queue = {"entries": [
        {"id": "b1-ctrl-100", "status": "PASS",
         "started_at": "2026-12-15T10:00:00+00:00", "finished_at": "2026-12-15T10:10:00+00:00"},
        {"id": "b1-other", "status": "PASS", "gpu_seconds": 5.0},
    ]}
    qpath = tmp_path / "queue.json"
    qpath.write_text(json.dumps(queue))
    rows = [{"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "queue_id": "b1-ctrl-100",
             "retention": r100},
            {"arm": "CTRL", "checkpoint": "c500.pt", "step": 500, "queue_pattern": "b1-",
             "retention": r100}]
    code, rep, _ = _run(tmp_path, rows, extra_args=["--queue", str(qpath)])
    # r100 verdicts pass at both steps; second row's pattern is ambiguous -> gpu unresolved.
    assert rep["checkpoints"][0]["gpu_seconds"] == 600.0
    assert rep["checkpoints"][0]["gpu_seconds_source"] == "queue"
    assert rep["checkpoints"][0]["cumulative_gpu_seconds"] == 600.0
    assert rep["checkpoints"][1]["gpu_seconds"] is None
    assert rep["checkpoints"][1]["cumulative_gpu_seconds"] is None
    assert any("ambiguous" in w for w in rep["warnings"])


def test_inline_arms_and_markdown_and_determinism(tmp_path):
    good = {"CTRL": {"status": "OK",
                     "languages": {"fr": {"paired": _paired(-0.2, -0.22, -0.18)}},
                     "calibrated_aggregate": {**_paired(0.001, -0.01, 0.01), "languages": ["fr"]}}}
    rows = [{"arm": "CTRL", "checkpoint": "c100.pt", "step": 100, "gpu_seconds": 10.0,
             "unique_donor_minutes": 1.0, "exposure_rows": 800,
             "arms": good, "calibrated_languages": ["fr"]}]
    series = _series(tmp_path, rows)
    gpath = tmp_path / "gates.json"
    gpath.write_text(json.dumps(GATES))
    md = tmp_path / "cost.md"
    out1, out2 = tmp_path / "o1.json", tmp_path / "o2.json"
    assert ac.main(["--series", series, "--gates", str(gpath), "--out", str(out1), "--md", str(md)]) == 0
    assert ac.main(["--series", series, "--gates", str(gpath), "--out", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    text = md.read_text()
    assert "| 100 | c100.pt |" in text and "YES" in text
    rep = json.loads(out1.read_text())
    assert rep["first_pass"]["step"] == 100
    assert rep["checkpoints"][0]["retention_sources"] == ["inline arms"]


def test_series_validation(tmp_path):
    with pytest.raises((OSError, ValueError)):
        ac.load_series(str(tmp_path / "missing.jsonl"))
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"arm": "X", "checkpoint": "c.pt"}) + "\n")
    with pytest.raises(ValueError, match="step"):
        ac.load_series(str(bad))
    rows = [{"arm": "CTRL", "checkpoint": "a.pt", "step": 100},
            {"arm": "CTRL", "checkpoint": "b.pt", "step": 100}]
    with pytest.raises(ValueError, match="duplicate step"):
        ac.filter_series(rows, None)
    with pytest.raises(ValueError, match="pass --arm"):
        ac.filter_series([{"arm": "A", "checkpoint": "a.pt", "step": 1},
                          {"arm": "B", "checkpoint": "b.pt", "step": 2}], None)

"""Pure tests for experiments/prosody/capability_atlas.py (synthetic fixtures only).

No torch, no worker/network: the tool is stdlib-only and joins exported
JSON schemas (phonetic_coverage / dataset_profile / identity_eval).
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "experiments" / "prosody" / "capability_atlas.py"
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("capability_atlas", SCRIPT)
ca = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ca
_spec.loader.exec_module(ca)


def write_json(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def write_jsonl(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def coverage_doc():
    pooled = {
        "segment_inventory": ["q", "k", "zˤ"],
        "segment_counts": {"q": 33, "k": 41, "zˤ": 25},
        "base_segments": ["q", "k", "z"],
        "base_segment_counts": {"q": 33, "k": 41, "z": 25},
        "base_modifier_combos": [["z", "pharyngealized"]],
        "modifier_hosts": {"pharyngealized": {"hosts": ["z"], "characters": ["ˤ"],
                                              "host_count": 1, "tokens": 25}},
    }
    fr = {
        "segment_inventory": ["y"], "base_segments": ["y"],
        "segment_counts": {"y": 10}, "base_segment_counts": {"y": 10},
        "base_modifier_combos": [], "modifier_hosts": {},
    }
    return {"schema": "upb-phonetic-coverage/1",
            "pools": [{"pool": "donor", "pooled": pooled,
                       "languages": {"kab": pooled, "fr": fr}}]}


def measured_cell(**over):
    cell = {"checkpoint": "ck1", "segment": "zˤ", "language": "kab",
            "host": "z", "modifier": "pharyngealized",
            "target_scored": 40, "target_hit": 30,
            "twin_scored": 40, "twin_marked": 2,
            "target_read": 40, "twin_read": 40, "calibrated": True}
    cell.update(over)
    return cell


def build(tmp_path, cells, coverage=None, exposure=None, checkpoints=None, **kw):
    cells_path = write_jsonl(tmp_path, "cells.jsonl", cells)
    loaded, _info = ca.load_cells(cells_path)
    index = ca._empty_index()
    if coverage is not None:
        index = ca.parse_coverage_data(coverage, "coverage", "fixture")
    entries, has_join, joint = [], False, None
    if exposure is not None:
        exp_path = write_json(tmp_path, "exposure.json", exposure)
        entries, einfo = ca.load_exposure_file(exp_path)
        has_join, joint = True, einfo["kind"]
    return ca.build_atlas(loaded, coverage_index=index, exposure_entries=entries,
                          exposure_has_join=has_join, exposure_joint_kind=joint,
                          checkpoints=checkpoints, **kw)


def row_for(rows, segment, checkpoint="ck1", language="kab"):
    matches = [r for r in rows if r["segment"] == segment
               and r["checkpoint"] == checkpoint and r["language"] == language]
    assert len(matches) == 1, matches
    return matches[0]


# ---------------------------------------------------------------- Wilson

def test_wilson_known_values():
    lo, hi = ca.wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=0.001)
    lo, hi = ca.wilson_interval(10, 10)
    assert lo == pytest.approx(0.7225, abs=0.001) and hi == 1.0
    lo, hi = ca.wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=0.001)
    assert hi == pytest.approx(0.5962, abs=0.001)
    assert ca.wilson_interval(0, 0) == (None, None)
    with pytest.raises(ValueError):
        ca.wilson_interval(11, 10)


def test_wilson_monotonicity_and_narrowing():
    los = [ca.wilson_interval(k, 40)[0] for k in range(41)]
    his = [ca.wilson_interval(k, 40)[1] for k in range(41)]
    assert all(b >= a for a, b in zip(los, los[1:]))
    assert all(b >= a for a, b in zip(his, his[1:]))

    def width(k, n):
        lo, hi = ca.wilson_interval(k, n)
        return hi - lo

    assert width(50, 100) < width(5, 10)  # same share, more tokens -> narrower
    assert width(19, 33) > width(190, 330)


# ---------------------------------------------------------------- grades

def test_grade_measured_when_all_floors_met(tmp_path):
    rows, summary = build(tmp_path, [measured_cell()], coverage=coverage_doc())
    row = row_for(rows, "zˤ")
    assert row["evidence_grade"] == "MEASURED"
    assert row["grade_reasons"] == []
    assert row["target_recall"] == pytest.approx(0.75)
    assert row["twin_false_alarm"] == pytest.approx(0.05)
    assert row["target_recall_ci95"][1] > row["target_recall_ci95"][0]
    assert summary["counts_by_grade"]["MEASURED"] == 1
    assert summary["thresholds"] == {"coverage_min_fraction": 0.9,
                                     "coverage_min_count": 20,
                                     "min_speakers": 0,
                                     "twin_preserved_min": None}


@pytest.mark.parametrize("over,reason", [
    ({"target_scored": 5, "target_hit": 4, "target_read": 5},
     "target_scored_below_min_count"),
    ({"twin_scored": 5, "twin_marked": 0, "twin_read": 5},
     "twin_scored_below_min_count"),
    ({"target_read": 400}, "target_coverage_fraction_below_min"),   # 40/400 = 0.1
    ({"twin_read": 400}, "twin_coverage_fraction_below_min"),
    ({"calibrated": None}, "calibrated_missing_or_not_true"),
])
def test_grade_inconclusive_transitions(tmp_path, over, reason):
    cell = measured_cell(**over)
    if over.get("calibrated") is None:
        del cell["calibrated"]
    rows, _ = build(tmp_path, [cell], coverage=coverage_doc())
    row = row_for(rows, "zˤ")
    assert row["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert reason in row["grade_reasons"]


def test_grade_inconclusive_when_read_missing_fraction_unverifiable(tmp_path):
    cell = measured_cell()
    del cell["target_read"], cell["twin_read"]
    rows, _ = build(tmp_path, [cell])
    row = row_for(rows, "zˤ")
    assert row["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert "target_read_missing_fraction_unverifiable" in row["grade_reasons"]
    assert "twin_read_missing_fraction_unverifiable" in row["grade_reasons"]
    # The same cell IS measured when the fraction floor is disabled by the caller.
    rows2, _ = build(tmp_path, [cell], coverage_min_fraction=0.0)
    assert row_for(rows2, "zˤ")["evidence_grade"] == "MEASURED"


def test_thresholds_are_parameters_not_secrets(tmp_path):
    cell = measured_cell(target_scored=5, target_hit=4, target_read=5,
                         twin_scored=5, twin_marked=0, twin_read=5)
    rows, _ = build(tmp_path, [cell], coverage_min_count=5,
                    coverage_min_fraction=1.0)
    assert row_for(rows, "zˤ")["evidence_grade"] == "MEASURED"
    with pytest.raises(ValueError):
        ca.build_atlas([], coverage_min_fraction=1.5)
    with pytest.raises(ValueError):
        ca.build_atlas([], coverage_min_count=0)


# ---------------------------------------------------------------- Manski bounds / unsupported / speakers / twin-preserved

def test_manski_bounds_beside_observed_rates(tmp_path):
    assert ca.manski_bounds(19, 33, 33) == [0.575758, 0.575758]
    assert ca.manski_bounds(19, 33, None) is None
    cell = measured_cell(target_scored=30, target_hit=15, target_read=40,
                         twin_scored=30, twin_marked=3, twin_read=40)
    rows, _ = build(tmp_path, [cell])
    row = row_for(rows, "zˤ")
    assert row["target_recall"] == pytest.approx(0.5)
    assert row["target_recall_bounds"] == [0.375, 0.625]  # 15/40 .. (15+10)/40
    assert row["twin_false_alarm"] == pytest.approx(0.1)
    assert row["twin_fa_bounds"] == [0.075, 0.325]
    rows2, _ = build(tmp_path, [measured_cell()])
    row2 = row_for(rows2, "zˤ")
    assert row2["target_recall_bounds"] == [0.75, 0.75]  # full coverage collapses
    no_reads = measured_cell()
    del no_reads["target_read"], no_reads["twin_read"]
    rows3, _ = build(tmp_path, [no_reads])
    row3 = row_for(rows3, "zˤ")
    assert row3["target_recall_bounds"] is None and row3["twin_fa_bounds"] is None


def test_unsupported_instrument_on_explicit_calibrated_false(tmp_path):
    rows, summary = build(tmp_path, [measured_cell(calibrated=False)])
    row = row_for(rows, "zˤ")
    assert row["evidence_grade"] == "UNSUPPORTED_INSTRUMENT"
    assert "calibrated_explicitly_false" in row["grade_reasons"]
    assert summary["counts_by_grade"]["UNSUPPORTED_INSTRUMENT"] == 1
    assert summary["per_checkpoint"]["ck1"]["UNSUPPORTED_INSTRUMENT"] == 1
    # Absent calibration keeps the old sample semantics (not unsupported).
    cell = measured_cell()
    del cell["calibrated"]
    rows2, _ = build(tmp_path, [cell])
    row2 = row_for(rows2, "zˤ")
    assert row2["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert "calibrated_missing_or_not_true" in row2["grade_reasons"]


def test_speaker_floor_and_passthrough(tmp_path):
    cell = measured_cell(n_speakers=2, n_utterances=40)
    rows, _ = build(tmp_path, [cell])
    row = row_for(rows, "zˤ")
    assert row["n_speakers"] == 2 and row["n_utterances"] == 40
    assert row["evidence_grade"] == "MEASURED"  # default 0 = ungated
    rows2, _ = build(tmp_path, [cell], min_speakers=3)
    row2 = row_for(rows2, "zˤ")
    assert row2["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert "n_speakers_below_min" in row2["grade_reasons"]
    rows3, _ = build(tmp_path, [cell], min_speakers=2)
    assert row_for(rows3, "zˤ")["evidence_grade"] == "MEASURED"
    rows4, _ = build(tmp_path, [measured_cell()], min_speakers=1)
    row4 = row_for(rows4, "zˤ")
    assert row4["n_speakers"] is None
    assert row4["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert "n_speakers_missing_min_unverifiable" in row4["grade_reasons"]


def test_twin_preserved_gate(tmp_path):
    cell = measured_cell(twin_preserved_hit=36)  # 36/40 = 0.9 preserved
    rows, _ = build(tmp_path, [cell])
    row = row_for(rows, "zˤ")
    assert row["twin_preserved"] == pytest.approx(0.9)
    assert row["evidence_grade"] == "MEASURED"  # default None = ungated
    rows2, _ = build(tmp_path, [cell], twin_preserved_min=0.95)
    row2 = row_for(rows2, "zˤ")
    assert row2["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert "twin_preserved_below_min" in row2["grade_reasons"]
    rows3, _ = build(tmp_path, [cell], twin_preserved_min=0.9)
    assert row_for(rows3, "zˤ")["evidence_grade"] == "MEASURED"
    rows4, _ = build(tmp_path, [measured_cell()], twin_preserved_min=0.5)
    row4 = row_for(rows4, "zˤ")
    assert row4["twin_preserved"] is None
    assert "twin_preserved_missing_min_unverifiable" in row4["grade_reasons"]
    with pytest.raises(ValueError, match="twin_preserved_hit"):
        build(tmp_path, [measured_cell(twin_preserved_hit=41)])


# ---------------------------------------------------------------- coverage / no-evidence

def test_coverage_join_does_not_fabricate_competence(tmp_path):
    rows, summary = build(tmp_path, [measured_cell()], coverage=coverage_doc(),
                          checkpoints=["ck1"])
    q = row_for(rows, "q")  # in coverage (kab), but no cell
    assert q["evidence_grade"] == "NO_EVIDENCE"
    assert q["target_recall"] is None and q["twin_false_alarm"] is None
    assert q["target_scored"] is None
    assert q["symbolic_coverage"]["segment_present"] is True
    assert q["symbolic_coverage"]["segment_present_in_language"] is True
    assert summary["counts_by_grade"]["NO_EVIDENCE"] >= 1
    # A segment measured in kab but covered only in fr is NO_EVIDENCE for fr.
    y = row_for(rows, "y", language="fr")
    assert y["evidence_grade"] == "NO_EVIDENCE"
    # The measured row carries the symbolic join beside its measurement.
    z = row_for(rows, "zˤ")
    assert z["symbolic_coverage"]["combo_present"] is True
    assert z["symbolic_coverage"]["host_present"] is True
    assert z["symbolic_coverage"]["modifier_present"] is True


def test_coverage_absent_segment_is_false_not_missing(tmp_path):
    cell = measured_cell(segment="ʃ", host="ʃ", modifier=None)
    rows, _ = build(tmp_path, [cell], coverage=coverage_doc())
    row = row_for(rows, "ʃ")
    assert row["symbolic_coverage"]["segment_present"] is False
    assert row["symbolic_coverage"]["modifier_present"] is None  # not specified in cell


def test_no_coverage_join_leaves_symbolic_null(tmp_path):
    rows, _ = build(tmp_path, [measured_cell()])
    row = row_for(rows, "zˤ")
    assert row["symbolic_coverage"]["segment_present"] is None
    assert row["symbolic_coverage"]["source"] is None


def test_profile_card_join_and_expected_exposure(tmp_path):
    pooled = coverage_doc()["pools"][0]["pooled"]
    card = {"schema": "upb-dataset-profile/1",
            "phonetic_inventory": {"pooled": pooled, "languages": {"kab": pooled}},
            "exposure": {"status": "computed",
                         "label": "EXPECTED exposure under uniform sampling",
                         "segments": {"zˤ": 12.5}}}
    rows, _ = build(tmp_path, [measured_cell()], coverage=card)
    # build() treats the dict as coverage; profile parsing is the same index path.
    row = row_for(rows, "zˤ")
    assert row["symbolic_coverage"]["source"] in ("coverage", "profile", "coverage+profile")
    assert row["evidence_grade"] == "MEASURED"  # coverage never invents a grade change


# ---------------------------------------------------------------- exposure

def test_expected_exposure_never_relabelled_realised(tmp_path):
    rows, _ = build(tmp_path, [measured_cell(), measured_cell(segment="q", host=None,
                                                              modifier=None)],
                    exposure={"kind": "expected", "counts": {"zˤ": 42.0}})
    z = row_for(rows, "zˤ")
    # segment-only (unscoped) counts prove pool presence, never scoped exposure:
    # present/count stay false/null (Neon final-forms leak fix).
    assert z["exposure_kind"] == "expected" and z["exposure_present"] is False
    assert z["exposure_count"] is None and z["exposure_segment_in_pool"] is True
    assert z["exposure_scope"] == "segment_only"
    assert z["exposure"]["kind"] == "expected"
    q = row_for(rows, "q")
    assert q["exposure_present"] is False and q["exposure_kind"] == "expected"


def test_opaque_hit_definition_cannot_reach_measured(tmp_path):
    # Regression (Neon final forms): an explicitly opaque target_hit definition
    # must never grade MEASURED alongside joint counts.
    rows, _ = build(tmp_path, [measured_cell(target_hit_definition="target_hit_as_supplied")])
    row = row_for(rows, "zˤ")
    assert row["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert "hit_definition_not_joint" in row["grade_reasons"]


def test_scoped_exposure_matches_language(tmp_path):
    rows, _ = build(tmp_path, [measured_cell()],
                    exposure={"kind": "expected", "entries": [
                        {"segment": "zˤ", "count": 7, "language": "kab"}]})
    row = row_for(rows, "zˤ")
    assert row["exposure_present"] is True and row["exposure_count"] == 7
    assert row["exposure_scope"] == "language+segment"


def test_exposure_kind_is_mandatory_and_label_refusal(tmp_path):
    with pytest.raises(ValueError, match="kind"):
        build(tmp_path, [measured_cell()], exposure={"counts": {"zˤ": 1}})
    with pytest.raises(ValueError, match="refusing to label expected"):
        build(tmp_path, [measured_cell()],
              exposure={"kind": "realised",
                        "label": "EXPECTED exposure under uniform sampling",
                        "counts": {"zˤ": 1}})
    with pytest.raises(ValueError, match="kind"):
        build(tmp_path, [measured_cell()], exposure={"kind": "counted", "counts": {}})


def test_exposure_lookup_explicit_beats_profile_derived():
    entries = [
        {"segment": "q", "checkpoint": None, "language": None, "host": None,
         "modifier": None, "count": 2.0, "kind": "expected", "priority": 2},
        {"segment": "q", "checkpoint": None, "language": None, "host": None,
         "modifier": None, "count": 99.0, "kind": "realised", "priority": 1},
    ]
    got = ca.exposure_lookup(entries, True, "realised", "q", "ck1", "kab", None, None)
    # Priority still selects the explicit entry (kind realised), but both
    # entries are segment-only, so no scoped count is exposed (leak fix).
    assert got["kind"] == "realised" and got["count"] is None
    assert got["present"] is False and got["segment_in_pool"] is True


def test_scoped_exposure_entries(tmp_path):
    exposure = {"kind": "realised", "entries": [
        {"checkpoint": "ck1", "language": "kab", "segment": "zˤ",
         "host": "z", "modifier": "pharyngealized", "count": 99}]}
    rows, _ = build(tmp_path, [measured_cell()], exposure=exposure)
    row = row_for(rows, "zˤ")
    assert row["exposure_kind"] == "realised" and row["exposure_present"] is True
    assert row["exposure_languages"] == ["kab"]
    assert row["exposure_hosts"] == ["z"]
    assert row["exposure_checkpoints"] == ["ck1"]


# ---------------------------------------------------------------- adapters / fail-closed

def test_identity_calib_adapter_is_lossy_and_never_measured(tmp_path):
    apply_doc = {
        "schema": "upb-identity-apply/1", "calibration": "q-vs-k",
        "calibration_status": "validated", "status": "COMPLETE",
        "systems": {"SYS1": {"q": {"tokens": 33, "read": 33, "judged_positive": 19,
                                   "share": 0.5758, "probe_scored": 33,
                                   "probe_marked": 19, "marked_and_judged_positive": 19}}},
    }
    path = write_json(tmp_path, "apply.json", apply_doc)
    cells, info = ca.load_cells(path)
    assert info["source_kind"] == "identity_calib_apply"
    rows, _ = ca.build_atlas(cells)
    assert len(rows) == 1
    row = rows[0]
    assert row["checkpoint"] == "SYS1" and row["segment"] == "q"
    assert row["target_scored"] == 33 and row["target_hit"] == 19
    assert row["twin_scored"] is None and row["language"] is None
    assert row["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert "twin_scored_missing" in row["grade_reasons"]
    assert row["adapter_extra"]["probe_marked"] == 19  # preserved, not used as twin


def test_joint_table_adapter_uses_joint_count_only(tmp_path):
    joint = {"systems": {"W2": {"zˤ|z": {
        "target_read": 40, "target_scored": 40, "marked": 38,
        "marked_and_identity": 30, "twin_read": 40, "twin_scored": 40,
        "twin_marked": 2, "twin_decoded_twin": 38, "calibrated": True}}}}
    cells, info = ca.load_cells(write_json(tmp_path, "joint.json", joint))
    assert info["source_kind"] == "joint_table"
    rows, _ = ca.build_atlas(cells)
    assert rows[0]["target_hit"] == 30  # joint count, not marked=38
    assert rows[0]["target_hit_definition"] == "marked_and_identity_joint"
    assert rows[0]["evidence_grade"] == "MEASURED"
    assert rows[0]["twin_preserved"] == pytest.approx(0.95)  # twin_decoded_twin/twin_read
    assert rows[0]["adapter_extra"]["marked"] == 38

    joint["systems"]["W2"]["zˤ|z"].pop("marked_and_identity")
    joint["systems"]["W2"]["zˤ|z"].pop("calibrated")
    cells, _ = ca.load_cells(write_json(tmp_path, "joint2.json", joint))
    rows, _ = ca.build_atlas(cells)
    assert rows[0]["target_hit"] is None
    assert rows[0]["evidence_grade"] == "INCONCLUSIVE_SAMPLE"
    assert "target_hit_missing" in rows[0]["grade_reasons"]


def test_generic_cell_rejects_marked_only_and_bad_counts(tmp_path):
    bad = measured_cell()
    del bad["target_hit"]
    bad["marked"] = 30
    with pytest.raises(ValueError, match="target_hit"):
        build(tmp_path, [bad])
    with pytest.raises(ValueError, match="exceeds"):
        build(tmp_path, [measured_cell(target_hit=41)])
    with pytest.raises(ValueError, match="exceeds"):
        build(tmp_path, [measured_cell(target_scored=41, target_read=40)])
    dup = measured_cell()
    with pytest.raises(ValueError, match="duplicate"):
        build(tmp_path, [dup, dict(dup)])
    missing_lang = measured_cell()
    del missing_lang["language"]
    with pytest.raises(ValueError, match="language"):
        build(tmp_path, [missing_lang])


def test_json_list_and_single_object_cells(tmp_path):
    loaded, _ = ca.load_cells(write_json(tmp_path, "list.json", [measured_cell()]))
    assert len(loaded) == 1
    loaded, _ = ca.load_cells(write_json(tmp_path, "one.json", measured_cell()))
    assert len(loaded) == 1


# ---------------------------------------------------------------- CLI / determinism

def test_cli_determinism_and_summary(tmp_path, capsys):
    cells_path = write_jsonl(tmp_path, "cells.jsonl",
                             [measured_cell(),
                              measured_cell(segment="k", host=None, modifier=None,
                                              target_hit=5)])
    cov_path = write_json(tmp_path, "cov.json", coverage_doc())
    exp_path = write_json(tmp_path, "exp.json",
                          {"kind": "expected", "counts": {"zˤ": 10}})
    outs = []
    for i in (1, 2):
        out = tmp_path / f"atlas{i}.jsonl"
        summary = tmp_path / f"summary{i}.json"
        rc = ca.main(["--cells", str(cells_path), "--checkpoint", "ck1",
                      "--coverage", str(cov_path), "--exposure", str(exp_path),
                      "--out", str(out), "--summary", str(summary)])
        assert rc == 0
        outs.append((out.read_bytes(), summary.read_bytes()))
    assert outs[0] == outs[1]  # byte-identical rerun
    lines = outs[0][0].decode("utf-8").splitlines()
    rows = [json.loads(x) for x in lines]
    keys = [(r["checkpoint"], r["segment"], r["language"] or "")
            for r in rows]
    assert keys == sorted(keys)
    summary = json.loads(outs[0][1])
    assert summary["schema"] == "upb-capability-atlas-summary/1"
    assert summary["per_checkpoint"]["ck1"]["total"] == len(rows)


def test_cli_fail_closed_on_missing_field(tmp_path, capsys):
    bad = measured_cell()
    del bad["twin_marked"]
    cells_path = write_jsonl(tmp_path, "bad.jsonl", [bad])
    out = tmp_path / "atlas.jsonl"
    rc = ca.main(["--cells", str(cells_path), "--out", str(out)])
    assert rc == 2
    assert not out.exists()
    assert "error:" in capsys.readouterr().err

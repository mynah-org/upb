"""Pure tests for experiments/prosody/transfer_matrix.py (synthetic fixtures only).

No torch, no worker/network. Atlas fixtures are hand-written rows in the
capability_atlas output schema; one integration test builds an atlas
with capability_atlas itself and feeds it here.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tm = _load("transfer_matrix", "experiments/prosody/transfer_matrix.py")
ca = _load("capability_atlas_for_transfer_test", "experiments/prosody/capability_atlas.py")


def atlas_row(**over):
    row = {
        "schema": "upb-capability-atlas-row/1",
        "checkpoint": "ck1", "segment": "tˤ", "language": "fr",
        "host": "t", "modifier": "pharyngealized", "context": None, "trait": None,
        "cell_kind": None, "calibrated": True,
        "target_scored": 40, "target_hit": 28,  # recall 0.7
        "twin_scored": 40, "twin_marked": 1,
        "target_recall": 0.7, "twin_false_alarm": 0.025,
        "target_recall_ci95": [0.55, 0.83],
        "evidence_grade": "MEASURED",
        "exposure_kind": "realised", "exposure_present": False,
        "exposure_scope": None, "exposure_languages": None,
        "exposure_hosts": None, "exposure_checkpoints": None,
    }
    row.update(over)
    return row


def donor_row(**over):
    """In-exposure reference for trait pharyngealized on host z / kab, recall 0.9."""
    row = atlas_row(segment="zˤ", language="kab", host="z", target_hit=36,
                    target_recall=0.9, exposure_present=True,
                    exposure_languages=["kab"], exposure_hosts=["z"],
                    exposure_checkpoints=["ck1"])
    row.update(over)
    return row


def write_atlas(tmp_path, rows, name="atlas.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def matrix_for(tmp_path, rows, name="atlas.jsonl", **kw):
    loaded = tm.load_atlas(write_atlas(tmp_path, rows, name))
    return tm.build_matrix(loaded, **kw)


def find(matrix, trait=None, segment=None, kind=None):
    out = [r for r in matrix
           if (trait is None or r["trait"] == trait)
           and (segment is None or r["segment"] == segment)
           and (kind is None or r["kind"] == kind)]
    return out


# ---------------------------------------------------------------- forward decidability

def test_forward_decidable_when_not_in_exposure_join(tmp_path):
    matrix, summary = matrix_for(tmp_path, [donor_row(), atlas_row()])
    fwd = find(matrix, trait="pharyngealized", kind="forward")
    assert len(fwd) == 1
    row = fwd[0]
    # No designated parent: descriptive only, never MEASURED transfer
    # (Neon final-forms BLOCKING fix); the atlas grade travels separately.
    assert row["grade"] == "DESCRIPTIVE_NO_PARENT"
    assert row["transfer_grade"] == "DESCRIPTIVE_NO_PARENT"
    assert row["evidence_grade"] == "MEASURED"
    assert row["donor_floor_applied"] is None
    assert row["recall"] == 0.7 and row["false_alarm"] == 0.025
    assert row["donor_host_recall"] == 0.9 and row["donor_n"] == 1
    assert row["gap"] == pytest.approx(0.2)
    assert row["recipient_language"] == "fr" and row["recipient_host"] == "t"
    assert row["transfer_axis"] == "cross_language"  # donor kab -> recipient fr
    assert row["delta_vs_parent"] is None and row["donor_status"] == "donor_floor_not_set"
    assert summary["omitted_in_exposure"] == 1  # the donor row itself is not transfer
    assert "counts_by_kind_grade" not in summary  # axes are never pooled in summaries
    assert summary["counts_by_axis_kind_grade"]["cross_language"]["forward"]["DESCRIPTIVE_NO_PARENT"] == 1


def test_unknown_exposure_kind_is_inconclusive_forward(tmp_path):
    rows = [atlas_row(exposure_kind="unknown", exposure_present=True),
            atlas_row(segment="y", host=None, modifier=None, trait=None,
                      exposure_kind=None, exposure_present=None, target_recall=0.8)]
    matrix, _ = matrix_for(tmp_path, rows)
    fwd = find(matrix, kind="forward")
    assert len(fwd) == 2
    assert all(r["grade"] == "INCONCLUSIVE_FORWARD" for r in fwd)
    assert all("exposure_kind_unknown_or_missing" in r["reasons"] for r in fwd)


def test_segment_only_exposure_cannot_decide_language_forward(tmp_path):
    row = atlas_row(exposure_kind="expected", exposure_present=True,
                    exposure_scope="segment_only")
    matrix, _ = matrix_for(tmp_path, [row])
    fwd = find(matrix, kind="forward")
    assert len(fwd) == 1
    assert fwd[0]["grade"] == "INCONCLUSIVE_FORWARD"
    assert "exposure_scope_segment_only" in fwd[0]["reasons"]


def test_scoped_exposure_language_novelty_and_in_exposure(tmp_path):
    # Segment exposed in kab only; measured in fr -> decidably forward.
    fwd_row = atlas_row(exposure_present=True, exposure_languages=["kab"],
                        exposure_hosts=["t", "z"])
    matrix, _ = matrix_for(tmp_path, [fwd_row])
    fwd = find(matrix, kind="forward")[0]
    assert fwd["grade"] == "DESCRIPTIVE_NO_PARENT" and fwd["evidence_grade"] == "MEASURED"
    # Same segment measured in kab (inside the exposed set) -> omitted, not forward.
    in_row = atlas_row(language="kab", exposure_present=True,
                       exposure_languages=["kab"], exposure_hosts=["t", "z"])
    matrix, summary = matrix_for(tmp_path, [in_row], name="atlas2.jsonl")
    assert find(matrix, kind="forward") == []
    assert summary["omitted_in_exposure"] == 1


def test_inconclusive_atlas_grade_stays_inconclusive(tmp_path):
    row = atlas_row(evidence_grade="INCONCLUSIVE")
    matrix, _ = matrix_for(tmp_path, [row])
    fwd = find(matrix, kind="forward")[0]
    # Without a designated parent the transfer grade is descriptive; the
    # atlas inconclusive grade is preserved separately, never MEASURED.
    assert fwd["grade"] == "DESCRIPTIVE_NO_PARENT"
    assert fwd["evidence_grade"] == "INCONCLUSIVE"


def test_no_evidence_rows_are_omitted_not_zero(tmp_path):
    rows = [atlas_row(evidence_grade="NO_EVIDENCE", target_recall=None,
                      twin_false_alarm=None)]
    matrix, summary = matrix_for(tmp_path, rows)
    assert matrix == []
    assert summary["omitted_no_evidence"] == 1


# ---------------------------------------------------------------- backward / donor gap

def test_backward_flagged_cell(tmp_path):
    row = atlas_row(cell_kind="backward", exposure_present=True,
                    exposure_languages=["fr"], exposure_hosts=["t"])
    matrix, summary = matrix_for(tmp_path, [row])
    back = find(matrix, kind="backward")
    assert len(back) == 1 and back[0]["grade"] == "MEASURED"
    assert summary["omitted_in_exposure"] == 0


def test_small_gap_from_worse_donor_is_reported_with_donor(tmp_path):
    weak_donor = donor_row(target_recall=0.5)
    recipient = atlas_row(target_recall=0.45)
    matrix, _ = matrix_for(tmp_path, [weak_donor, recipient])
    row = find(matrix, kind="forward")[0]
    # Gap is small ONLY because the donor is weak; both numbers travel together.
    assert row["donor_host_recall"] == 0.5
    assert row["gap"] == pytest.approx(0.05)
    assert tm.ABUSE_WARNING.startswith("A smaller donor-host gap caused by worse donor")


def test_no_measured_donor_means_no_gap(tmp_path):
    weak = donor_row(evidence_grade="INCONCLUSIVE")  # cannot serve as donor reference
    matrix, _ = matrix_for(tmp_path, [weak, atlas_row()])
    row = find(matrix, kind="forward")[0]
    assert row["donor_host_recall"] is None and row["gap"] is None and row["donor_n"] == 0


# ---------------------------------------------------------------- parent / axis / donor floor

def parent_row(**over):
    row = atlas_row(checkpoint="P")
    row.update(over)
    return row


def test_parent_checkpoint_required_for_forward_measured(tmp_path):
    rows = [
        parent_row(),  # P: tˤ fr host t recall 0.7 -> use a distinct parent recall below
        atlas_row(),   # ck1 tˤ fr host t recall 0.7
        atlas_row(segment="sˤ", host="s", target_recall=0.5),  # no parent row for s
        atlas_row(segment="k", host="k", modifier=None, trait=None,
                  language="fr", cell_kind="backward", target_recall=0.85),
    ]
    rows[0]["target_recall"] = 0.4
    matrix, _ = matrix_for(tmp_path, rows, parent_checkpoint="P")
    fwd_t = [r for r in find(matrix, segment="tˤ", kind="forward")
             if r["checkpoint"] == "ck1"][0]
    assert fwd_t["grade"] == "MEASURED"
    assert fwd_t["delta_vs_parent"] == pytest.approx(0.3)
    fwd_s = [r for r in find(matrix, segment="sˤ", kind="forward")
             if r["checkpoint"] == "ck1"][0]
    assert fwd_s["grade"] == "INCONCLUSIVE_FORWARD"
    assert "parent_missing" in fwd_s["reasons"] and fwd_s["delta_vs_parent"] is None
    back = find(matrix, segment="k", kind="backward")
    assert back[0]["grade"] == "MEASURED" and back[0]["delta_vs_parent"] is None
    # Without a designated parent: descriptive rows only (schema fail-closed).
    matrix2, _ = matrix_for(tmp_path, rows, name="atlas2.jsonl")
    s2 = [r for r in find(matrix2, segment="sˤ", kind="forward")
          if r["checkpoint"] == "ck1"][0]
    assert s2["grade"] == "DESCRIPTIVE_NO_PARENT" and s2["delta_vs_parent"] is None
    assert s2["evidence_grade"] == "MEASURED"


def test_transfer_axes(tmp_path):
    speaker = atlas_row(language="kab", prompt_speaker_kind="heldout",
                        donor_speaker_kind="donor_voice",
                        exposure_present=False, exposure_languages=["kab"])
    matrix, _ = matrix_for(tmp_path, [speaker])
    assert find(matrix, kind="forward")[0]["transfer_axis"] == "cross_speaker"
    same_lang = atlas_row(language="fr", exposure_present=False,
                          exposure_languages=["fr"])
    matrix2, _ = matrix_for(tmp_path, [same_lang], name="b.jsonl")
    assert find(matrix2, kind="forward")[0]["transfer_axis"] == "host_composition"
    # Speaker kind differing from donor-reference prompt kinds (no explicit donor kind).
    donor = donor_row(prompt_speaker_kind="donor_voice")
    fwd = atlas_row(prompt_speaker_kind="heldout", exposure_present=False)
    matrix3, _ = matrix_for(tmp_path, [donor, fwd], name="c.jsonl")
    assert find(matrix3, kind="forward")[0]["transfer_axis"] == "cross_speaker"


def test_donor_floor_tags(tmp_path):
    rows = [donor_row(), atlas_row()]  # donor recall 0.9
    matrix, _ = matrix_for(tmp_path, rows, donor_floor=0.8)
    row = find(matrix, kind="forward")[0]
    assert row["donor_status"] == "DONOR_MEETS_FLOOR"
    matrix2, _ = matrix_for(tmp_path, rows, name="f2.jsonl", donor_floor=0.95)
    row2 = find(matrix2, kind="forward")[0]
    assert row2["donor_status"] == "DONOR_NOT_ACQUIRED"
    assert "gap_not_interpretable_donor_not_acquired" in row2["reasons"]
    assert row2["gap"] == pytest.approx(0.2)  # arithmetic retained, tagged forbidden
    matrix3, _ = matrix_for(tmp_path, rows, name="f3.jsonl")
    assert find(matrix3, kind="forward")[0]["donor_status"] == "donor_floor_not_set"


# ---------------------------------------------------------------- anchors (Pareto)

def _pareto(anchors, checkpoint, axis):
    return [p for p in anchors["pareto"]
            if p["checkpoint"] == checkpoint and p["transfer_axis"] == axis][0]


def test_pareto_matched_intersection_fallback_and_worst_backward(tmp_path):
    rows = [
        donor_row(),                                                        # ck1 donor kab 0.9
        donor_row(checkpoint="ck2", target_recall=0.85),                    # ck2 donor kab
        atlas_row(),                                                        # ck1 t fr 0.7
        atlas_row(segment="sˤ", host="s", target_recall=0.5, false_alarm=0.5,
                  twin_false_alarm=0.5),                                    # ck1 s fr, twin damaged
        atlas_row(checkpoint="ck2"),                                        # ck2 t fr 0.7? -> 0.6 below
        atlas_row(checkpoint="ck2", segment="y", host=None, modifier=None,
                  trait=None, target_recall=0.9),                           # y: ck2 only, unmatched
    ]
    rows[4]["target_recall"] = 0.6
    # Parent P rows make forward transfer MEASURED (delta basis, not recall
    # fallback): t/fr recall 0.2, s/fr recall 0.1.
    rows.append(atlas_row(checkpoint="P", target_recall=0.2))
    rows.append(atlas_row(checkpoint="P", segment="sˤ", host="s", target_recall=0.1))
    loaded = tm.load_atlas(write_atlas(tmp_path, rows))
    retention = {"arms": {"ck1": {"status": "OK", "languages": {
        "kab": {"paired": {"mean_change": 0.02, "interval95": [0.0, 0.04],
                           "items_paired": 12}},
        "cs": {"paired": {"mean_change": -0.01, "interval95": [-0.03, 0.01],
                          "items_paired": 12}}}}}}
    matrix, _ = tm.build_matrix(loaded, retention, parent_checkpoint="P")
    anchors = tm.anchor_scores(matrix, checkpoints=["ck1", "ck2", "P"],
                               parent_checkpoint="P", twin_fa_max=0.15)
    assert anchors["status"] == "COMPUTED"
    assert anchors["matched_traits"] == [{"trait": "pharyngealized",
                                          "trait_kind": "modifier"}]
    cell = _pareto(anchors, "ck1", "cross_language")
    assert cell["matched_n"] == 2
    assert cell["min_delta_vs_parent"] == pytest.approx(0.4)
    assert cell["median_delta_vs_parent"] == pytest.approx(0.45)
    assert cell["delta_basis"] == "delta_vs_parent"
    assert cell["twin_damaged_cells"] == 1
    assert cell["worst_backward_delta"] is None  # retention rows sit on host_composition
    host_cell = _pareto(anchors, "ck1", "host_composition")
    assert host_cell["matched_n"] == 0 and host_cell["min_delta_vs_parent"] is None
    assert host_cell["worst_backward_delta"] == pytest.approx(0.02)
    assert host_cell["twin_damaged_cells"] == 0
    ck2_cell = _pareto(anchors, "ck2", "cross_language")
    assert ck2_cell["matched_n"] == 1 and ck2_cell["median_delta_vs_parent"] == pytest.approx(0.4)
    assert ck2_cell["worst_backward_delta"] is None
    blob = json.dumps(anchors, ensure_ascii=False)
    assert "mean_forward_recall" not in blob and "anchors" not in anchors


def test_pareto_uses_delta_vs_parent_when_parent_designated(tmp_path):
    rows = [
        parent_row(target_recall=0.4),                                        # P t fr host t
        parent_row(segment="sˤ", host="s", target_recall=0.3),               # P s fr host s
        donor_row(), donor_row(checkpoint="ck2", target_recall=0.85),
        atlas_row(),                                                         # ck1 t 0.7
        atlas_row(segment="sˤ", host="s", target_recall=0.5),                # ck1 s 0.5
        atlas_row(checkpoint="ck2", target_recall=0.6),                      # ck2 t 0.6
    ]
    loaded = tm.load_atlas(write_atlas(tmp_path, rows))
    matrix, _ = tm.build_matrix(loaded, parent_checkpoint="P")
    anchors = tm.anchor_scores(matrix, checkpoints=["ck1", "ck2", "P"],
                               parent_checkpoint="P")
    assert anchors["checkpoints"] == ["ck1", "ck2"]  # parent is reference, not candidate
    assert anchors["matched_traits"] == [{"trait": "pharyngealized",
                                          "trait_kind": "modifier"}]
    cell = _pareto(anchors, "ck1", "cross_language")
    assert cell["delta_basis"] == "delta_vs_parent"
    assert cell["min_delta_vs_parent"] == pytest.approx(0.2)    # 0.5 - 0.3
    assert cell["median_delta_vs_parent"] == pytest.approx(0.25)
    assert cell["twin_damaged_cells"] is None  # twin_fa_max unset
    ck2_cell = _pareto(anchors, "ck2", "cross_language")
    assert ck2_cell["min_delta_vs_parent"] == pytest.approx(0.2)  # 0.6 - 0.4


def test_anchor_refused_when_no_matched_traits(tmp_path):
    matrix, _ = matrix_for(tmp_path, [atlas_row(exposure_kind="unknown")])
    anchors = tm.anchor_scores(matrix)
    assert anchors["status"] == "INCONCLUSIVE"
    assert anchors["matched_traits"] == []
    assert all(p["matched_n"] == 0 for p in anchors["pareto"])
    assert all(p["twin_damaged_cells"] is None for p in anchors["pareto"])
    assert "mean_forward_recall" not in json.dumps(anchors)


# ---------------------------------------------------------------- retention pivot

def retention_doc():
    return {
        "schema": "upb-retention-curves/1",
        "parent": {"name": "W2", "languages": {"cs": {"corpus_per": 0.2}}},
        "arms": {
            "CK500": {"status": "OK", "languages": {
                "cs": {"corpus_per": 0.201, "parent_corpus_per": 0.2,
                       "paired": {"mean_change": 0.001, "interval95": [-0.01, 0.012],
                                  "items_paired": 12}},
                "fr": {"corpus_per": 0.11, "paired": {"mean_change": None,
                                                      "interval95": None,
                                                      "items_paired": 0}}}},
            "BROKEN": {"status": "ERROR", "error": "boom"},
        },
    }


def test_retention_pivot_per_language_backward_rows(tmp_path):
    loaded = tm.load_atlas(write_atlas(tmp_path, [atlas_row()]))
    matrix, summary = tm.build_matrix(loaded, retention_doc())
    back = [r for r in matrix if r["source"] == "retention_curves"]
    assert summary["retention_rows"] == 3
    cs = [r for r in back if r["language"] == "cs"][0]
    assert cs["kind"] == "backward" and cs["grade"] == "MEASURED"
    assert cs["paired_delta_per"] == pytest.approx(0.001)
    assert cs["interval95"] == [-0.01, 0.012] and cs["items_paired"] == 12
    assert cs["recall"] is None and cs["gap"] is None  # PER delta is not a recall
    fr = [r for r in back if r["language"] == "fr"][0]
    assert fr["grade"] == "INCONCLUSIVE"
    broken = [r for r in back if r["checkpoint"] == "BROKEN"][0]
    assert broken["grade"] == "INCONCLUSIVE" and broken["language"] is None
    # Every row (retention included) carries axis/delta/donor_status; backward delta stays null.
    assert all(r["transfer_axis"] == "host_composition" for r in back)
    assert all(r["delta_vs_parent"] is None for r in back)
    assert all(r["donor_status"] == "donor_floor_not_set" for r in back)
    # Retention rows never enter anchor scores (they are backward, trait-less).
    anchors = tm.anchor_scores(matrix)
    assert all(p["checkpoint"] != "CK500" for p in anchors["pareto"])


def test_retention_doc_without_arms_is_refused(tmp_path):
    with pytest.raises(ValueError, match="arms"):
        tm.build_matrix([], {"schema": "upb-retention-curves/1"})


# ---------------------------------------------------------------- malformed / CLI

def test_malformed_atlas_row_fails_closed(tmp_path):
    bad = atlas_row()
    del bad["checkpoint"]
    with pytest.raises(ValueError, match="checkpoint"):
        tm.load_atlas(write_atlas(tmp_path, [bad]))
    bad2 = atlas_row(exposure_kind="guessed")
    with pytest.raises(ValueError, match="exposure_kind"):
        tm.load_atlas(write_atlas(tmp_path, [bad2], name="bad2.jsonl"))


def test_cli_determinism_anchor_and_summary(tmp_path, capsys):
    atlas = write_atlas(tmp_path, [donor_row(), atlas_row()])
    retention = tmp_path / "ret.json"
    retention.write_text(json.dumps(retention_doc()), encoding="utf-8")
    blobs = []
    for i in (1, 2):
        out, anch, summ = (tmp_path / f"m{i}.jsonl", tmp_path / f"a{i}.json",
                           tmp_path / f"s{i}.json")
        rc = tm.main([str(atlas), "--retention", str(retention), "--out", str(out),
                      "--anchor-scores", str(anch), "--summary", str(summ)])
        assert rc == 0
        blobs.append((out.read_bytes(), anch.read_bytes(), summ.read_bytes()))
    assert blobs[0] == blobs[1]
    summary = json.loads(blobs[0][2])
    assert "smaller donor-host gap caused by worse donor performance is not " \
           "independence" in summary["abuse_warning"]
    # No --parent-checkpoint in this CLI run: forward is descriptive only and
    # no anchor trait can match (schema fail-closed, Neon final forms).
    assert summary["counts_by_axis_kind_grade"]["cross_language"]["forward"]["DESCRIPTIVE_NO_PARENT"] == 1
    assert summary["measured_forward_by_axis"]["cross_language"] == 0
    anchors_doc = json.loads(blobs[0][1])
    assert anchors_doc["schema"] == "upb-transfer-anchor-scores/2"
    assert anchors_doc["matched_traits"] == []
    assert "mean_forward_recall" not in json.dumps(anchors_doc)
    err = capsys.readouterr().err
    assert "wrote " in err and "donor-host gap" in err


def test_cli_fail_closed_no_output_on_bad_input(tmp_path, capsys):
    atlas = write_atlas(tmp_path, [atlas_row(exposure_kind=None)])
    # exposure_kind null alone is legal (undecidable); break the row instead:
    rows = [json.loads(atlas.read_text())]
    del rows[0]["checkpoint"]
    atlas.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    out = tmp_path / "m.jsonl"
    assert tm.main([str(atlas), "--out", str(out)]) == 2
    assert not out.exists()


# ---------------------------------------------------------------- integration with the atlas tool

def test_integration_atlas_to_transfer(tmp_path):
    def cell(**over):
        base = {"checkpoint": "ck1", "target_scored": 40, "twin_scored": 40,
                "target_read": 40, "twin_read": 40, "twin_marked": 1,
                "calibrated": True}
        base.update(over)
        return base

    cells = [
        cell(segment="zˤ", language="kab", host="z", modifier="pharyngealized",
             target_hit=36),
        cell(segment="tˤ", language="fr", host="t", modifier="pharyngealized",
             target_hit=28),
        cell(checkpoint="P", segment="tˤ", language="fr", host="t",
             modifier="pharyngealized", target_hit=8),
    ]
    cells_path = tmp_path / "cells.jsonl"
    cells_path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cells),
                          encoding="utf-8")
    exposure = {"kind": "realised", "entries": [
        {"checkpoint": "ck1", "language": "kab", "segment": "zˤ", "host": "z",
         "modifier": "pharyngealized", "count": 120}]}
    exp_path = tmp_path / "exp.json"
    exp_path.write_text(json.dumps(exposure, ensure_ascii=False), encoding="utf-8")
    atlas_path = tmp_path / "atlas.jsonl"
    assert ca.main(["--cells", str(cells_path), "--exposure", str(exp_path),
                    "--out", str(atlas_path)]) == 0

    loaded = tm.load_atlas(atlas_path)
    matrix, _summary = tm.build_matrix(loaded, parent_checkpoint="P")
    fwd = [r for r in find(matrix, trait="pharyngealized", kind="forward")
           if r["checkpoint"] == "ck1"]
    assert len(fwd) == 1
    assert fwd[0]["segment"] == "tˤ" and fwd[0]["grade"] == "MEASURED"
    assert fwd[0]["delta_vs_parent"] == pytest.approx(0.5)
    assert fwd[0]["donor_host_recall"] == pytest.approx(0.9)
    assert fwd[0]["gap"] == pytest.approx(0.2)
    assert fwd[0]["transfer_axis"] == "cross_language"
    assert fwd[0]["donor_status"] == "donor_floor_not_set"

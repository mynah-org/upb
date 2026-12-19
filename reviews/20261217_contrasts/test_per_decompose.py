#!/usr/bin/env python3
"""Pure tests for per_decompose align/item_components/decompose on synthetic items."""
import json

import per_decompose as pd


def test_align_ops():
    ops = pd.align(["a", "ç", "b"], ["a", "x", "b", "t"])
    assert ops == [("match", "a", "a"), ("sub", "ç", "x"), ("match", "b", "b"), ("ins", None, "t")]
    ops = pd.align(["a", "x"], ["a"])
    assert ops == [("match", "a", "a"), ("del", "x", None)]
    ops = pd.align([], ["z"])
    assert ops == [("ins", None, "z")]
    ops = pd.align(["ç"], [])
    assert ops == [("del", "ç", None)]


def test_item_components_categories():
    # scorer alphabet: ç is written "c" (TARGET={"c","x"}). Unambiguous alignment:
    # sub c->x (1 op beats del+ins), trailing insertion
    item = {"ref": ["ɪ", "c", "a"], "hyp": ["ɪ", "x", "a", "t"], "edits": 2}
    counts, detail, _ = pd.item_components(item)
    assert pd.total_edits(counts) == 2
    assert counts["sub_target_cx"] == 1 and counts["sub_target_within_pair"] == 1
    assert counts["ins"] == 1 and counts["del"] == 0
    item2 = {"ref": ["ɪ", "x", "a"], "hyp": ["ɪ", "a"], "edits": 1}
    counts2, detail2, _ = pd.item_components(item2)
    assert counts2["del"] == 1 and counts2["del_target_ref"] == 1 and detail2["del_ref_x"] == 1


def test_decompose_synthetic(tmp_path):
    def doc(items, per):
        return {"status": "COMPLETE", "by_condition_language": {"upb_true_cfg2|de": per}, "items": items}
    base_items = [
        {"filename": "f1", "ref": ["a", "c"], "hyp": ["a", "c"], "edits": 0, "hit_max_frames": False},
        {"filename": "f2", "ref": ["x", "b"], "hyp": ["x", "b"], "edits": 0, "hit_max_frames": False},
    ]
    seq_items = [
        {"filename": "f1", "ref": ["a", "c"], "hyp": ["a"], "edits": 1, "hit_max_frames": True},
        {"filename": "f2", "ref": ["x", "b"], "hyp": ["ç", "b"], "edits": 1, "hit_max_frames": False},
    ]
    agg = {"per": 0.0, "mean_utterance_per": 0.0, "hit_max_frames_rate": 0.0}
    p1, p2 = tmp_path / "seq.json", tmp_path / "base.json"
    p1.write_text(json.dumps(doc(seq_items, agg)))
    p2.write_text(json.dumps(doc(base_items, agg)))
    res = pd.decompose(str(p1), str(p2))
    assert res["stats"]["n_matched"] == 2 and res["stats"]["edits_mismatch_seq"] == 0
    assert res["delta"]["pooled"]["del"]["seq_count"] == 1
    assert res["delta"]["pooled"]["sub_target_cx"]["seq_count"] == 1
    # mean delta = mean over items: f1 del 1/2, f2 sub_target 1/2 -> total 0.5; each share 0.5
    assert abs(res["delta"]["mean_utterance"]["total"] - 0.5) < 1e-9
    assert abs(res["delta"]["mean_utterance"]["del"]["share_of_delta"] - 0.5) < 1e-9
    assert res["delta"]["deletions_detail"]["seq_hit_max_frames_items"] == 1

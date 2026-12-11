"""Adapter between the native dump and the existing D1 head-fit tool (pure parts). Pure Python."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "r9" / "next"))
import eos_fit_adapter as fa  # noqa: E402

IDX = [{"condition": "c", "filename": f"f{i}", "seed": 11, "language": "kab", "speaker": f"s{i}", "ipa": f"text {i}", "file": f"dump/{i}.npz"} for i in range(4)]
ITEMS = [{"id": f"c|f{i}|11", "split": "fit" if i < 2 else "replay", "language": "kab", "end_min": 1.0, "end_max": 1.2, "reject": None} for i in range(4)]


def test_join_pairs_every_trajectory_with_its_item():
    pairs, problems = fa.join(IDX, ITEMS)
    assert problems == [] and [it["id"] for _, it in pairs] == [fa.item_id(d) for d, _ in pairs]


@pytest.mark.parametrize("change, word", [
    (lambda idx, items: items.pop(), "no labelled item"),
    (lambda idx, items: idx.pop(), "not in the dump"),
    (lambda idx, items: items.append(dict(items[0])), "duplicate"),
    (lambda idx, items: idx.append(dict(idx[0])), "repeats"),
    (lambda idx, items: items[0].update(split="eval"), "split"),
    (lambda idx, items: items[0].update(language="sw"), "language"),
    (lambda idx, items: idx[3].update(ipa="text 0"), "both the fit and the replay"),
    (lambda idx, items: idx[3].update(speaker="s0"), "speaker is in more than one split"),
    (lambda idx, items: idx[3].pop("speaker"), "without a speaker"),
    (lambda idx, items: items[0].pop("id"), "without an id"),
    (lambda idx, items: [it.update(split="fit") for it in items], "no labelled item in the replay split"),
    (lambda idx, items: [it.update(reject="x") for it in items if it["split"] == "fit"], "no labelled item in the fit split"),
])
def test_join_names_what_forbids_a_fit(change, word):
    idx, items = [dict(r) for r in IDX], [dict(r) for r in ITEMS]
    change(idx, items)
    assert any(word in p for p in fa.join(idx, items)[1])


def test_the_head_must_reproduce_the_dumped_logits():
    z = [[1.0, 2.0], [0.5, -1.0]]
    lg = fa.apply_head(z, [0.5, 0.25], -1.0)
    assert lg == [0.0, -1.0]
    assert fa.head_consistency(lg, [0.0, -1.0005]) < fa.TOLERANCE
    assert fa.head_consistency(fa.apply_head(z, [0.5, 0.25], -0.9), lg) > fa.TOLERANCE        # another bias: not this head
    assert fa.head_consistency(lg, [0.0]) is None                                              # another length
    nan = float("nan")
    assert fa.head_consistency([nan, 0.0], [nan, 0.0]) is None and fa.head_consistency([float("inf")], [float("inf")]) is None


def test_labels_are_written_as_the_fit_tool_reads_them():
    assert fa.d1_label({"reject": None, "end_min": 1.0, "end_max": 1.2}) == {"ok": True, "end_min": 1.0, "end_max": 1.2}
    r = fa.d1_label({"reject": "last phone not aligned", "end_min": None, "end_max": None})
    assert r["ok"] is False and r["why"] == "last phone not aligned"


def test_a_head_is_valid_for_one_checkpoint_weight_set_and_guidance_value():
    meta = {"status": "COMPLETE", "effective_config": {"cfg": [2.0]}, "checkpoint": {"sha256": "ab", "weights": "ema"}}
    assert fa.valid_for(meta, "ema") == {"checkpoint_sha256": "ab", "weights": "ema", "cfg": 2.0, "never_a_training_parent": True}
    for bad, head in (({**meta, "status": "FAILED"}, "ema"), ({**meta, "effective_config": {"cfg": [1.0, 2.0]}}, "ema"),
                      ({**meta, "checkpoint": {"weights": "ema"}}, "ema"), ({**meta, "checkpoint": {"sha256": "ab"}}, "ema"), (meta, "raw")):
        with pytest.raises(ValueError):
            fa.valid_for(bad, head)


def test_the_three_way_split_is_by_speaker_and_deterministic():
    got = {fa.split_of("kab", f"spk{i}") for i in range(60)}
    assert got == {"fit", "replay", "confirm"} and fa.split_of("kab", "spk1") == fa.split_of("kab", "spk1")
    idx = [dict(r) for r in IDX] + [{**IDX[0], "filename": "f9", "speaker": "s9", "ipa": "text 9", "file": "dump/9.npz"}]
    items = [dict(r) for r in ITEMS] + [{**ITEMS[0], "id": "c|f9|11", "split": "confirm"}]
    assert fa.join(idx, items)[1] == []                                 # a confirm split is accepted, and kept disjoint by speaker
    idx[-1]["speaker"] = "s2"
    assert any("speaker" in p for p in fa.join(idx, items)[1])


def test_missing_texts_are_not_a_shared_text_and_an_empty_trajectory_is_not_consistent():
    idx = [{k: v for k, v in r.items() if k != "ipa"} for r in IDX]
    assert fa.join(idx, [dict(r) for r in ITEMS])[1] == []
    assert fa.head_consistency([], []) is None


def test_supplied_splits_are_checked_against_the_speaker_rule_when_asked():
    idx = [dict(r) for r in IDX]
    right = [{**it, "split": fa.split_of("kab", idx[i]["speaker"])} for i, it in enumerate(ITEMS)]
    assert not any("split their speaker gives" in p for p in fa.join(idx, right, verify_split=True)[1])
    moved = [dict(r) for r in right]
    moved[0]["split"] = next(s for s in ("fit", "replay", "confirm") if s != right[0]["split"])
    assert any("split their speaker gives" in p for p in fa.join(idx, moved, verify_split=True)[1])

"""Pure-CPU tests for experiments/prosody/eos_temporal_stress.py (synthetic fixtures only)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def load(name, path):
    import sys
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


ets = load("eos_temporal_stress_under_test", "experiments/prosody/eos_temporal_stress.py")
P, F, A = ets.PASS, ets.FAIL, ets.ABSTAIN


def _item(**over):
    base = {"language": "fr", "filename": "f.wav", "seed": 11, "condition": "cfg2",
            "edits": 0, "ref_len": 10, "hit_max_frames": False}
    base.update(over)
    return base


def _write_rec(path: Path, items, status="COMPLETE") -> Path:
    path.write_text(json.dumps({"status": status, "items": items}, ensure_ascii=False), encoding="utf-8")
    return path


# ------------------------------------------------------------------- cap_hit

def test_cap_hit_pass_fail_and_abstain():
    assert ets.classify_item(_item(hit_max_frames=False))["cap_hit"]["verdict"] == P
    assert ets.classify_item(_item(hit_max_frames=True))["cap_hit"]["verdict"] == F
    missing = _item()
    del missing["hit_max_frames"]
    out = ets.classify_item(missing)
    assert out["cap_hit"]["verdict"] == A
    assert "hit_max_frames" in out["cap_hit"]["reason"]
    # non-boolean must not read as "not at the cap"
    assert ets.classify_item(_item(hit_max_frames=1))["cap_hit"]["verdict"] == A


# ------------------------------------------- premature_stop_proxy / missing_stop

def test_capped_with_dominating_deletions_is_budget_truncation_not_premature():
    item = _item(hit_max_frames=True, edits=9, deletions=8, substitutions=1, insertions=0)
    out = ets.classify_item(item)
    # premature stop is NOT cap-based: a capped item cannot be a premature stop
    assert out["premature_stop_proxy"]["verdict"] == P
    assert out["missing_stop"]["verdict"] == P
    assert out["budget_truncation_suspect"]["verdict"] == F


def test_capped_without_deletion_pattern_is_missing_stop():
    item = _item(hit_max_frames=True, edits=2, deletions=0, substitutions=1, insertions=1)
    out = ets.classify_item(item)
    assert out["premature_stop_proxy"]["verdict"] == P
    assert out["missing_stop"]["verdict"] == F
    assert out["budget_truncation_suspect"]["verdict"] == P


def test_capped_without_decomposition_abstains_on_split():
    # the in-repo scorer emits no decomposition: the cap split must abstain, while
    # premature_stop_proxy decides by definition (capped items are not premature)
    out = ets.classify_item(_item(hit_max_frames=True, edits=5))
    assert out["premature_stop_proxy"]["verdict"] == P
    assert out["missing_stop"]["verdict"] == A
    assert out["budget_truncation_suspect"]["verdict"] == A
    assert "decomposition" in out["missing_stop"]["reason"]


def test_decomposition_sum_mismatch_abstains():
    item = _item(hit_max_frames=True, edits=3, deletions=2, substitutions=2, insertions=2)
    out = ets.classify_item(item)
    assert out["budget_truncation_suspect"]["verdict"] == A
    assert out["missing_stop"]["verdict"] == A


def test_premature_stop_is_non_cap_deletions_dominant():
    # fabricated decomposition (current readouts carry none): ended BEFORE the cap
    # with trailing deletions dominating -> premature stop proxy FAILs
    item = _item(hit_max_frames=False, edits=9, deletions=8, substitutions=1, insertions=0)
    out = ets.classify_item(item)
    assert out["premature_stop_proxy"]["verdict"] == F
    assert out["missing_stop"]["verdict"] == P
    assert out["budget_truncation_suspect"]["verdict"] == P
    # non-cap without deletions dominating -> PASS
    item2 = _item(hit_max_frames=False, edits=2, deletions=0, substitutions=1, insertions=1)
    assert ets.classify_item(item2)["premature_stop_proxy"]["verdict"] == P


def test_not_capped_without_decomposition_abstains_on_premature_only():
    out = ets.classify_item(_item(hit_max_frames=False, edits=9))
    assert out["premature_stop_proxy"]["verdict"] == A
    assert "decomposition" in out["premature_stop_proxy"]["reason"]
    assert out["missing_stop"]["verdict"] == P
    assert out["budget_truncation_suspect"]["verdict"] == P


def test_edits_object_decomposition_is_accepted():
    item = _item(hit_max_frames=True,
                 edits={"deletions": 5, "substitutions": 1, "insertions": 1, "total": 7})
    out = ets.classify_item(item)
    assert out["budget_truncation_suspect"]["verdict"] == F
    assert out["budget_truncation_suspect"]["decomposition_source"] == "edits-object"


# ------------------------------------------------------------------ truncation

def test_truncation_from_hyp_tokens():
    short = _item(ref_len=10, hyp=["k", "a", "t"])          # deficit share 0.7
    assert ets.classify_item(short)["truncation"]["verdict"] == F
    full = _item(ref_len=4, hyp=["k", "a", "t", "a"])
    assert ets.classify_item(full)["truncation"]["verdict"] == P
    # insertions (negative deficit) are not truncation
    long_hyp = _item(ref_len=2, hyp=["k", "a", "t", "a", "k"])
    assert ets.classify_item(long_hyp)["truncation"]["verdict"] == P


def test_truncation_abstains_without_tokens_or_length():
    assert ets.classify_item(_item())["truncation"]["verdict"] == A
    by_len = _item(ref_len=10, hyp_len=3)
    out = ets.classify_item(by_len)
    assert out["truncation"]["verdict"] == F
    assert out["truncation"]["recognised_len_source"] == "hyp_len"


# ------------------------------------------------------------------ repetition

def test_repetition_above_threshold_fails_at_threshold_passes():
    # 3 immediate repeats > default threshold 2 -> FAIL; exactly 2 -> PASS (strictly above)
    # (no ref tokens here: absolute fallback, labelled ref_unavailable mode)
    heavy = _item(hyp=["a", "a", "a", "a", "b"])
    out = ets.classify_item(heavy)
    assert out["repetition"]["verdict"] == F
    assert out["repetition"]["immediate_repeats"] == 3
    assert out["repetition"]["mode"] == "absolute_ref_unavailable"
    borderline = _item(hyp=["a", "a", "a", "b"])
    assert ets.classify_item(borderline)["repetition"]["verdict"] == P
    custom = ets.classify_item(borderline, repeat_threshold=1)
    assert custom["repetition"]["verdict"] == F


def test_repetition_excess_over_ref_ignores_ref_repeats():
    # ref itself repeats 3 times; hyp repeats 4 (absolute would FAIL at >2) but the
    # excess over ref is 1 -> PASS: repetition the reference contains is not flagged
    item = _item(ref=["a", "a", "a", "a"], hyp=["a", "a", "a", "a", "a"])
    out = ets.classify_item(item)
    assert out["repetition"]["verdict"] == P
    assert out["repetition"]["mode"] == "excess_over_ref"
    assert out["repetition"]["hyp_repeats"] == 4
    assert out["repetition"]["ref_repeats"] == 3
    assert out["repetition"]["excess_repeats"] == 1


def test_repetition_excess_over_ref_fails_above_threshold():
    item = _item(ref=["a", "b", "c"], hyp=["a", "a", "a", "a"])
    out = ets.classify_item(item)
    assert out["repetition"]["verdict"] == F
    assert out["repetition"]["mode"] == "excess_over_ref"
    assert out["repetition"]["excess_repeats"] == 3


def test_repetition_abstains_without_tokens_and_passes_when_empty():
    assert ets.classify_item(_item())["repetition"]["verdict"] == A
    empty = _item(hyp=[])
    assert ets.classify_item(empty)["repetition"]["verdict"] == P


def test_spaceless_string_hyp_is_taken_char_by_char():
    item = _item(ref_len=4, hyp="aaaa")  # 3 immediate repeats as chars
    out = ets.classify_item(item)
    assert out["repetition"]["verdict"] == F


# -------------------------------------------------------------- duration drift

def test_duration_drift_with_reference_map(tmp_path):
    by_key = {("fr", "f.wav"): 100.0}
    ok = ets.classify_item(_item(frames=110), by_key=by_key)
    assert ok["duration_drift"]["verdict"] == P
    drifted = ets.classify_item(_item(frames=240), by_key=by_key)
    assert drifted["duration_drift"]["verdict"] == F
    assert drifted["duration_drift"]["drift_share"] == 1.4


def test_duration_drift_abstains_without_reference_or_frames():
    assert ets.classify_item(_item(frames=240))["duration_drift"]["verdict"] == A
    # reference known but item has no frames count
    out = ets.classify_item(_item(), by_filename={"f.wav": 100.0})
    assert out["duration_drift"]["verdict"] == A
    # per-item reference field works without a file
    out2 = ets.classify_item(_item(frames=240, reference_frames=100))
    assert out2["duration_drift"]["verdict"] == F


def test_reference_frames_loader_shapes(tmp_path):
    obj_path = tmp_path / "ref.json"
    obj_path.write_text(json.dumps({"fr|f.wav": 100, "g.wav": 50}))
    by_key, by_file, meta = ets.load_reference_frames(obj_path)
    assert by_key == {("fr", "f.wav"): 100.0}
    assert by_file == {"f.wav": 100.0, "g.wav": 50.0}
    list_path = tmp_path / "ref_list.json"
    list_path.write_text(json.dumps([{"language": "fr", "filename": "f.wav", "frames": 100}]))
    by_key2, _bf, _m = ets.load_reference_frames(list_path)
    assert by_key2 == {("fr", "f.wav"): 100.0}


# ------------------------------------------------------------------ tail abstain

def test_tails_always_abstain():
    for item in (_item(), _item(hit_max_frames=True, frames=240, hyp=["a"] * 20)):
        out = ets.classify_item(item)
        assert out["silent_tail"]["verdict"] == A
        assert out["spoken_tail"]["verdict"] == A
        assert "STIT" in out["silent_tail"]["reason"]


# ------------------------------------------------------------------ aggregation

def test_aggregate_shares_use_decided_denominators():
    records = ets.classify_items([
        _item(filename="a.wav", hit_max_frames=True),                    # cap FAIL
        _item(filename="b.wav", hit_max_frames=False),                   # cap PASS
        {k: v for k, v in _item(filename="c.wav").items() if k != "hit_max_frames"},  # ABSTAIN
    ])
    agg = ets.aggregate(records)
    cap = agg["ALL"]["categories"]["cap_hit"]
    assert (cap["pass"], cap["fail"], cap["abstain"], cap["decided"]) == (1, 1, 1, 2)
    assert cap["share_fail"] == 0.5
    tail = agg["ALL"]["categories"]["silent_tail"]
    assert tail["decided"] == 0 and tail["share_fail"] is None
    assert agg["by_language"]["fr"]["items"] == 3


# ------------------------------------------------------------------------ loader

def test_loader_rejects_duplicates_and_multiple_conditions(tmp_path):
    dup = _write_rec(tmp_path / "dup.json", [_item(), _item()])
    with pytest.raises(ets.StressError, match="twice"):
        ets.load_recognition(dup)
    multi = _write_rec(tmp_path / "multi.json",
                       [_item(filename="a.wav"), _item(filename="b.wav", condition="cfg1")])
    with pytest.raises(ets.StressError, match="several conditions"):
        ets.load_recognition(multi)
    items, _meta = ets.load_recognition(multi, condition="cfg1")
    assert [i["filename"] for i in items] == ["b.wav"]
    bad_status = _write_rec(tmp_path / "bad.json", [_item()], status="INVALID_EVALUATOR")
    with pytest.raises(ets.StressError, match="status"):
        ets.load_recognition(bad_status)


# ----------------------------------------------------------------------- compare

def test_compare_restricts_to_common_keys_and_reports_missing(tmp_path):
    rec_a = _write_rec(tmp_path / "a.json", [
        _item(filename="f1.wav", seed=11, hit_max_frames=False),
        _item(filename="f2.wav", seed=11, hit_max_frames=True),
        _item(filename="only_a.wav", seed=11, hit_max_frames=False),
    ])
    rec_b = _write_rec(tmp_path / "b.json", [
        _item(filename="f1.wav", seed=11, hit_max_frames=True),
        _item(filename="f2.wav", seed=11, hit_max_frames=True),
        _item(filename="only_b.wav", seed=11, hit_max_frames=False),
    ])
    # go through the CLI-facing parse to exercise the NAME=A:B convention
    name, a, b = ets._parse_compare(f"cand={rec_a}:{rec_b}")
    assert name == "cand"
    comp = ets.compare_readouts(("cand_a", a), ("cand_b", b))
    assert comp["common_items"] == 2
    assert comp["missing"]["only_a"]["count"] == 1
    assert comp["missing"]["only_a"]["keys"] == [["fr", "only_a.wav", "11"]]
    assert comp["missing"]["only_b"]["keys"] == [["fr", "only_b.wav", "11"]]
    # per-side counts are on the common sample only
    assert comp["common_sample"]["a"]["ALL"]["categories"]["cap_hit"]["fail"] == 1
    assert comp["common_sample"]["b"]["ALL"]["categories"]["cap_hit"]["fail"] == 2
    # keys provenance is recorded (paired_recognition import-by-path in this repo layout)
    assert "paired_recognition" in comp["pairing_keys_source"]["a"]


def test_cli_single_and_refuses_overwrite(tmp_path):
    rec = _write_rec(tmp_path / "rec.json", [_item(hit_max_frames=True, edits=3)])
    out = tmp_path / "out.json"
    assert ets.main([str(rec), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["mode"] == "single"
    assert data["aggregate"]["ALL"]["categories"]["cap_hit"]["fail"] == 1
    assert data["items"][0]["verdicts"]["silent_tail"]["verdict"] == A
    # second run to the same path refuses (exit 6) and leaves the file untouched
    before = out.read_bytes()
    assert ets.main([str(rec), "--out", str(out)]) == 6
    assert out.read_bytes() == before


def test_cli_compare_mode(tmp_path):
    rec_a = _write_rec(tmp_path / "a.json", [_item(filename="f1.wav", hit_max_frames=False)])
    rec_b = _write_rec(tmp_path / "b.json", [_item(filename="f1.wav", hit_max_frames=True)])
    out = tmp_path / "cmp.json"
    code = ets.main(["--compare", f"cand={rec_a}:{rec_b}", "--out", str(out)])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["mode"] == "compare"
    comp = data["comparisons"]["cand"]
    assert comp["common_items"] == 1
    assert comp["common_sample"]["a"]["ALL"]["categories"]["cap_hit"]["pass"] == 1
    assert comp["common_sample"]["b"]["ALL"]["categories"]["cap_hit"]["fail"] == 1

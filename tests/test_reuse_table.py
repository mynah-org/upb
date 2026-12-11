"""Reuse readout: the deletion column and missing values (defect found 2026-12-10: a key the scorer never writes
was read, so every table printed `del 0.000`)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "reuse_table", Path(__file__).resolve().parents[1] / "experiments" / "r9" / "acq" / "reuse" / "reuse_table.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
C = "upb_true_cfg2"


def test_deletion_rate_comes_from_count_and_reference_length():
    items = [{"condition": C, "per": 0.5, "del": 2, "n": 10, "sub": 3, "ins": 0},
             {"condition": C, "per": 0.1, "del": 0, "n": 20, "sub": 2, "ins": 0},
             {"condition": "upb_null_cfg2", "per": 1.0, "del": 9, "n": 9}]
    assert rt.content_summary(items, C) == "  zipa PER 0.300 del 0.100 (n=2)"


def test_missing_values_are_reported_not_averaged_as_zero():
    items = [{"condition": C, "per": 0.4, "del": 4, "n": 10}, {"condition": C, "per": None, "del": 0, "n": 0},
             {"condition": C, "per": 0.2, "n": 10}]
    assert rt.content_summary(items, C) == "  zipa PER 0.400 del 0.400 (n=1, 2 not measured)"
    assert rt.content_summary(items[1:2], C) == "  zipa not measured (1 items)"
    assert rt.content_summary([], C) == ""


def _write(path, rows):
    import json
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_tokens_are_read_from_both_scorer_schemas(tmp_path):
    legacy = [{"filename": "s1", "pair": "q|k", "member": "marked", "judged_marked": True, "flags": "present"},
              {"filename": "s1", "pair": "q|k", "member": "plain", "judged_marked": False, "flags": "present"},
              {"filename": "s2", "pair": "q|k", "member": "marked", "judged_marked": None, "flags": "present"},
              {"filename": "s2", "pair": "q|k", "member": "marked", "judged_marked": True, "flags": "absent"}]
    current = [{"rec": "file", "filename": "s1"},
               {"rec": "token", "role": "reference", "filename": "s1", "sym": "q", "status": "ok", "scores": {"q|k": 3.0}},
               {"rec": "token", "role": "upb_true_cfg2", "filename": "s1", "sym": "qː", "status": "ok", "scores": {"q|k": 3.0}},
               {"rec": "token", "role": "upb_true_cfg2", "filename": "s1", "sym": "k", "status": "ok", "scores": {"q|k": -1.0}},
               {"rec": "token", "role": "upb_true_cfg2", "filename": "s2", "sym": "q", "status": "flagged_not_scored", "scores": {"q|k": 9.0}}]
    for name, rows in (("legacy", legacy), ("current", current)):
        d = tmp_path / name; d.mkdir()
        _write(d / "tokens_K_KV.true.jsonl", rows)
        t = rt.k_tokens(str(d), "K_KV", "true", set())
        assert {k: dict(v) for k, v in t["q|k"].items()} == {"s1": {"marked": [1.0], "plain": [0.0]}}, name


def test_unknown_token_schema_is_an_error_not_an_empty_table(tmp_path):
    import pytest
    _write(tmp_path / "tokens_K_KV.true.jsonl", [{"filename": "s1", "something": "else"}])
    with pytest.raises(SystemExit):
        rt.k_tokens(str(tmp_path), "K_KV", "true", set())


def test_paired_recall_uses_sentences_present_in_both_cells():
    a = {f"s{i}": {"marked": [1.0]} for i in range(6)}
    b = {f"s{i}": {"marked": [1.0]} for i in range(6)} | {f"x{i}": {"marked": [0.0]} for i in range(6)}
    assert rt.paired_recall(a, b) == rt.paired_recall(a, {k: v for k, v in b.items() if k in a})   # the extra sentences do not enter


def test_content_under_no_capped_leaves_out_capped_recordings_by_name_or_says_it_cannot():
    """Ledger NQ-F02 / LU-P02 / LU-P24: the content column of the --no-capped variant averaged capped items."""
    C = "upb_true_cfg2"
    items = [{"condition": C, "filename": "a.wav", "per": 0.2, "del": 1, "n": 10}, {"condition": C, "filename": "wav/b.wav", "per": 0.8, "del": 5, "n": 10},
             {"condition": "other", "filename": "b.wav", "per": 0.9, "del": 9, "n": 10}]
    assert rt.content_summary(items, C) == "  zipa PER 0.500 del 0.300 (n=2)"                       # standard table unchanged
    assert rt.content_summary(items, C, {"b.wav"}) == "  zipa PER 0.200 del 0.100 (n=1, 1 at the cap excluded)"
    assert rt.content_summary(items, C, set()) == "  zipa PER 0.500 del 0.300 (n=2, 0 at the cap excluded)"
    assert rt.content_summary(items, C, {"a.wav", "b.wav"}) == "  zipa not measured (0 items, 2 at the cap excluded)"
    nameless = [{"condition": C, "per": 0.2, "del": 1, "n": 10}]
    assert "NOT FILTERED" in rt.content_summary(nameless, C, {"b.wav"}) and "PER" not in rt.content_summary(nameless, C, {"b.wav"})
    assert rt.content_summary(nameless, C) == "  zipa PER 0.200 del 0.100 (n=1)"
    assert "NOT FILTERED" in rt.content_summary(items[:1] + nameless, C, {"b.wav"})                 # one nameless item is enough: it cannot be shown not capped

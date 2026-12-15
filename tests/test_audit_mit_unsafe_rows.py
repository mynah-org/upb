"""Fail-closed contract tests for the MIT sidecar audit."""

import json
import pytest

from experiments.prosody.audit_mit_unsafe_rows import counter_from, main, row_reasons


def valid_row(**extra):
    row = {
        "filename": "x", "language": "en", "route_status": "CANDIDATE_RULE_EXECUTION_CLEAN",
        "fallback_counts": {}, "cleanup_counts": {}, "control_cleanup_counts": {}, "input_mutation_counts": {},
    }
    row.update(extra)
    return row


def test_unknown_event_keys_are_explicit_and_counts_are_exact():
    row = {
        **valid_row(),
        "fallback_counts": {"new_future_event": 2},
        "cleanup_counts": {"combining_mark_dropped:U+0300": 1},
        "input_mutation_counts": {},
    }
    assert row_reasons(row) == (
        "combining_mark_dropped",
        "unknown:fallback_counts:new_future_event",
    )
    assert counter_from([row], "fallback_counts") == {"new_future_event": 2}


@pytest.mark.parametrize("value", [True, -1, 1.0, "2", None])
def test_malformed_event_amounts_are_rejected(value):
    with pytest.raises(ValueError):
        row_reasons(valid_row(fallback_counts={"x": value}))


def test_malformed_counter_field_is_rejected():
    with pytest.raises(ValueError, match="must be an object"):
        row_reasons({"fallback_counts": []})


def test_main_is_provisional_and_binds_sidecar_hash(tmp_path, monkeypatch, capsys):
    import hashlib

    row = valid_row(route_status="WORD_ALIGNMENT_MISMATCH", word_alignment={"historical": 30, "mit": 31})
    sidecar = tmp_path / "sidecar.jsonl"
    raw = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    sidecar.write_bytes(raw)
    monkeypatch.setattr("sys.argv", ["audit", "--sidecar", str(sidecar)])
    assert main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["provisional"] is True and out["authoritative"] is False
    assert out["sidecar_sha256"] == hashlib.sha256(raw).hexdigest()
    assert out["alignment_records"] == [{"filename": "x", "language": "en", "word_alignment": row["word_alignment"]}]


def test_main_rejects_empty_sidecar_and_missing_counter(tmp_path, monkeypatch):
    sidecar = tmp_path / "empty.jsonl"
    sidecar.write_text("\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["audit", "--sidecar", str(sidecar)])
    with pytest.raises(ValueError, match="no rows"):
        main()

    sidecar.write_text(json.dumps({k: v for k, v in valid_row().items() if k != "cleanup_counts"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cleanup_counts"):
        main()


def test_main_reports_unsafe_reasons_and_events_on_other_statuses(tmp_path, monkeypatch, capsys):
    unsafe = valid_row(filename="unsafe", route_status="UNSAFE_TRANSFORM",
                       fallback_counts={"new_future_event": 2})
    clean_event = valid_row(filename="clean-event", fallback_counts={"schema_unknown": 1})
    sidecar = tmp_path / "sidecar.jsonl"
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in (unsafe, clean_event)), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["audit", "--sidecar", str(sidecar)])
    assert main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["unsafe_rows"] == 1
    assert out["unsafe_fallback_event_counts"] == {"new_future_event": 2}
    assert out["nonzero_event_rows_by_status"] == {"CANDIDATE_RULE_EXECUTION_CLEAN": 1, "UNSAFE_TRANSFORM": 1}
    assert out["event_counts_by_status"]["CANDIDATE_RULE_EXECUTION_CLEAN"]["fallback_counts"]["schema_unknown"] == 1
    assert out["unsafe_row_reason_buckets"] == [{"reasons": ["unknown:fallback_counts:new_future_event"], "rows": 1}]


@pytest.mark.parametrize("raw, message", [
    (b'{"filename":"x","filename":"y"}\n', "duplicate JSON key"),
    (b'{"filename":"x","value":NaN}\n', "non-finite JSON constant"),
])
def test_main_rejects_ambiguous_json(tmp_path, monkeypatch, raw, message):
    sidecar = tmp_path / "bad.jsonl"
    sidecar.write_bytes(raw)
    monkeypatch.setattr("sys.argv", ["audit", "--sidecar", str(sidecar)])
    with pytest.raises(ValueError, match=message):
        main()


def test_main_rejects_missing_alignment_object(tmp_path, monkeypatch):
    sidecar = tmp_path / "bad_alignment.jsonl"
    sidecar.write_text(json.dumps(valid_row(route_status="WORD_ALIGNMENT_MISMATCH")) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["audit", "--sidecar", str(sidecar)])
    with pytest.raises(ValueError, match="word_alignment"):
        main()


def test_sparse_input_mutations_are_allowed_only_for_no_mit_rows(tmp_path, monkeypatch, capsys):
    row = valid_row(route_status="NO_MIT_TABLE")
    del row["input_mutation_counts"]
    sidecar = tmp_path / "sparse.jsonl"
    sidecar.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["audit", "--sidecar", str(sidecar)])
    assert main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sparse_counter_field_policy"]["absent_rows_by_status"]["NO_MIT_TABLE"] == 1

    row["route_status"] = "UNSAFE_TRANSFORM"
    sidecar.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="routed row"):
        main()

"""Receipt/source binding for experiments/s1/build_dose.py (pure Python; skips without STIT)."""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("stit.receipt", reason="needs STIT with stit.receipt (PYTHONPATH = its src)")

BUILD = Path(__file__).resolve().parents[1] / "experiments" / "s1" / "build_dose.py"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_dose_receipt_test", BUILD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_sha_problem_binds_receipt_to_parsed_bytes():
    builder = load_builder()
    assert builder.source_sha_problem("A" * 64, "A" * 64) is None
    msg = builder.source_sha_problem("B" * 64, "A" * 64)
    assert msg and "parsed sha256" in msg and "receipted sha256" in msg


def source(tmp_path, readers=17, rows=12):
    audio = tmp_path / "corpus_fr" / "audio"
    audio.mkdir(parents=True)
    lines = []
    for reader in range(readers):
        for row in range(rows):
            path = audio / f"{1000 + reader}_{row:06d}.flac"
            path.write_bytes(b"")
            lines.append(json.dumps({"path": str(path), "duration": 5.0, "transcript": "pa ta ka"}, ensure_ascii=False))
    src = tmp_path / "source.jsonl"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return src


def test_build_dose_writes_no_receipt_when_source_changes_between_parse_and_receipt(tmp_path, monkeypatch, capsys):
    builder = load_builder()
    src = source(tmp_path)
    out = tmp_path / "out"
    real_file_record = builder.RCP.file_record

    def swapped_file_record(path, *args, **kwargs):
        record = real_file_record(path, *args, **kwargs)
        if os.path.abspath(path) == os.path.abspath(src):
            return {**record, "sha256": "00" * 32}
        return record

    monkeypatch.setattr(builder.RCP, "file_record", swapped_file_record)
    monkeypatch.setattr(sys, "argv", [str(BUILD), str(src), "corpus_fr", "fr", str(out), "--hours", "0.03"])
    assert builder.main() == 5
    err = capsys.readouterr().err
    parsed = hashlib.sha256(src.read_bytes()).hexdigest()
    assert parsed in err and "00" * 32 in err and "RECEIPT.json not written" in err
    assert not (out / "RECEIPT.json").exists()
    assert json.loads((out / "REPORT.json").read_text(encoding="utf-8"))["source_sha256"] == parsed

"""Deterministic rebuild of a dose build (experiments/s1/build_dose.py): the same command on the same source with
the same code gives the same files and the same receipt; a changed seed or source does not. Pure: the 'audio' files
are empty placeholders (the builder only checks that they exist). Needs a STIT with `stit.receipt` on the path."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

receipt = pytest.importorskip("stit.receipt", reason="needs STIT with stit.receipt (PYTHONPATH = its src)")
BUILD = Path(__file__).resolve().parents[1] / "experiments" / "s1" / "build_dose.py"
PH = ["pa", "ta", "ka", "ʃi", "ʒu", "ŋo", "ʁe", "sa", "mi", "nu", "lo", "be", "do", "fy"]


def source(tmp, n_readers=40, rows=16, salt=0):
    audio = tmp / "corpus_fr" / "audio"; audio.mkdir(parents=True)
    lines = []
    for r in range(n_readers):
        for i in range(rows):
            p = audio / f"{1000 + r}_{7}_{i:06d}.flac"; p.write_bytes(b"")
            ipa = " ".join(PH[(r * 7 + i * 3 + k * (1 + (r + i) % 5) + salt) % len(PH)] for k in range(6 + (i % 4)))
            lines.append(json.dumps({"path": str(p), "duration": 4.0 + ((r * 13 + i * 7) % 90) / 10.0, "transcript": ipa}, ensure_ascii=False))
    src = tmp / "source.jsonl"; src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return src


def build(src, out, *extra, hashseed="0", cwd=None, rc=0):
    r = subprocess.run([sys.executable, str(BUILD), str(src), "corpus_fr", "fr", str(out), "--hours", "0.1,0.2", *extra], capture_output=True, text=True, cwd=cwd,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "PYTHONHASHSEED": hashseed})
    assert r.returncode == rc, r.stderr[-2000:]
    return json.loads((out / "RECEIPT.json").read_text(encoding="utf-8")) if rc == 0 else r.stderr


def test_the_same_command_rebuilds_the_same_subsets_and_the_same_receipt(tmp_path):
    src = source(tmp_path)
    a = build(src, tmp_path / "a", "--source-name", "synthetic", "--licence", "none (test rows)")
    b = build(src, tmp_path / "b", "--source-name", "synthetic", "--licence", "none (test rows)", hashseed="12345", cwd=str(tmp_path))   # another hash seed, another directory
    names = sorted(f["path"] for f in a["outputs"])
    assert names == ["P0.1.jsonl", "P0.2.jsonl", "R0.1.jsonl", "R0.2.jsonl", "REPORT.json", "dev.jsonl", "eval.jsonl"], names
    assert receipt.same_build(a, b) == []
    for n in names:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes(), n
    assert receipt.check(tmp_path / "a" / "RECEIPT.json")["problems"] == ["sources: source.jsonl is relative and no root was given"]
    assert a["status"] == "COMPLETE" and a["invocation"]["argv"][:4] == ["source.jsonl", "corpus_fr", "fr", "<OUT>"]      # no machine path in the receipt's command line
    assert a["sources"][0]["path"] == "source.jsonl" and json.loads((tmp_path / "a" / "REPORT.json").read_text())["source"] == "source.jsonl"
    assert receipt.check(tmp_path / "a" / "RECEIPT.json", sources_root=tmp_path)["status"] == "MATCH"
    assert a["tool"]["name"] == "experiments/s1/build_dose.py" and len(a["tool"]["sha256"]) == 64
    assert a["config"]["hours"] == [0.1, 0.2] and a["seeds"]["split_and_order"] == 20261212
    assert len(a["splits"]["eval_readers"]) == 16 and not set(a["splits"]["eval_readers"]) & set(a["splits"]["training_readers_in_order"])
    assert a["licences"] == [{"source": "synthetic", "licence": "none (test rows)"}]


def test_another_seed_or_another_source_is_another_build_and_says_where(tmp_path):
    src = source(tmp_path)
    a = build(src, tmp_path / "a")
    c = build(src, tmp_path / "c", "--seed", "7")
    d = receipt.same_build(a, c)
    assert "seeds" in d and "splits" in d and any(x.startswith("outputs:") for x in d)
    other = source(tmp_path / "other", salt=3)
    e = receipt.same_build(a, build(other, tmp_path / "e"))
    assert "sources" in e and "seeds" not in e
    assert a["licences"] == [] and "no licence given" in a["notes"]            # stated, not silently empty


def test_a_changed_output_is_found_by_the_receipt(tmp_path):
    src = source(tmp_path)
    build(src, tmp_path / "a")
    p = tmp_path / "a" / "P0.1.jsonl"
    rows = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(rows[1:] + rows[:1]) + "\n", encoding="utf-8")        # the same rows in another order
    out = receipt.check(tmp_path / "a" / "RECEIPT.json", sources_root=tmp_path)
    assert out["status"] == "MISMATCH" and out["problems"] == ["outputs: P0.1.jsonl differs from the receipt"]


def test_the_order_of_the_source_file_decides_nothing_and_missing_audio_is_named(tmp_path):
    src = source(tmp_path)
    a = build(src, tmp_path / "a")
    lines = src.read_text(encoding="utf-8").splitlines()
    shuffled = tmp_path / "shuffled"; shuffled.mkdir(); (shuffled / "source.jsonl").write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    b = build(shuffled / "source.jsonl", tmp_path / "b")
    d = receipt.same_build(a, b)
    assert d == ["sources", "outputs:REPORT.json"], d                           # another file by hash, the SAME subsets
    victims = sorted((tmp_path / "corpus_fr" / "audio").iterdir())
    victims[3].unlink()
    c = build(src, tmp_path / "c")
    victims[3].write_bytes(b""); victims[40].unlink()
    e = build(src, tmp_path / "e")
    assert c["exclusions"]["rows_with_missing_audio"] == e["exclusions"]["rows_with_missing_audio"] == 1
    assert c["exclusions"]["missing_audio_ids_sha256"] != e["exclusions"]["missing_audio_ids_sha256"] and "exclusions" in receipt.same_build(c, e)


def test_hours_that_build_nothing_and_colliding_ids_are_refused(tmp_path):
    src = source(tmp_path)
    for hours in ("0.2,0.1", "0.001", "0,1"):
        r = subprocess.run([sys.executable, str(BUILD), str(src), "corpus_fr", "fr", str(tmp_path / "x"), "--hours", hours], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
        assert r.returncode == 2 and not (tmp_path / "x").exists(), hours
    lines = src.read_text(encoding="utf-8").splitlines()
    dup = json.loads(lines[0]); other = tmp_path / "corpus_fr" / "audio2"; other.mkdir(); q = other / os.path.basename(dup["path"]); q.write_bytes(b"")
    src.write_text("\n".join(lines + [json.dumps({**dup, "path": str(q)})]) + "\n", encoding="utf-8")
    assert "collide" in build(src, tmp_path / "y", rc=2)

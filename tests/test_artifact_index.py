"""Tests for experiments/prosody/artifact_index.py.

Synthetic fixture trees only (fake recognition/provenance JSON, dummy .pt
bytes): the indexer must never need a real worker tree, and hashing is
checked against hashlib on the fixture bytes themselves.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.prosody import artifact_index as ai

REPO = Path(__file__).resolve().parents[1]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, obj) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, sort_keys=True).encode()
    path.write_bytes(data)
    return data


# --- fixture tree -------------------------------------------------------------
#
# exp/nc1/FX3b-EMA/gen_fr_fx3b/            gen run; provenance + embedded .pt
# exp/nc1/FX3b-EMA/train/checkpoint_002000.pt   standalone checkpoint
# exp/nc1/FX3b-EMA/FX3b-EMA_preserve/recognition.json   preserve run (scored)
# exp/nc1/K0/gen_zx/                      gen run, nothing scored/provenanced
# exp/nc1/BAD/recognition.json            corrupt JSON (still hashed)

def make_tree(tmp_path: Path) -> dict:
    root = tmp_path / "runtime" / "exp" / "nc1"
    arm = root / "FX3b-EMA"
    gen = arm / "gen_fr_fx3b"
    gen.mkdir(parents=True)
    (gen / "results.json").write_text('{"status": "COMPLETE"}', encoding="utf-8")
    (gen / "audio.wav").write_bytes(b"RIFF" + b"\x00" * 64)  # must never be indexed/hashed
    ck_embedded = b"embedded-weights" * 10
    (gen / "snapshot.pt").write_bytes(ck_embedded)
    prov_bytes = write_json(gen / "provenance.json", {
        "checkpoint": "exp/nc1/FX3b/train/checkpoint_002000.pt",
        "checkpoint_sha256": "deadbeef",
        "evaluator_commit": "e58f996",
        "seed": 11,
        "cfg": 2.0,
        "weights": "ema",
        "weight_kind": "full",
        "unrelated_field": "not-captured-by-default",
    })
    ck_train = b"train-weights" * 20
    (arm / "train").mkdir()
    (arm / "train" / "checkpoint_002000.pt").write_bytes(ck_train)
    preserve_dir = arm / "FX3b-EMA_preserve"
    preserve_dir.mkdir(parents=True)
    (preserve_dir / "recognition.complete").write_text("done\n", encoding="utf-8")
    (preserve_dir / "source_hashes.sha256").write_text("0" * 64 + "  src.wav\n", encoding="utf-8")
    rec_bytes = write_json(preserve_dir / "recognition.json", {
        "status": "COMPLETE",
        "valid_languages": {"fr": True, "kab": False},
        "items": [{"condition": "fr", "language": "fr"},
                  {"condition": "fr", "language": "fr"},
                  {"condition": "kab", "language": "kab"}],
    })
    (root / "K0" / "gen_zx").mkdir(parents=True)
    bad_bytes = b"{not json"
    (root / "BAD").mkdir()
    (root / "BAD" / "recognition.json").write_bytes(bad_bytes)
    return {"root": root, "gen": gen, "arm": arm, "ck_embedded": ck_embedded,
            "ck_train": ck_train, "prov_bytes": prov_bytes, "rec_bytes": rec_bytes,
            "bad_bytes": bad_bytes}


def runs_by_path(records):
    return {r["path"]: r for r in records if r["kind"] == "run"}


# --- import discipline --------------------------------------------------------

def test_module_imports_without_torch():
    code = ("import sys; from experiments.prosody import artifact_index; "
            "assert 'torch' not in sys.modules; print('OK')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_no_top_level_heavy_imports_in_source():
    src = (REPO / "experiments/prosody/artifact_index.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        assert not line.startswith(("import torch", "from torch", "import numpy", "import upbn")), line


# --- recognition scanning -----------------------------------------------------

def test_recognition_fields_and_hash(tmp_path):
    fx = make_tree(tmp_path)
    records, summary = ai.build_index([fx["root"]])
    preserve = runs_by_path(records)[str(fx["arm"] / "FX3b-EMA_preserve")]
    assert preserve["is_gen_dir"] is False and preserve["missing"] == ["provenance"]
    (rec,) = preserve["recognition_files"]
    assert rec["status"] == "COMPLETE"
    assert rec["valid_languages"] == ["fr", "kab"]          # sorted KEYS only
    assert rec["conditions"] == ["fr", "kab"]
    assert rec["n_items"] == 3
    assert rec["sha256"] == sha(fx["rec_bytes"]) == sha(rec["path"] and Path(rec["path"]).read_bytes())
    assert rec["size_bytes"] == len(fx["rec_bytes"])
    assert rec["mtime"] is not None and rec["mtime_iso"].endswith("+00:00")
    assert rec["error"] is None and rec["missing"] == []
    assert summary["counts"]["scored_runs"] == 1             # the preserve run


def test_recognition_missing_fields_are_null_not_guessed(tmp_path):
    d = tmp_path / "exp" / "gen_x"
    write_json(d / "recognition.json", {"items": [{"filename": "a.wav"}]})  # no status/valid/condition
    records, _ = ai.build_index([tmp_path / "exp"])
    (rec,) = runs_by_path(records)[str(d)]["recognition_files"]
    assert rec["status"] is None and rec["valid_languages"] is None
    assert rec["conditions"] is None and rec["n_items"] == 1
    assert rec["missing"] == ["conditions", "status", "valid_languages"]
    assert rec["sha256"] == sha((d / "recognition.json").read_bytes())


def test_corrupt_recognition_is_recorded_not_fatal(tmp_path):
    fx = make_tree(tmp_path)
    records, summary = ai.build_index([fx["root"]])
    bad_run = runs_by_path(records)[str(fx["root"] / "BAD")]
    (rec,) = bad_run["recognition_files"]
    assert rec["status"] is None and "unparseable" in rec["error"]
    assert rec["sha256"] == sha(fx["bad_bytes"])            # hashed anyway
    assert "status" in rec["missing"]
    assert summary["counts"]["scored_runs"] == 1            # corrupt file does not score its run


def test_oversized_recognition_hashed_but_not_parsed(tmp_path):
    fx = make_tree(tmp_path)
    records, _ = ai.build_index([fx["root"]], max_json_bytes=16)
    preserve = runs_by_path(records)[str(fx["arm"] / "FX3b-EMA_preserve")]
    (rec,) = preserve["recognition_files"]
    assert rec["status"] is None and "max-json-bytes" in rec["error"]
    assert rec["sha256"] == sha(fx["rec_bytes"])


def test_audio_is_never_indexed(tmp_path):
    fx = make_tree(tmp_path)
    records, _ = ai.build_index([fx["root"]], hash_checkpoints=True)
    blob = json.dumps(records)
    assert ".wav" not in blob


# --- provenance scanning ------------------------------------------------------

def test_provenance_allowlist_default_and_present_keys(tmp_path):
    fx = make_tree(tmp_path)
    records, _ = ai.build_index([fx["root"]])
    gen = runs_by_path(records)[str(fx["gen"])]
    (prov,) = gen["provenance_files"]
    assert prov["fields"]["checkpoint"] == "exp/nc1/FX3b/train/checkpoint_002000.pt"
    assert prov["fields"]["checkpoint_sha256"] == "deadbeef"   # as recorded, not recomputed
    assert prov["fields"]["evaluator_commit"] == "e58f996"
    assert prov["fields"]["seed"] == 11 and prov["fields"]["cfg"] == 2.0
    assert prov["fields"]["weights"] == "ema" and prov["fields"]["weight_kind"] == "full"
    assert prov["fields"]["ema"] is None and "ema" in prov["missing"]  # default allowlist, absent -> null
    assert prov["fields"]["cfg_eos"] is None and "cfg_eos" in prov["missing"]
    assert "unrelated_field" not in prov["fields"]             # not allowlisted...
    assert "unrelated_field" in prov["present_keys"]           # ...but inventoried
    assert prov["sha256"] == sha(fx["prov_bytes"])
    assert gen["missing"] == ["recognition"]                   # gen dir itself holds no readout


def test_provenance_custom_keys_and_dotted_paths(tmp_path):
    d = tmp_path / "exp" / "gen_y"
    write_json(d / "provenance.json",
               {"seed": 7, "evaluator": {"commit": "abc123", "sha256": "ff"}, "other": 1})
    records, _ = ai.build_index([tmp_path / "exp"],
                                provenance_keys=("seed", "evaluator.commit", "evaluator.version"))
    (prov,) = runs_by_path(records)[str(d)]["provenance_files"]
    assert prov["fields"] == {"evaluator.commit": "abc123", "evaluator.version": None, "seed": 7}
    assert prov["missing"] == ["evaluator.version"]
    records2, summary2 = ai.build_index([tmp_path / "exp"], provenance_keys="seed,other")
    (prov2,) = runs_by_path(records2)[str(d)]["provenance_files"]
    assert prov2["fields"] == {"other": 1, "seed": 7}
    assert summary2["provenance_keys"] == ["seed", "other"]    # comma string replaces default


def test_provenance_keys_validation():
    with pytest.raises(ValueError):
        ai.parse_provenance_keys("")
    with pytest.raises(ValueError):
        ai.parse_provenance_keys("seed,,cfg")
    with pytest.raises(ValueError):
        ai.parse_provenance_keys("seed,seed")
    assert ai.parse_provenance_keys(None) == ai.DEFAULT_PROVENANCE_KEYS


# --- checkpoints --------------------------------------------------------------

def test_checkpoint_hashing_off_by_default_then_on(tmp_path):
    fx = make_tree(tmp_path)
    records, summary = ai.build_index([fx["root"]])
    standalone = [r for r in records if r["kind"] == "checkpoint"]
    assert len(standalone) == 1 and standalone[0]["run"] is None
    ck = standalone[0]
    assert ck["path"].endswith("checkpoint_002000.pt")
    assert ck["size_bytes"] == len(fx["ck_train"]) and ck["mtime"] is not None
    assert ck["sha256"] is None and ck["sha256_computed"] is False and ck["missing"] == ["sha256"]
    assert summary["counts"]["checkpoints"] == 2 and summary["counts"]["checkpoints_hashed"] == 0

    records_h, summary_h = ai.build_index([fx["root"]], hash_checkpoints=True)
    ck_h = [r for r in records_h if r["kind"] == "checkpoint"][0]
    assert ck_h["sha256"] == sha(fx["ck_train"]) and ck_h["sha256_computed"] is True
    assert ck_h["missing"] == []
    gen = runs_by_path(records_h)[str(fx["gen"])]
    assert gen["checkpoints"][0]["sha256"] == sha(fx["ck_embedded"])
    assert gen["checkpoints"][0]["run"] == str(fx["gen"])
    assert summary_h["counts"]["checkpoints_hashed"] == 2


def test_sha256_file_streamed_matches_hashlib(tmp_path):
    p = tmp_path / "x.bin"
    data = bytes(range(256)) * 5000  # > 1 MiB chunk: exercises the streaming loop
    p.write_bytes(data)
    assert ai.sha256_file(p) == sha(data)
    assert ai.sha256_file(p, chunk_size=7) == sha(data)
    with pytest.raises(ValueError):
        ai.sha256_file(p, chunk_size=0)


# --- summary / determinism ----------------------------------------------------

def test_summary_counts(tmp_path):
    fx = make_tree(tmp_path)
    _, summary = ai.build_index([fx["root"]])
    c = summary["counts"]
    assert summary["schema"] == ai.SUMMARY_SCHEMA
    assert c["runs"] == 4                     # gen_fr, preserve, gen_zx, BAD
    assert c["gen_runs"] == 2
    assert c["scored_runs"] == 1 and c["unscored_runs"] == 3
    assert c["missing_provenance_runs"] == 3  # only gen_fr has provenance
    assert c["recognition_files"] == 2 and c["recognition_files_with_status"] == 1
    assert c["recognition_status_counts"] == {"<null>": 1, "COMPLETE": 1}
    assert c["provenance_files"] == 1
    assert c["runs_by_classification"] == {"intervened": 0, "standard": 4}
    assert c["quarantined_runs"] == 0
    assert c["errors"] == 0


def test_scored_run_companion_file_flags(tmp_path):
    fx = make_tree(tmp_path)
    records, summary = ai.build_index([fx["root"]])
    runs = runs_by_path(records)
    preserve = runs[str(fx["arm"] / "FX3b-EMA_preserve")]
    assert preserve["recognition_complete_present"] is True
    assert preserve["source_hashes_present"] is True
    gen = runs[str(fx["gen"])]
    assert gen["recognition_complete_present"] is False and gen["source_hashes_present"] is False
    assert summary["counts"]["runs_with_recognition_complete"] == 1
    assert summary["counts"]["runs_with_source_hashes"] == 1


def test_intervened_classification_mirrors_guard(tmp_path):
    # Marker names exactly as in intervene.py's standard_readout_guard tuple.
    root = tmp_path / "exp"
    std = root / "gen_std"; std.mkdir(parents=True)
    iv = root / "gen_iv"; iv.mkdir()
    (iv / "INTERVENED.json").write_text('{"schema": "upb-intervention-marker/1"}', encoding="utf-8")
    q = root / "gen_q"; q.mkdir()
    (q / "evaluator_output.unlabelled.json").write_text('{"schema": "upb-quarantined-evaluator-output/1"}',
                                                        encoding="utf-8")
    records, summary = ai.build_index([root])
    runs = runs_by_path(records)
    assert runs[str(std)]["classification"] == "standard"
    assert runs[str(std)]["quarantined"] is False and runs[str(std)]["guard_markers_found"] == []
    iv_run = runs[str(iv)]
    assert iv_run["classification"] == "intervened" and iv_run["quarantined"] is False
    assert iv_run["guard_markers_found"] == ["INTERVENED.json"]
    q_run = runs[str(q)]
    # QUARANTINE is itself one of the guard's names: quarantined => intervened
    assert q_run["classification"] == "intervened" and q_run["quarantined"] is True
    assert q_run["guard_markers_found"] == ["evaluator_output.unlabelled.json"]
    assert ai.QUARANTINE_MARKER in ai.STANDARD_READOUT_GUARD_NAMES
    assert ai.INTERVENED_MARKER == "INTERVENED.json"
    c = summary["counts"]
    assert c["runs_by_classification"] == {"intervened": 2, "standard": 1}
    assert c["quarantined_runs"] == 1


def test_every_guard_name_classifies_intervened(tmp_path):
    root = tmp_path / "exp"
    for i, name in enumerate(ai.STANDARD_READOUT_GUARD_NAMES):
        d = root / f"gen_g{i}"
        d.mkdir(parents=True)
        (d / name).write_text("x", encoding="utf-8")
    records, summary = ai.build_index([root])
    for rec in records:
        assert rec["classification"] == "intervened" and len(rec["guard_markers_found"]) == 1
    assert summary["counts"]["runs_by_classification"] == {"intervened": 5, "standard": 0}


def test_sorted_and_byte_identical_rerun(tmp_path):
    fx = make_tree(tmp_path)
    out1, out2 = tmp_path / "i1.jsonl", tmp_path / "i2.jsonl"
    assert ai.main([str(fx["root"]), "--out", str(out1)]) == 0
    assert ai.main([str(fx["root"]), "--out", str(out2)]) == 0
    b1, b2 = out1.read_bytes(), out2.read_bytes()
    assert b1 == b2
    paths = [json.loads(line)["path"] for line in b1.decode().splitlines()]
    assert paths == sorted(paths)
    # root order does not matter when the same roots are given
    other = fx["root"] / "K0"
    r1, _ = ai.build_index([fx["root"], other])
    r2, _ = ai.build_index([other, fx["root"]])
    assert r1 == r2  # deduped by path, globally sorted


def test_missing_root_is_an_error_record_not_a_crash(tmp_path):
    records, summary = ai.build_index([tmp_path / "nope"])
    assert records[0]["kind"] == "error" and records[0]["missing"] == ["root"]
    assert summary["counts"]["errors"] == 1 and summary["counts"]["runs"] == 0
    with pytest.raises(ValueError):
        ai.build_index([])
    with pytest.raises(ValueError):
        ai.build_index([tmp_path], max_json_bytes=0)


# --- queue indexing -----------------------------------------------------------

def make_queue(tmp_path: Path, as_dict: bool = False) -> Path:
    entries = [
        {"id": "SA-GEN-1", "status": "PASS", "gpu_h": 0.3, "artifact_state": "READY",
         "expect": {"version": 1, "stages": [
             {"name": "producer", "results": "/r/gen/results.json", "status": "COMPLETE"},
             {"name": "audio", "glob": "/r/gen/wav/*.wav", "count": 100}]}},
        {"id": "SA-MIN-2"},                       # everything else missing
        "not-an-object",
        {"id": "SA-STR-3", "status": "PENDING", "gpu_h": 0.0, "expect": "/r/specs/x.json"},
    ]
    q = tmp_path / "queue.json"
    write_json(q, {"entries": entries} if as_dict else entries)
    return q


def test_queue_parsing_list_form(tmp_path):
    fx = make_tree(tmp_path)
    q = make_queue(tmp_path)
    records, summary = ai.build_index([fx["root"]], queue=q)
    entries = [r for r in records if r["kind"] == "queue_entry"]
    assert [e["entry_index"] for e in entries] == [0, 1, 2, 3]
    e0 = entries[0]
    assert e0["id"] == "SA-GEN-1" and e0["status"] == "PASS" and e0["gpu_h"] == 0.3
    assert e0["artifact_state"] == "READY" and e0["missing"] == []
    assert e0["expected_artifacts"] == ["/r/gen/results.json", "/r/gen/wav/*.wav"]
    e1 = entries[1]
    assert e1["id"] == "SA-MIN-2" and e1["status"] is None and e1["gpu_h"] is None
    assert e1["missing"] == ["artifact_state", "expect", "gpu_h", "status"]
    e2 = entries[2]
    assert e2["id"] is None and "not-an-object" not in e2["error"] and e2["error"] is not None
    e3 = entries[3]
    assert e3["expected_artifacts"] == ["/r/specs/x.json"] and e3["gpu_h"] == 0.0
    assert summary["counts"]["queue_entries"] == 4 and summary["counts"]["queue_errors"] == 0


def test_queue_parsing_dict_form_and_bad_queue(tmp_path):
    fx = make_tree(tmp_path)
    q = make_queue(tmp_path, as_dict=True)
    records, _ = ai.build_index([fx["root"]], queue=q)
    assert [r["id"] for r in records if r["kind"] == "queue_entry"][0] == "SA-GEN-1"

    missing_q = tmp_path / "absent.json"
    records, summary = ai.build_index([fx["root"]], queue=missing_q)
    errs = [r for r in records if r["kind"] == "queue_error"]
    assert len(errs) == 1 and errs[0]["missing"] == ["entries"] and errs[0]["error"] is not None
    assert summary["counts"]["queue_errors"] == 1

    bad_q = tmp_path / "bad.json"
    bad_q.write_text("[1,2", encoding="utf-8")
    records, _ = ai.build_index([fx["root"]], queue=bad_q)
    assert [r for r in records if r["kind"] == "queue_error"]
    scalars = tmp_path / "scalars.json"
    write_json(scalars, {"nope": 1})
    records, _ = ai.build_index([fx["root"]], queue=scalars)
    assert [r for r in records if r["kind"] == "queue_error"]


# --- CLI ----------------------------------------------------------------------

def test_cli_smoke_and_summary_file(tmp_path, capsys):
    fx = make_tree(tmp_path)
    q = make_queue(tmp_path)
    out, summ = tmp_path / "index.jsonl", tmp_path / "summary.json"
    rc = ai.main([str(fx["root"]), "--out", str(out), "--summary", str(summ), "--queue", str(q)])
    assert rc == 0
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert lines and all(r["schema"] == ai.SCHEMA for r in lines)
    s = json.loads(summ.read_text(encoding="utf-8"))
    assert s["counts"]["runs"] == 4 and s["queue"] == str(q)
    assert s["provenance_keys"] == list(ai.DEFAULT_PROVENANCE_KEYS)
    assert capsys.readouterr().out == ""   # quiet on success with --out


def test_cli_stdout_and_custom_keys(tmp_path, capsys):
    fx = make_tree(tmp_path)
    assert ai.main([str(fx["root"]), "--provenance-keys", "seed,checkpoint"]) == 0
    out = capsys.readouterr().out
    lines = [json.loads(x) for x in out.splitlines() if x.strip()]
    gen = runs_by_path(lines)[str(fx["gen"])]
    assert set(gen["provenance_files"][0]["fields"]) == {"checkpoint", "seed"}


def test_cli_bad_args_exit_2(tmp_path):
    with pytest.raises(SystemExit) as ei:
        ai.main([str(tmp_path), "--max-json-bytes", "0"])
    assert ei.value.code == 2
    with pytest.raises(SystemExit) as ei:
        ai.main([str(tmp_path), "--provenance-keys", ""])
    assert ei.value.code == 2
    with pytest.raises(SystemExit) as ei:
        ai.main([])
    assert ei.value.code == 2


def test_indexer_is_read_only(tmp_path):
    fx = make_tree(tmp_path)
    before = {str(p): (p.read_bytes(), p.stat().st_mtime_ns)
              for p in sorted(fx["root"].rglob("*")) if p.is_file()}
    ai.build_index([fx["root"]], hash_checkpoints=True)
    after = {str(p): (p.read_bytes(), p.stat().st_mtime_ns)
             for p in sorted(fx["root"].rglob("*")) if p.is_file()}
    assert before == after

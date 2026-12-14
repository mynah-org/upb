import importlib.util
import json
import hashlib
from pathlib import Path
import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("prosody_manifest", ROOT / "experiments/prosody/build_manifest.py")
builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)

sidecar_spec = importlib.util.spec_from_file_location("g1_sidecar", ROOT / "experiments/prosody/build_g1_sidecar.py")
sidecar = importlib.util.module_from_spec(sidecar_spec); sidecar_spec.loader.exec_module(sidecar)


def _case(tmp_path, *, source_rows=None, row=None):
    root = tmp_path / "data" / "en.cv"
    (root / "audio").mkdir(parents=True)
    audio = root / "audio" / "x.wav"; audio.write_bytes(b"audio")
    if source_rows is None:
        source_rows = [{"word": "one,"}, {"word": "two."}]
    (root / "train_ipa_stress.jsonl").write_text(json.dumps({
        "path": str(audio), "transcript": "a b", "words": source_rows
    }) + "\n")
    base = {"filename": "x", "audio": "target.wav", "prompt_audio": "prompt.wav", "duration": 2.0,
            "ipa": "b", "language": "en", "speaker": "s", "split": {
                "source_audio": str(audio), "ipa_full": "a b", "words_prompt": 1}}
    if row:
        base.update(row)
    inp = tmp_path / "in.jsonl"; inp.write_text(json.dumps(base, ensure_ascii=False) + "\n")
    return inp, audio


def test_boundary_classifier_rejects_ambiguous_forms():
    assert builder.boundary_of_word("word,") == "minor"
    assert builder.boundary_of_word("word.") == "major"
    assert builder.boundary_of_word("word?") == "question"
    assert builder.boundary_of_word("word!") == "exclamation"
    assert builder.boundary_of_word("U.S.") == "__AMBIGUOUS__"
    assert builder.boundary_of_word("3.14") == "__AMBIGUOUS__"
    assert builder.boundary_of_word("well-known") == "__AMBIGUOUS__"
    assert builder.boundary_of_word("Dr.") == "__AMBIGUOUS__"
    assert builder.boundary_of_word(",") == "__AMBIGUOUS__"
    assert builder.boundary_of_word("word.”") == "major"
    assert builder.boundary_of_word("word—") == "__AMBIGUOUS__"
    assert builder.boundary_of_word("word।") == "major"
    for bad in ("(", "word/word", "word here"):
        assert builder.boundary_of_word(bad) == "__AMBIGUOUS__"


def test_builder_copies_rows_and_emits_equal_a0_a1(tmp_path):
    source_root = tmp_path / "data" / "en.cv"
    source_root.mkdir(parents=True)
    audio = source_root / "audio" / "x.wav"
    audio.parent.mkdir(); audio.write_bytes(b"audio")
    aligned = source_root / "train_ipa_stress.jsonl"
    aligned.write_text(json.dumps({"path": str(audio), "transcript": "a b c", "words": [
        {"word": "one,"}, {"word": "two"}, {"word": "three."}]}) + "\n")
    row = {"filename": "x", "audio": "target.wav", "prompt_audio": "prompt.wav", "duration": 2.0,
           "ipa": "b c", "language": "en", "speaker": "s", "self_prompt": True,
           "split": {"source_audio": str(audio), "ipa_full": "a b c", "words_prompt": 1}}
    inp = tmp_path / "in.jsonl"; inp.write_text(json.dumps(row) + "\n")
    out, receipt, exclusions = builder.make_rows(inp)
    assert not exclusions and len(out) == 1 and out[0]["boundary_events"] == [None, "major"]
    assert out[0]["audio"] == row["audio"] and out[0]["split"] == row["split"]


def test_main_emits_equal_manifest_files_and_rebuild_is_deterministic(tmp_path):
    source_root = tmp_path / "data" / "en.cv"; (source_root / "audio").mkdir(parents=True)
    audio = source_root / "audio" / "x.wav"; audio.write_bytes(b"audio")
    (source_root / "train_ipa_stress.jsonl").write_text(json.dumps({
        "path": str(audio), "transcript": "a b", "words": [{"word": "one,"}, {"word": "two."}]
    }) + "\n")
    row = {"filename": "x", "audio": "target.wav", "prompt_audio": "prompt.wav", "duration": 2.0,
           "ipa": "b", "language": "en", "speaker": "s", "split": {
               "source_audio": str(audio), "ipa_full": "a b", "words_prompt": 1,
               "stress": [1], "tone": [2]}}
    inp = tmp_path / "in.jsonl"; inp.write_text(json.dumps(row) + "\n")
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    assert builder.main(["--train", str(inp), "--dev", str(inp), "--out", str(out1)]) == 0
    assert builder.main(["--train", str(inp), "--dev", str(inp), "--out", str(out2)]) == 0
    for arm in ("a0", "a1"):
        assert (out1 / arm / "train.jsonl").read_bytes() == (out1 / arm / "dev.jsonl").read_bytes()
        assert (out1 / arm / "train.jsonl").read_bytes() == (out2 / arm / "train.jsonl").read_bytes()
    receipt = json.loads((out1 / "receipt.json").read_text())
    assert receipt["builder_sha256"] and receipt["matched"]
    assert receipt["train_a0_sha256"] == receipt["train_a1_sha256"]


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(split={**r["split"], "ipa_full": "a c"}),
    lambda r: r.update(prompt_ipa="wrong"),
    lambda r: r.update(boundary_events=[None]),
    lambda r: r.update(split={**r["split"], "words_prompt": 1.5}),
])
def test_main_fails_closed_before_writing_on_contract_exclusions(tmp_path, mutation):
    inp, _ = _case(tmp_path)
    row = json.loads(inp.read_text())
    mutation(row)
    inp.write_text(json.dumps(row) + "\n")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        builder.main(["--train", str(inp), "--dev", str(inp), "--out", str(out)])
    assert not out.exists()


def test_main_fails_closed_when_source_row_is_missing(tmp_path):
    inp, audio = _case(tmp_path)
    row = json.loads(inp.read_text())
    missing = audio.parent / "missing.wav"
    missing.write_bytes(b"audio")
    row["split"]["source_audio"] = str(missing)
    inp.write_text(json.dumps(row) + "\n")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        builder.main(["--train", str(inp), "--dev", str(inp), "--out", str(out)])
    assert not out.exists()


def test_duplicate_source_path_is_rejected(tmp_path):
    inp, audio = _case(tmp_path)
    manifest = audio.parent.parent / "train_ipa_stress.jsonl"
    manifest.write_text("\n".join([
        json.dumps({"path": str(audio), "transcript": "a b", "words": [{"word": "one,"}, {"word": "two."}]}),
        json.dumps({"path": str(audio), "transcript": "a b", "words": [{"word": "one,"}, {"word": "two."}]})
    ]) + "\n")
    with pytest.raises(ValueError, match="duplicate source path"):
        builder.make_rows(inp)


def test_ipa_stress_and_tone_are_copied_verbatim(tmp_path):
    inp, audio = _case(tmp_path)
    row = json.loads(inp.read_text())
    row["ipa"] = "bá"
    row["split"]["ipa_full"] = "a bá"
    row["split"]["source_audio"] = str(audio)
    inp.write_text(json.dumps(row, ensure_ascii=False) + "\n")
    aligned = audio.parent.parent / "train_ipa_stress.jsonl"
    aligned.write_text(json.dumps({"path": str(audio), "transcript": "a bá", "words": [
        {"word": "one,"}, {"word": "two."}]}, ensure_ascii=False) + "\n")
    out, _, exclusions = builder.make_rows(inp)
    assert not exclusions and out[0]["ipa"] == "bá"


def test_source_ipa_mismatch_is_recorded_only_for_admitted_rows(tmp_path):
    inp, audio = _case(tmp_path)
    row = json.loads(inp.read_text())
    row["split"]["ipa_full"] = "a b"
    inp.write_text(json.dumps(row) + "\n")
    (audio.parent.parent / "train_ipa_stress.jsonl").write_text(json.dumps({
        "path": str(audio), "transcript": "a x", "words": [{"word": "one,"}, {"word": "two."}]
    }) + "\n")
    out, receipt, exclusions = builder.make_rows(inp)
    assert not exclusions and len(out) == 1 and receipt["source_ipa_mismatch_rows"] == 1


def test_main_rejects_empty_inputs_without_creating_output(tmp_path):
    empty = tmp_path / "empty.jsonl"; empty.write_text("")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        builder.main(["--train", str(empty), "--dev", str(empty), "--out", str(out)])
    assert not out.exists()


def _sidecar_fixture(tmp_path, *, conflict=False):
    source_root = tmp_path / "source"
    source_root.mkdir()
    source_audio = source_root / "source.wav"
    source_audio.write_bytes(b"source")
    target_audio = source_root / "target.wav"
    target_audio.write_bytes(b"target")
    prompt_audio = source_root / "prompt.wav"
    prompt_audio.write_bytes(b"prompt")
    source_row = {
        "path": str(source_audio),
        "duration": 3.0,
        "transcript": "a b c",
        "transcript_orig": "Uno, due tre.",
        "words": [{"word": "a"}, {"word": "b"}, {"word": "c"}],
    }
    no_punct_audio = source_root / "no_punct.wav"
    no_punct_audio.write_bytes(b"no-punct")
    no_punct = {
        "path": str(no_punct_audio),
        "duration": 2.0,
        "transcript": "d e",
        "transcript_orig": "uno due",
        "words": [{"word": "d"}, {"word": "e"}],
    }
    source_path = tmp_path / "data_N.jsonl"
    source_lines = [source_row, no_punct]
    if conflict:
        source_lines.append({**source_row, "duration": 4.0})
    source_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in source_lines) + "\n")
    pool_rows = [
        {
            "filename": "annotated",
            "audio": str(target_audio),
            "prompt_audio": str(prompt_audio),
            "duration": 1.0,
            "ipa": "b c",
            "language": "it",
            "split": {"source_audio": str(source_audio), "source_duration": 3.0,
                      "ipa_full": "a b c", "words_prompt": 1},
        },
        {
            "filename": "unannotated",
            "audio": str(no_punct_audio),
            "prompt_audio": str(no_punct_audio),
            "duration": 2.0,
            "ipa": "d e",
            "language": "it",
        },
    ]
    pool_path = tmp_path / "pool.jsonl"
    pool_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in pool_rows) + "\n")
    return pool_path, source_path


def test_g1_sidecar_preserves_rows_and_marks_unannotated_without_negative_claim(tmp_path):
    pool_path, source_path = _sidecar_fixture(tmp_path)
    before = hashlib.sha256(pool_path.read_bytes()).hexdigest()
    rows, receipt = sidecar.build_sidecar(pool_path, source_path)
    assert len(rows) == 2
    assert rows[0]["boundary_state"] == "annotated"
    assert rows[0]["boundary_events"] == [None, "major"]
    assert rows[1]["boundary_state"] == "unannotated"
    assert rows[1]["unannotated_reason"] == "no_punctuation_in_orthography"
    assert rows[1]["boundary_known"] == [False, False]
    assert rows[1]["boundary_events"] == [None, None]
    assert receipt["pool"]["sha256"] == before
    assert receipt["join"]["pool_modified"] is False
    assert hashlib.sha256(pool_path.read_bytes()).hexdigest() == before


def test_g1_sidecar_rejects_conflicting_duplicate_source(tmp_path):
    pool_path, source_path = _sidecar_fixture(tmp_path, conflict=True)
    with pytest.raises(sidecar.ContractError, match="conflicting duplicate"):
        sidecar.build_sidecar(pool_path, source_path)


def test_g1_sidecar_accepts_identical_source_duplicates_and_rejects_internal_closers(tmp_path):
    pool_path, source_path = _sidecar_fixture(tmp_path)
    source_lines = source_path.read_text().splitlines()
    source_path.write_text(source_lines[0] + "\n" + "\n".join(source_lines) + "\n")
    rows, _ = sidecar.build_sidecar(pool_path, source_path, source_root=tmp_path)
    assert rows[0]["source_occurrence_count"] == 2
    assert sidecar.boundary_of_token("foo)bar") == "__AMBIGUOUS__"


def test_g1_sidecar_cli_rebuild_is_byte_identical_and_path_independent(tmp_path):
    pool_path, source_path = _sidecar_fixture(tmp_path)
    audit = tmp_path / "pool_audit.json"
    audit.write_text("{}\n")
    lineage_a = tmp_path / "data_a70_train.jsonl"
    lineage_b = tmp_path / "builder.py"
    lineage_a.write_text("a\n")
    lineage_b.write_text("b\n")
    out1 = tmp_path / "build1"
    out2 = tmp_path / "build2"
    args = [
        "--pool", str(pool_path), "--source", str(source_path), "--source-root", str(tmp_path),
        "--pool-audit", str(audit), "--lineage-manifest", str(lineage_b), "--lineage-manifest", str(lineage_a),
        "--sidecar", str(out1 / "sidecar.jsonl"), "--receipt", str(out1 / "receipt.json"),
    ]
    assert sidecar.main(args) == 0
    args[args.index(str(out1 / "sidecar.jsonl"))] = str(out2 / "sidecar.jsonl")
    args[args.index(str(out1 / "receipt.json"))] = str(out2 / "receipt.json")
    assert sidecar.main(args) == 0
    assert (out1 / "sidecar.jsonl").read_bytes() == (out2 / "sidecar.jsonl").read_bytes()
    assert (out1 / "receipt.json").read_bytes() == (out2 / "receipt.json").read_bytes()
    assert b"/private/" not in (out1 / "sidecar.jsonl").read_bytes()
    assert b"/private/" not in (out1 / "receipt.json").read_bytes()
    assert str(tmp_path).encode() not in (out1 / "sidecar.jsonl").read_bytes()
    assert str(tmp_path).encode() not in (out1 / "receipt.json").read_bytes()
    assert b"/home/" not in (out1 / "receipt.json").read_bytes()


def test_g1_sidecar_rejects_ipa_or_duration_mismatch(tmp_path):
    pool_path, source_path = _sidecar_fixture(tmp_path)
    row = json.loads(pool_path.read_text().splitlines()[0])
    row["split"]["source_duration"] = 9.0
    pool_path.write_text(json.dumps(row) + "\n" + pool_path.read_text().splitlines()[1] + "\n")
    with pytest.raises(sidecar.ContractError, match="duration mismatch"):
        sidecar.build_sidecar(pool_path, source_path)


def test_g1_sidecar_rejects_no_split_duration_mismatch(tmp_path):
    pool_path, source_path = _sidecar_fixture(tmp_path)
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    rows[1]["duration"] = 99.0
    pool_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(sidecar.ContractError, match="no-split duration mismatch"):
        sidecar.build_sidecar(pool_path, source_path)


def test_g1_sidecar_preserves_annotation_state_reasons():
    source = {"words": [{"word": "a"}, {"word": "b"}]}
    state, reason, events, known, count, has_punct = sidecar._boundary_metadata(
        {**source, "transcript_orig": "uno due"}, 0, ["a", "b"]
    )
    assert (state, reason, events, known, count, has_punct) == (
        "unannotated", "no_punctuation_in_orthography", [None, None], [False, False], 2, False
    )
    state, reason, *_ = sidecar._boundary_metadata(
        {**source, "transcript_orig": "uno, due extra."}, 0, ["a", "b"]
    )
    assert (state, reason) == ("unannotated", "token_count_mismatch")
    state, reason, *_ = sidecar._boundary_metadata(
        {**source, "transcript_orig": "well-known due."}, 0, ["a", "b"]
    )
    assert (state, reason) == ("unannotated", "ambiguous_orthographic_token")
    state, reason, events, known, *_ = sidecar._boundary_metadata(
        {**source, "transcript_orig": "uno, due."}, 0, ["a", "b"]
    )
    assert state == "annotated" and reason == "positionally_aligned_transcript_orig"
    assert events == ["minor", "major"] and known == [True, True]

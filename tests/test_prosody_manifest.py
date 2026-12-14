import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


builder = load("prosody_manifest", "experiments/prosody/build_manifest.py")
sidecar = load("g1_sidecar", "experiments/prosody/build_g1_sidecar.py")


def _fixture(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    source_audio = root / "source.wav"; source_audio.write_bytes(b"source")
    target_audio = root / "target.wav"; target_audio.write_bytes(b"target")
    prompt_audio = root / "prompt.wav"; prompt_audio.write_bytes(b"prompt")
    no_punct_audio = root / "no_punct.wav"; no_punct_audio.write_bytes(b"no-punct")
    source_rows = [
        {"path": str(source_audio), "duration": 3.0, "transcript": "a b c", "transcript_orig": "Uno, due tre.",
         "words": [{"word": "a"}, {"word": "b"}, {"word": "c"}]},
        {"path": str(no_punct_audio), "duration": 2.0, "transcript": "d e", "transcript_orig": "uno due",
         "words": [{"word": "d"}, {"word": "e"}]},
    ]
    source_path = tmp_path / "data_N.jsonl"
    source_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in source_rows) + "\n")
    pool_rows = [
        {"filename": "annotated", "audio": str(target_audio), "prompt_audio": str(prompt_audio), "duration": 1.0,
         "ipa": "b c", "language": "it", "split": {"source_audio": str(source_audio), "source_duration": 3.0,
         "ipa_full": "a b c", "words_prompt": 1}},
        {"filename": "unannotated", "audio": str(no_punct_audio), "prompt_audio": str(no_punct_audio), "duration": 2.0,
         "ipa": "d e", "language": "it"},
    ]
    pool_path = tmp_path / "pool.jsonl"
    pool_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in pool_rows) + "\n")
    return pool_path, source_path


def _build_sidecar(tmp_path):
    pool, source = _fixture(tmp_path)
    sidecar_path = tmp_path / "sidecar.jsonl"
    receipt_path = tmp_path / "sidecar_receipt.json"
    assert sidecar.main(["--pool", str(pool), "--source", str(source), "--source-root", str(tmp_path),
                         "--sidecar", str(sidecar_path), "--receipt", str(receipt_path)]) == 0
    return pool, source, sidecar_path, receipt_path


def test_sidecar_preserves_rows_and_marks_unannotated_without_negative_claim(tmp_path):
    pool, source, sidecar_path, receipt_path = _build_sidecar(tmp_path)
    before = hashlib.sha256(pool.read_bytes()).hexdigest()
    rows = sidecar.read_jsonl(sidecar_path)
    assert rows[0]["boundary_state"] == "annotated"
    assert rows[0]["boundary_events"] == [None, "major"]
    assert rows[0]["boundary_known"] == [True, True]
    assert rows[1]["boundary_state"] == "unannotated"
    assert rows[1]["unannotated_reason"] == "no_punctuation_in_orthography"
    assert rows[1]["boundary_known"] == [False, False]
    assert rows[1]["boundary_events"] == [None, None]
    assert hashlib.sha256(pool.read_bytes()).hexdigest() == before
    assert json.loads(receipt_path.read_text())["join"]["pool_modified"] is False


def test_sidecar_rejects_bad_duration_and_internal_closer(tmp_path):
    pool, source, *_ = _build_sidecar(tmp_path)
    rows = [json.loads(x) for x in pool.read_text().splitlines()]
    rows[0]["split"]["source_duration"] = 9.0
    pool.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    with pytest.raises(sidecar.ContractError, match="duration mismatch"):
        sidecar.build_sidecar(pool, source)
    assert sidecar.boundary_of_token("foo)bar") == "__AMBIGUOUS__"
    assert sidecar.boundary_of_token("a]b?") == "__AMBIGUOUS__"


def test_attach_preserves_parent_and_carries_known_state(tmp_path):
    pool, _, sidecar_path, receipt_path = _build_sidecar(tmp_path)
    rows, counts = builder.attach(pool, sidecar_path, receipt_path)
    assert len(rows) == 2 and counts == {"annotated": 1, "unannotated": 1}
    assert rows[0]["ipa"] == "b c" and rows[0]["boundary_events"] == [None, "major"]
    assert rows[0]["boundary_known"] == [True, True]
    assert rows[1]["boundary_state"] == "unannotated"


def test_attach_fails_closed_on_order_or_known_state_mismatch(tmp_path):
    pool, _, sidecar_path, receipt_path = _build_sidecar(tmp_path)
    metadata = [json.loads(x) for x in sidecar_path.read_text().splitlines()]
    metadata[0]["pool_row_index"] = 99
    sidecar_path.write_text("\n".join(json.dumps(x) for x in metadata) + "\n")
    with pytest.raises(ValueError, match="pool_row_index"):
        builder.attach(pool, sidecar_path)
    metadata[0]["pool_row_index"] = 0
    metadata[0]["boundary_events"][1] = "major"
    metadata[0]["boundary_known"][1] = False
    sidecar_path.write_text("\n".join(json.dumps(x) for x in metadata) + "\n")
    with pytest.raises(ValueError, match="not marked known"):
        builder.attach(pool, sidecar_path)


def test_attach_rejects_non_boolean_known_and_invalid_event(tmp_path):
    pool, _, sidecar_path, receipt_path = _build_sidecar(tmp_path)
    metadata = [json.loads(x) for x in sidecar_path.read_text().splitlines()]
    metadata[0]["boundary_known"][0] = 1
    sidecar_path.write_text("\n".join(json.dumps(x) for x in metadata) + "\n")
    with pytest.raises(ValueError, match="boolean"):
        builder.attach(pool, sidecar_path)
    metadata[0]["boundary_known"][0] = True
    metadata[0]["boundary_events"][0] = "__AMBIGUOUS__"
    sidecar_path.write_text("\n".join(json.dumps(x) for x in metadata) + "\n")
    with pytest.raises(ValueError, match="invalid boundary event"):
        builder.attach(pool, sidecar_path)


def test_attach_rejects_known_punctuation_only_word_but_keeps_unannotated(tmp_path):
    pool, _, sidecar_path, _ = _build_sidecar(tmp_path)
    pool_rows = [json.loads(x) for x in pool.read_text().splitlines()]
    metadata = [json.loads(x) for x in sidecar_path.read_text().splitlines()]
    pool_rows[1]["ipa"] = "d ,"
    metadata[1].update({"boundary_state": "annotated", "unannotated_reason": None,
                        "boundary_known": [True, True], "boundary_events": [None, None]})
    pool.write_text("\n".join(json.dumps(x) for x in pool_rows) + "\n")
    sidecar_path.write_text("\n".join(json.dumps(x) for x in metadata) + "\n")
    with pytest.raises(ValueError, match="known boundary"):
        builder.attach(pool, sidecar_path)
    metadata[1].update({"boundary_state": "unannotated", "unannotated_reason": "no_punctuation_in_orthography",
                        "boundary_known": [False, False], "boundary_events": [None, None]})
    sidecar_path.write_text("\n".join(json.dumps(x) for x in metadata) + "\n")
    rows, _ = builder.attach(pool, sidecar_path)
    assert rows[1]["boundary_state"] == "unannotated"


def test_attach_rejects_normalized_word_count_drift(tmp_path):
    pool, _, sidecar_path, _ = _build_sidecar(tmp_path)
    pool_rows = [json.loads(x) for x in pool.read_text().splitlines()]
    pool_rows[0]["ipa"] = "b c d"
    pool.write_text("\n".join(json.dumps(x) for x in pool_rows) + "\n")
    with pytest.raises(ValueError, match="word count"):
        builder.attach(pool, sidecar_path)


def test_main_emits_byte_identical_a0_a1_and_path_independent_content(tmp_path):
    pool, _, sidecar_path, receipt_path = _build_sidecar(tmp_path)
    out = tmp_path / "out"
    assert builder.main(["--train", str(pool), "--dev", str(pool), "--train-sidecar", str(sidecar_path),
                         "--dev-sidecar", str(sidecar_path), "--train-sidecar-receipt", str(receipt_path),
                         "--dev-sidecar-receipt", str(receipt_path), "--out", str(out)]) == 0
    assert (out / "a0" / "train.jsonl").read_bytes() == (out / "a1" / "train.jsonl").read_bytes()
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["schema"] == "upb-prosody-manifest-receipt/3"
    assert receipt["rows"]["excluded"] == 0
    assert receipt["train_a0_sha256"] == receipt["train_a1_sha256"]

"""Regression: the replay set must not be the first lines of a language-grouped manifest.

On the real MLS manifests (grouped it, es, nl, pt) the default ``--replay-limit 200`` selected 200
Italian rows and ``--dev-limit 32`` 32 Italian rows, so "replay preservation" covered one language.
"""
import importlib.util
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]


def _trainer():
    spec = importlib.util.spec_from_file_location("neon_onpolicy_trainer", PKG / "bin" / "train_onpolicy_phonetic_distill.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["neon_onpolicy_trainer"] = module
    spec.loader.exec_module(module)
    return module


def _manifest(tmp_path: Path) -> Path:
    rows = []
    for lang in ("it", "es", "nl", "pt"):  # grouped by language, like the MLS manifests
        for spk in range(10):
            for utt in range(7):
                rows.append({"filename": f"{lang}_{spk}_{utt}", "audio": f"/x/{lang}_{spk}_{utt}.flac",
                             "ipa": "a", "language": lang, "speaker": f"{lang}{spk}"})
    rows.append({"filename": "solo", "audio": "/x/solo.flac", "ipa": "a", "language": "it", "speaker": "alone"})
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _rows(result):
    return result[0] if isinstance(result, tuple) else result


def test_limited_replay_covers_every_language(tmp_path):
    rows = _rows(_trainer().load_replay_rows(_manifest(tmp_path), 60, [], 20261201))
    assert len(rows) == 60
    assert {r["language"] for r in rows} == {"it", "es", "nl", "pt"}


def test_prompts_are_independent_and_drops_are_counted(tmp_path):
    rows, audit = _trainer().load_replay_rows(_manifest(tmp_path), 0, [], 20261201)
    assert all(r["prompt_filename"] != r["filename"] for r in rows)
    assert all(r["prompt_filename"].rsplit("_", 1)[0] == r["filename"].rsplit("_", 1)[0] for r in rows)
    assert audit["dropped_no_same_speaker_prompt"] == 1 and audit["selected"] == 280


def test_selection_is_deterministic(tmp_path):
    path = _manifest(tmp_path)
    a = [r["filename"] for r in _rows(_trainer().load_replay_rows(path, 40, [], 7))]
    b = [r["filename"] for r in _rows(_trainer().load_replay_rows(path, 40, [], 7))]
    assert a == b

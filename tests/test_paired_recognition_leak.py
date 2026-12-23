"""Regression test for contract-audit F-4: paired_recognition's
uncalibrated-language set must be per-readout, never cumulative."""
import importlib.util
import itertools
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "paired_recognition", _REPO / "experiments" / "nc1" / "paired_recognition.py")
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)


def _readout(path, status, valid, lang="en"):
    items = [{"language": lang, "filename": "f1", "seed": 11, "condition": "c",
              "edits": 1, "ref_len": 10, "hit_max_frames": False}]
    path.write_text(json.dumps({"status": status, "valid_languages": valid,
                                "items": items}))
    return str(path)


def test_uncalibrated_set_is_per_readout(tmp_path):
    p_partial = _readout(tmp_path / "r1.json", "PARTIAL",
                         {"xx": False, "en": True})
    p_complete = _readout(tmp_path / "r2.json", "COMPLETE", {"en": True})
    pr.items_of(p_partial)
    assert pr.items_of.last_uncalibrated == {"xx"}
    pr.items_of(p_complete)
    # leaked-global bug: xx would still be present here
    assert pr.items_of.last_uncalibrated == set()
    pr.items_of(p_partial)
    assert pr.items_of.last_uncalibrated == {"xx"}


def test_pair_calibrated_flag_uses_given_set():
    def fake_compare(rows, kind="numeric", interval=None, boot=None):
        return {"units": 1, "mean_change": 0.0, "interval95": None,
                "p_sign": 1.0, "units_worse": 0, "units_better": 0}
    cand = {("en", "f1", "11"): (0.1, False), ("xx", "f2", "11"): (0.2, False)}
    base = {("en", "f1", "11"): (0.1, False), ("xx", "f2", "11"): (0.2, False)}
    res = pr.pair(cand, base, fake_compare, 100, uncalibrated={"xx"})
    assert res["en"]["recogniser_calibrated"] is True
    assert res["xx"]["recogniser_calibrated"] is False
    assert "ALL_CALIBRATED" in res
    res2 = pr.pair(cand, base, fake_compare, 100)
    assert res2["xx"]["recogniser_calibrated"] is True
    assert "ALL_CALIBRATED" not in res2

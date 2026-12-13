"""experiments/nc1/queue_final.py: a waiting readout must not take an empty or foreign listing for "finished"."""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("queue_final", REPO / "experiments/nc1/queue_final.py")
qf = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(qf)
SPEC = {"tag": "ema", "entries": [{"id": "A-ZX"}, {"id": "A-PV"}]}


@pytest.mark.parametrize("listing,code", [
    ("PASS SA-ema-A-ZX COMPLETE 0\nPASS SA-ema-A-PV COMPLETE 0\n", 0),
    ("PASS SA-ema-A-ZX x\nFAIL SA-ema-A-PV x\nPENDING SA-other-1\n", 0),              # a failure is final; other chains do not matter
    ("PASS SA-ema-A-ZX x\nBLOCKED SA-ema-A-PV DEPENDENCY\n", 1),                      # blocked with nothing failed behind it: may still be released
    ("PASS SA-ema-A-ZX x\nRUNNING SA-ema-A-PV  06:54\n", 1),
    ("PENDING SA-ema-A-ZX\nPENDING SA-ema-A-PV\n", 1),
    ("", 2),                                                                          # qstat failed, or the ssh did
    ("\n\n", 2),
    ("PASS SA-old-1 x\nPASS SA-old-2 x\n", 2),                                         # a queue with older work and none of ours
    ("PASS SA-ema-A-ZX x\n", 2),                                                       # one of ours missing
    ("PASS SA-ema-A-ZX-EXTRA x\nPASS SA-ema-A-PV x\n", 2),                             # a longer id is another entry
])
def test_final_open_or_untrustworthy(listing, code):
    assert qf.state(SPEC, listing)[0] == code


def test_not_passed_entries_are_listed(tmp_path, capsys, monkeypatch):
    import io, json
    f = tmp_path / "s.json"; f.write_text(json.dumps(SPEC))
    monkeypatch.setattr("sys.stdin", io.StringIO("PASS SA-ema-A-ZX x\nFAIL SA-ema-A-PV x\n"))
    assert qf.main([str(f), "--print-not-passed"]) == 0 and capsys.readouterr().out == "SA-ema-A-PV FAIL\n"


DEP = {"tag": "n2", "entries": [{"id": "T", "step": "train", "args": ["K0X", "/p"]}, {"id": "G", "step": "gen", "args": ["K0X-EMA", "/ck", "zx", "/pan", "rev"], "depends": ["T"]},
                                {"id": "P", "step": "preserve", "args": ["K0X-EMA", "/ck", "rev"], "depends": ["T"]}, {"id": "H", "step": "gen", "args": ["K0X-EMA", "/ck", "hx", "/pan"], "depends": ["G"]}]}


@pytest.mark.parametrize("listing,code", [
    ("PASS SA-n2-T x\nBLOCKED SA-n2-G DEPENDENCY_NOT_SATISFIED\nBLOCKED SA-n2-P DEPENDENCY_NOT_SATISFIED\nBLOCKED SA-n2-H DEPENDENCY_NOT_SATISFIED\n", 1),   # the worker has not released them yet
    ("RUNNING SA-n2-T\nBLOCKED SA-n2-G D\nBLOCKED SA-n2-P D\nBLOCKED SA-n2-H D\n", 1),
    ("FAILED SA-n2-T x\nBLOCKED SA-n2-G D\nBLOCKED SA-n2-P D\nBLOCKED SA-n2-H D\n", 0),          # the training failed: its dependents can never run (H through G)
    ("PASS SA-n2-T x\nFAIL SA-n2-G x\nPASS SA-n2-P x\nBLOCKED SA-n2-H D\n", 0),
    ("PASS SA-n2-T x\nPASS SA-n2-G x\nPASS SA-n2-P x\nPENDING SA-n2-H\n", 1),
    ("PASS SA-n2-T x\nPASS SA-n2-G x\nPASS SA-n2-P x\nPASS SA-n2-H x\n", 0),
])
def test_a_dependency_block_is_final_only_when_its_dependency_can_no_longer_pass(listing, code):
    assert qf.state(DEP, listing)[0] == code


def test_an_empty_specification_is_never_finished_and_the_expected_generations_are_listed():
    assert qf.state({"tag": "x", "entries": []}, "PASS SA-other-1 x\n")[0] == 2
    assert qf.expected(DEP) == [("K0X-EMA", "zx"), ("K0X-EMA", "pv"), ("K0X-EMA", "hx")]

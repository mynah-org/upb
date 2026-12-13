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
    ("PASS SA-ema-A-ZX x\nBLOCKED SA-ema-A-PV DEPENDENCY\n", 0),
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

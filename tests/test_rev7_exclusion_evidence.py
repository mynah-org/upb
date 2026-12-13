"""experiments/r9/next/rev7_exclusion_evidence.py: the revision-6 side and the comparison (pure Python)."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = str(ROOT / "experiments" / "r9" / "next" / "rev7_exclusion_evidence.py")


def test_the_revision_6_side_removes_rows_holding_the_item_at_any_length(tmp_path):
    man = tmp_path / "m.jsonl"
    rows = [("a", "azˤa"), ("b", "azˤːa"), ("c", "aza"), ("d", "asˤa"), ("e", "ˈzˤa")]
    man.write_text("".join(json.dumps({"filename": f, "ipa": ipa, "language": "kab"}, ensure_ascii=False) + "\n" for f, ipa in rows) + json.dumps({"filename": "x", "ipa": "azˤa", "language": "it"}) + "\n")
    cfg = tmp_path / "c.json"; cfg.write_text(json.dumps({"stress": "attach"}))
    out = tmp_path / "o.json"
    r = subprocess.run([sys.executable, TOOL, "side", "rev6", str(man), "kab", str(cfg), str(out), "zˤ"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text())
    assert d["rows_of_the_language"] == 5 and sorted(d["removed"]) == ["a", "b", "e"]


def test_compare_reports_rows_and_spellings_that_differ(tmp_path):
    base = {"manifest_sha256": "h", "language": "kab", "rows_of_the_language": 3}
    a = tmp_path / "a.json"; a.write_text(json.dumps({**base, "side": "rev6", "items": ["z"], "removed": {"r1": {"reason": "segment", "tokens": ["z"]}}}))
    b = tmp_path / "b.json"; b.write_text(json.dumps({**base, "side": "rev7", "items": ["z*"], "removed": {"r1": {"reason": "segment", "tokens": ["z"]}, "r2": {"reason": "segment", "tokens": ["zˑ"]}}}))
    out = tmp_path / "o.json"
    assert subprocess.run([sys.executable, TOOL, "compare", str(a), str(b), str(out)], capture_output=True).returncode == 0
    d = json.loads(out.read_text())
    assert d["same_rows"] is False and d["only_rev7_count"] == 1 and d["spellings_rev7_matches_and_rev6_does_not"] == ["zˑ"]
    b.write_text(json.dumps({**base, "manifest_sha256": "other", "side": "rev7", "items": [], "removed": {}}))
    assert subprocess.run([sys.executable, TOOL, "compare", str(a), str(b), str(out)], capture_output=True).returncode != 0

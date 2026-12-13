"""experiments/nc1/paired_recognition.py: paired phone error rate and frame-cap counts of two readouts of one panel."""
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("stit.paired")
REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paired_recognition", REPO / "experiments/nc1/paired_recognition.py")
pr = importlib.util.module_from_spec(spec); spec.loader.exec_module(pr)


def readout(tmp_path, name, edits, cap=(), lang="fr", n=30, drop=()):
    items = [{"condition": "c", "filename": f"s{i}", "language": lang, "seed": s, "edits": edits(i, s), "ref_len": 20, "hit_max_frames": (i, s) in cap}
             for i in range(n) for s in (11, 29) if (i, s) not in drop]
    p = tmp_path / name; p.write_text(json.dumps({"status": "COMPLETE", "items": items})); return str(p)


def test_identical_readouts_show_no_change(tmp_path):
    a = readout(tmp_path, "a.json", lambda i, s: i % 5)
    out = tmp_path / "o.json"
    assert pr.main([str(out), f"X={a}:{a}", "--boot", "500"]) == 0
    v = json.loads(out.read_text())["pairs"]["X"]["fr"]
    assert v["items_paired"] == 60 and v["per"]["units"] == 30 and v["per"]["mean_change"] == 0 and v["per"]["interval95"] == [0.0, 0.0]
    assert v["at_cap"]["units_worse"] == 0 and v["at_cap_candidate"] == 0


def test_a_uniform_worsening_is_measured_per_sentence_with_an_interval_off_zero(tmp_path):
    base = readout(tmp_path, "b.json", lambda i, s: i % 5)
    cand = readout(tmp_path, "c.json", lambda i, s: i % 5 + (2 if i % 3 else 1), cap={(0, 11), (1, 11), (1, 29)})
    out = tmp_path / "o.json"
    assert pr.main([str(out), f"X={cand}:{base}", "--boot", "500"]) == 0
    v = json.loads(out.read_text())["pairs"]["X"]["fr"]
    lo, hi = v["per"]["interval95"]
    assert v["per"]["units_worse"] == 30 and 0 < lo <= v["per"]["mean_change"] <= hi and v["per"]["mean_change"] == pytest.approx((20 * 2 + 10 * 1) / 30 / 20, abs=1e-6)
    assert v["at_cap_candidate"] == 3 and v["at_cap_baseline"] == 0 and v["at_cap"]["units_worse"] == 2      # two SENTENCES, three generations


def test_items_on_one_side_only_are_counted_not_compared(tmp_path):
    base = readout(tmp_path, "b.json", lambda i, s: 1)
    cand = readout(tmp_path, "c.json", lambda i, s: 1, drop={(0, 11), (4, 29)})
    out = tmp_path / "o.json"
    assert pr.main([str(out), f"X={cand}:{base}", "--boot", "200"]) == 0
    v = json.loads(out.read_text())["pairs"]["X"]["fr"]
    assert (v["items_paired"], v["only_candidate"], v["only_baseline"]) == (58, 0, 2)


def test_incomplete_readout_duplicate_item_and_existing_output_are_refused(tmp_path):
    a = readout(tmp_path, "a.json", lambda i, s: 1)
    bad = tmp_path / "bad.json"; bad.write_text(json.dumps({"status": "FAILED", "items": []}))
    with pytest.raises(SystemExit):
        pr.main([str(tmp_path / "o1.json"), f"X={bad}:{a}"])
    d = json.loads(Path(a).read_text()); d["items"].append(d["items"][0]); dup = tmp_path / "dup.json"; dup.write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        pr.main([str(tmp_path / "o2.json"), f"X={dup}:{a}"])
    out = tmp_path / "o.json"; out.write_text("{}")
    assert pr.main([str(out), f"X={a}:{a}"]) == 6

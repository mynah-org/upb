"""experiments/nc1/paired_recognition.py: paired phone error rate and frame-cap counts of two readouts of one panel."""
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("stit.paired")
REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paired_recognition", REPO / "experiments/nc1/paired_recognition.py")
pr = importlib.util.module_from_spec(spec); spec.loader.exec_module(pr)


def readout(tmp_path, name, edits, cap=(), lang="fr", n=30, drop=(), langs=None, cond="c", ref_len=lambda i, s: 20):
    items = [{"condition": cond, "filename": f"s{i}", "language": L, "seed": s, "edits": edits(i, s), "ref_len": ref_len(i, s), "hit_max_frames": (i, s) in cap}
             for L in (langs or [lang]) for i in range(n) for s in (11, 29) if (i, s) not in drop]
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


def test_a_missing_cap_field_several_conditions_and_a_repeated_pair_are_refused(tmp_path):
    a = readout(tmp_path, "a.json", lambda i, s: 1)
    d = json.loads(Path(a).read_text()); del d["items"][3]["hit_max_frames"]; nocap = tmp_path / "nocap.json"; nocap.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="hit_max_frames"):
        pr.main([str(tmp_path / "o1.json"), f"X={nocap}:{a}"])
    d = json.loads(Path(a).read_text()); d["items"] += [{**i, "condition": "other"} for i in d["items"][:4]]; two = tmp_path / "two.json"; two.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="several conditions"):
        pr.main([str(tmp_path / "o2.json"), f"X={two}:{a}"])
    assert pr.main([str(tmp_path / "o3.json"), f"X={two}:{a}", "--condition", "c", "--boot", "200"]) == 0
    assert json.loads((tmp_path / "o3.json").read_text())["pairs"]["X"]["fr"]["items_paired"] == 60
    with pytest.raises(SystemExit, match="twice"):
        pr.main([str(tmp_path / "o4.json"), f"X={a}:{a}", f"X={a}:{a}"])


def test_a_language_on_one_side_only_is_reported_not_a_crash(tmp_path, capsys):
    a = readout(tmp_path, "a.json", lambda i, s: 1, langs=["en", "it"], n=6)
    b = readout(tmp_path, "b.json", lambda i, s: 2, langs=["en"], n=6)
    out = tmp_path / "o.json"
    assert pr.main([str(out), f"X={a}:{b}", "--boot", "200"]) == 4
    d = json.loads(out.read_text())
    assert d["unusable_pairs"] == ["X it"] and d["pairs"]["X"]["en"]["items_paired"] == 12 and "NO PAIRED ITEM" in capsys.readouterr().out


def test_all_languages_together_few_units_use_the_t_interval_and_the_means_are_on_the_same_items(tmp_path):
    base = readout(tmp_path, "b.json", lambda i, s: 2, langs=["en", "it", "sw"], n=6)
    cand = readout(tmp_path, "c.json", lambda i, s: 4 if i == 0 else 2, langs=["en", "it", "sw"], n=6, cap={(1, 11), (1, 29), (2, 11)},
                   ref_len=lambda i, s: 0 if (i, s) == (5, 29) else 20)
    out = tmp_path / "o.json"
    assert pr.main([str(out), f"X={cand}:{base}", "--boot", "200"]) == 0
    d = json.loads(out.read_text())["pairs"]["X"]
    assert d["en"]["interval"] == "t" and d["en"]["per"]["units"] == 6 and d["ALL"]["per"]["units"] == 18
    assert d["ALL"]["at_cap_candidate"] == 9 and d["ALL"]["at_cap_baseline"] == 0 and d["ALL"]["at_cap"]["units_worse"] == 6
    assert d["en"]["items_paired"] == 12 and d["en"]["items_with_error_on_both"] == 11                 # the item without a reference length has no error
    assert d["en"]["per_candidate"] - d["en"]["per_baseline"] == pytest.approx(2 * 0.1 / 11, abs=1e-6)   # both means on the 11 items known on both sides


def test_a_sentence_at_the_cap_in_one_seed_on_each_side_is_no_change(tmp_path):
    a = readout(tmp_path, "a.json", lambda i, s: 1, cap={(0, 11)})
    b = readout(tmp_path, "b.json", lambda i, s: 1, cap={(0, 29)})
    out = tmp_path / "o.json"
    assert pr.main([str(out), f"X={a}:{b}", "--boot", "200"]) == 0
    k = json.loads(out.read_text())["pairs"]["X"]["fr"]["at_cap"]
    assert (k["units_worse"], k["units_better"]) == (0, 0)


def test_a_partial_readout_is_read_and_its_uncalibrated_languages_are_marked(tmp_path):
    """The parent-language panel is always PARTIAL (the recogniser fails its floor on some languages): refusing it
    left block 14.1 without its parent-language table (13 December)."""
    pr.UNCALIBRATED.clear()
    paths = []
    for name, shift in (("c.json", 1), ("b.json", 0)):
        items = [{"condition": "c", "filename": f"s{i}", "language": L, "seed": s, "edits": 2 + shift, "ref_len": 20, "hit_max_frames": False}
                 for L in ("it", "yo") for i in range(12) for s in (11, 29)]
        p = tmp_path / name; p.write_text(json.dumps({"status": "PARTIAL", "valid_languages": {"it": True, "yo": False}, "items": items})); paths.append(str(p))
    out = tmp_path / "o.json"
    assert pr.main([str(out), f"A={paths[0]}:{paths[1]}", "--boot", "200"]) == 0
    r = json.loads(out.read_text())["pairs"]["A"]
    assert r["it"]["recogniser_calibrated"] is True and r["yo"]["recogniser_calibrated"] is False
    assert r["ALL"]["items_paired"] == 48 and r["ALL_CALIBRATED"]["items_paired"] == 24 and r["ALL_CALIBRATED"]["languages"] == ["it"]
    bad = tmp_path / "bad.json"; bad.write_text(json.dumps({"status": "PARTIAL", "items": []}))          # PARTIAL without its validity record
    with pytest.raises(SystemExit, match="PARTIAL"):
        pr.items_of(str(bad))
    inv = tmp_path / "inv.json"; inv.write_text(json.dumps({"status": "INVALID_EVALUATOR", "valid_languages": {"it": False}, "items": []}))
    with pytest.raises(SystemExit, match="INVALID_EVALUATOR"):
        pr.items_of(str(inv))

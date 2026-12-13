"""experiments/nc1/stit_stop_summary.py: the stop table made from STIT's observations."""
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("stit.paired")
REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stit_stop_summary", REPO / "experiments/nc1/stit_stop_summary.py")
ss = importlib.util.module_from_spec(spec); spec.loader.exec_module(ss)


def files(tmp_path, trail, cap=(), n=20):
    """trail: {system: function(item index) -> trailing seconds}; cap: {(system, index)}."""
    man, obs = tmp_path / "m.jsonl", tmp_path / "o.jsonl"
    with man.open("w") as m, obs.open("w") as o:
        for s, f in trail.items():
            for i in range(n):
                m.write(json.dumps({"item": f"s{i}", "system": s, "seed": 11, "hit_cap": (s, i) in cap}) + "\n")
                for measure, v in (("trail_s_est", f(i)), ("active_s_est", 2.0), ("duration_s", 2.5 + f(i)), ("lead_s_est", 0.5), ("sec_per_phone", 0.07)):
                    o.write(json.dumps({"item": f"s{i}#s11", "system": s, "measure": measure, "value": v}) + "\n")
                o.write(json.dumps({"item": f"s{i}#s11", "system": s, "measure": "cap_hit", "value": (s, i) in cap}) + "\n")     # a boolean observation: not a measure of this table
    return str(man), str(obs)


def test_a_later_stop_shows_as_trailing_time_with_equal_speech_and_is_paired_by_item(tmp_path, capsys):
    man, obs = files(tmp_path, {"RAW": lambda i: 1.0 + 0.01 * i, "EMA": lambda i: 2.5 + 0.01 * i, "MIX": lambda i: 1.0 + 0.01 * i + (0.02 if i % 2 else -0.02)}, cap={("EMA", 0), ("EMA", 1)})
    out = tmp_path / "t.json"
    assert ss.main([str(out), man, obs, "RAW", "EMA", "MIX"]) == 0
    d = json.loads(out.read_text())["systems"]
    e, m = d["EMA"], d["MIX"]
    assert e["at_cap"] == 2 and d["RAW"]["at_cap"] == 0 and e["matched_items"] == 20 and e["neither_at_cap"] == 18
    t = e["paired"]["trail_s_est"]
    assert t["mean_change"] == pytest.approx(1.5) and t["items_higher"] == 20 and t["items_lower"] == 0 and t["p_sign"] < 0.001
    assert e["paired"]["active_s_est"]["mean_change"] == pytest.approx(0.0) and e["paired_neither_at_cap"]["trail_s_est"]["items"] == 18
    tm = m["paired"]["trail_s_est"]
    assert abs(tm["mean_change"]) < 1e-9 and tm["items_higher"] == 10 and tm["items_lower"] == 10 and tm["p_sign"] == 1.0     # no shift: the mix is where the baseline is
    assert e["at_cap_change"]["units_worse"] == 2 and "trail vs RAW: +1.500" in capsys.readouterr().out


def test_unknown_or_repeated_systems_and_an_existing_output_are_refused(tmp_path):
    man, obs = files(tmp_path, {"RAW": lambda i: 1.0, "EMA": lambda i: 2.0})
    with pytest.raises(SystemExit):
        ss.main([str(tmp_path / "a.json"), man, obs, "RAW", "NOPE"])
    with pytest.raises(SystemExit):
        ss.main([str(tmp_path / "b.json"), man, obs, "RAW", "EMA", "EMA"])
    out = tmp_path / "c.json"; out.write_text("{}")
    assert ss.main([str(out), man, obs, "RAW", "EMA"]) == 6

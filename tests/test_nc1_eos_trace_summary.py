"""experiments/nc1/eos_trace_summary.py: stop logits against the measured end of speech."""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eos_trace_summary", REPO / "experiments/nc1/eos_trace_summary.py")
et = importlib.util.module_from_spec(spec); spec.loader.exec_module(et)


def test_one_generation_stop_frames_and_the_threshold_sweep():
    # speech ends at frame 20; the logit climbs after it and crosses -1 at frame 30 (the stop)
    trace = [-12.0] * 20 + [-9, -8, -7, -6, -5, -4, -3.5, -3, -2.5, -1.5, 0.5]
    r = et.one(trace, 20, False)
    assert r["frames_to_stop"] == 10 and r["speech"] == -12.0 and r["after_max"] == -3.5
    assert r["sweep"][-1.0] == 10 and r["sweep"][-2.0] == 9 and r["sweep"][-4.0] == 6 and r["sweep"][-8.0] == 2
    # a dip of the logit inside speech: a lower threshold would cut the sentence
    early = [-12.0] * 8 + [-3.5] + [-12.0] * 11 + [-9, -8, -7, -6, -5, -4, -3.5, -3, -2.5, -1.5, 0.5]
    e = et.one(early, 20, False)
    assert e["sweep"][-2.0] == 9 and e["sweep"][-4.0] == "early" and e["sweep"][-8.0] == "early"
    # a generation at the cap: never crossed the threshold; a lower one would have stopped it
    capped = [-12.0] * 20 + [-5.0] * 30
    c = et.one(capped, 20, True)
    assert c["frames_to_stop"] is None and c["sweep"][-1.0] == "cap" and c["sweep"][-4.0] == "cap" and c["sweep"][-6.0] == 0


def test_command_line_matches_traces_to_observations_and_counts(tmp_path, capsys):
    d = tmp_path / "gen"; d.mkdir()
    traces = [{"filename": "a", "seed": 11, "eos": [-12.0] * 20 + [-6, -4, -2, 0.0]}, {"filename": "b", "seed": 11, "eos": [-12.0] * 10 + [-5.0] * 15}, {"filename": "ghost", "seed": 11, "eos": [0.0]}]
    (d / "eos_traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    man = tmp_path / "m.jsonl"; man.write_text("".join(json.dumps({"item": i, "system": "S", "seed": 11, "hit_cap": c}) + "\n" for i, c in (("a", False), ("b", True))))
    obs = tmp_path / "o.jsonl"
    obs.write_text("".join(json.dumps({"item": f"{i}#s11", "system": "S", "measure": m, "value": v}) + "\n" for i, m, v in (("a", "duration_s", 1.84), ("a", "trail_s_est", 0.24), ("b", "duration_s", 2.0), ("b", "trail_s_est", 1.2))))
    out = tmp_path / "t.json"
    assert et.main([str(out), str(man), str(obs), f"S={d}"]) == 0
    s = json.loads(out.read_text())["systems"]["S"]
    assert s["generations"] == 2 and s["at_cap"] == 1 and s["traces_without_an_observation"] == 1
    assert s["trailing_s_by_frames"] == round(3 * 0.08, 4)                      # a: speech ends at frame 20, stop at 23
    assert s["sweep"]["-4.0"] == {"would_stop_early": 0, "still_at_cap": 1, "trailing_s_of_the_others": round(2 * 0.08, 4)}
    assert s["sweep"]["-6.0"]["still_at_cap"] == 0 and et.main([str(out), str(man), str(obs), f"S={d}"]) == 6

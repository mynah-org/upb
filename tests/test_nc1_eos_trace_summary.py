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
    assert {k: s["sweep"]["-4.0"][k] for k in ("would_stop_early", "still_at_cap", "trailing_s_of_the_others")} == {"would_stop_early": 0, "still_at_cap": 1, "trailing_s_of_the_others": round(2 * 0.08, 4)}
    assert s["complete"] is False                                                # a trace without an observation: the join is not complete
    assert s["sweep"]["-6.0"]["still_at_cap"] == 0 and et.main([str(out), str(man), str(obs), f"S={d}"]) == 6


def test_rounded_logits_at_the_threshold_are_counted_as_ambiguous():
    # saved -1.000 may have been -0.9996 online (a stop): the replay cannot tell, and says so
    r = et.one([-12.0] * 10 + [-1.0, -0.2], 10, False)
    assert r["default_crossing"] == 11 and r["ambiguous"][-1.0] is True and r["ambiguous"][-2.0] is False
    clear = et.one([-12.0] * 10 + [-1.2, -0.2], 10, False)
    assert clear["ambiguous"][-1.0] is False
    capped = et.one([-12.0] * 10 + [-4.0] * 5, 10, True)                  # equal to -4.000 while never above it
    assert capped["sweep"][-4.0] == "cap" and capped["ambiguous"][-4.0] is True


def write(tmp_path, traces, manifest):
    d = tmp_path / "gen"; d.mkdir()
    (d / "eos_traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    man = tmp_path / "m.jsonl"; man.write_text("".join(json.dumps({"item": i, "system": "S", "seed": 11, "hit_cap": c}) + "\n" for i, c in manifest))
    obs = tmp_path / "o.jsonl"
    obs.write_text("".join(json.dumps({"item": f"{i}#s11", "system": "S", "measure": m, "value": v}) + "\n" for i, _ in manifest for m, v in (("duration_s", 1.84), ("trail_s_est", 0.24))))
    return d, man, obs


def test_the_default_replay_is_accounted_per_item_and_an_incomplete_join_is_flagged(tmp_path):
    ok = [-12.0] * 20 + [-6, -4, -2, 0.0]
    d, man, obs = write(tmp_path, [{"filename": "a", "seed": 11, "eos": ok}, {"filename": "b", "seed": 11, "eos": [-12.0] * 20 + [-6, -4, -2, -1.0]}],
                        [("a", False), ("b", False), ("c", False)])
    out = tmp_path / "t.json"
    assert et.main([str(out), str(man), str(obs), f"S={d}"]) == 0
    s = json.loads(out.read_text())["systems"]["S"]
    assert s["replay_of_the_default"] == {"stopped_normally": 2, "crossing_at_the_last_saved_frame": 1, "crossing_earlier_than_the_last_saved_frame": 0,
                                          "no_crossing_in_the_saved_trace": 1, "at_cap_but_a_crossing_in_the_trace": 0}
    assert s["sweep"]["-1.0"]["ambiguous_by_rounding"] == 1                       # b: saved exactly -1.000 at its stop
    assert s["manifest_generations_without_a_trace"] == 1 and s["complete"] is False


def test_a_duplicated_trace_is_refused(tmp_path):
    import pytest
    ok = [-12.0] * 20 + [-6, -4, -2, 0.0]
    d, man, obs = write(tmp_path, [{"filename": "a", "seed": 11, "eos": ok}, {"filename": "a", "seed": 11, "eos": ok}], [("a", False)])
    with pytest.raises(SystemExit, match="twice"):
        et.main([str(tmp_path / "t.json"), str(man), str(obs), f"S={d}"])

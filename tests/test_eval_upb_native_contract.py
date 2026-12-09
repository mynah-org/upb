"""Prompt-contract regression cases for the full-checkpoint evaluator (pure Python, no torch)."""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("eval_upb_native", Path(__file__).parents[1] / "scripts" / "eval_upb_native.py")
ev = importlib.util.module_from_spec(spec)
sys.modules["eval_upb_native"] = ev
spec.loader.exec_module(ev)


def row(name, audio, ipa, speaker="s1", **kw):
    return {"filename": name, "audio": audio, "ipa": ipa, "language": "hi", "speaker": speaker, **kw}


def test_intervention_pair_never_prompts_itself():
    # 2026-12-06 defect: base / replace rows share one recording; the old mate rule (different filename only)
    # fed the target recording as the voice prompt.
    rows = [row("u__base", "/d/u.wav", "a ɖ a"), row("u__replace", "/d/u.wav", "a d a")]
    kept, skipped = ev.assign_prompts(rows)
    assert kept == [] and skipped == {"no_independent_mate": 2}


def test_explicit_prompt_equal_to_target_is_rejected():
    kept, skipped = ev.assign_prompts([row("u", "/d/u.wav", "a", prompt_audio="/d/u.wav")])
    assert kept == [] and skipped == {"prompt_is_target_recording": 1}


def test_self_split_must_not_overlap():
    ok = row("u", "/d/t/u.wav", "a", prompt_audio="/d/p/u.wav", self_prompt=True,
             split={"prompt_s": 4.0, "target_start_s": 4.3})
    bad = row("v", "/d/t/v.wav", "a", prompt_audio="/d/p/v.wav", self_prompt=True,
              split={"prompt_s": 4.0, "target_start_s": 3.0})
    kept, skipped = ev.assign_prompts([ok, bad])
    assert [k["prompt_policy"] for k in kept] == ["self_split"] and skipped == {"self_prompt_overlaps_target": 1}


def test_mate_needs_other_recording_and_other_text():
    rows = [row("a", "/d/a.wav", "x y"), row("b", "/d/b.wav", "x y"), row("c", "/d/c.wav", "z")]
    kept, _ = ev.assign_prompts(rows)
    by = {k["filename"]: k for k in kept}
    assert by["a"]["prompt_audio"] == "/d/c.wav" and by["b"]["prompt_audio"] == "/d/c.wav"
    assert by["c"]["prompt_audio"] in ("/d/a.wav", "/d/b.wav")
    assert all(k["prompt_policy"] == "speaker_mate" for k in kept)


def test_prompt_with_same_text_is_rejected():
    kept, skipped = ev.assign_prompts([row("u", "/d/u.wav", "a b", prompt_audio="/d/w.wav", prompt_ipa="a b")])
    assert kept == [] and skipped == {"prompt_shares_target_text": 1}


def test_choose_rows_is_deterministic_and_bounded():
    rows = [row(f"r{i}", f"/d/{i}.wav", "a", duration=3.0 + i % 3) for i in range(20)] + [row("long", "/d/l.wav", "a", duration=40.0)]
    a = ev.choose_rows(rows, {"hi"}, 5, 1.5, 14.0)
    assert len(a) == 5 and a == ev.choose_rows(list(reversed(rows)), {"hi"}, 5, 1.5, 14.0)
    assert all(r["filename"] != "long" for r in ev.choose_rows(rows, set(), 0, 1.5, 14.0))


def test_mates_come_from_the_whole_pool():
    # smoke 2026-12-09: with 2 rows per language every multi-speaker row was skipped, because mates were
    # searched only among the selected rows.
    pool = [row("a", "/d/a.wav", "x"), row("b", "/d/b.wav", "y")]
    kept, skipped = ev.assign_prompts(pool[:1], pool=pool)
    assert kept[0]["prompt_audio"] == "/d/b.wav" and skipped == {}

"""Integration contract between UPB's dose builder / selection curves and STIT's selector (pure Python; needs the
pinned STIT on the path: PYTHONPATH=<stit>/src). Unit tests on each side do not show that the two fit together:
this runs the builder end to end on a synthetic corpus and checks what the experiments rely on."""
import json
import os
import random
import subprocess
import sys

import pytest

stit_select = pytest.importorskip("stit.select")
ROOT = os.path.join(os.path.dirname(__file__), "..")
PHONES = ["pa", "ta", "ka", "ʃi", "ʒu", "ŋo", "ʁe", "θa", "ða", "mi", "nu", "lo"]


def corpus(tmp_path, readers=60, per=24, seed=1):
    r = random.Random(seed)
    audio = tmp_path / "audio"; audio.mkdir()
    src = tmp_path / "source.jsonl"
    with open(src, "w", encoding="utf-8") as f:
        for k in range(readers):
            for i in range(per):
                p = audio / f"{1000 + k}_{k}_{i:06d}.flac"
                p.write_bytes(b"x")
                f.write(json.dumps({"path": str(p), "duration": r.choice([6.0, 9.0, 12.0]), "transcript": " ".join(r.choice(PHONES) for _ in range(6))}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"path": "/elsewhere/other_language.flac", "duration": 5.0, "transcript": "audio pa"}) + "\n")   # 'audio' only in the text
    return src, audio


def run(script, *args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    return subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "s1", script), *map(str, args)], capture_output=True, text=True, env=env)


def test_builder_and_selector_fit_together_and_keep_the_experiment_contract(tmp_path):
    src, audio = corpus(tmp_path)
    out = tmp_path / "dose"
    r = run("build_dose.py", src, str(audio), "xx", out, "--hours", "0.25,0.5")
    assert r.returncode == 0, r.stdout + r.stderr
    rep = json.load(open(out / "REPORT.json", encoding="utf-8"))
    assert rep["status"] == "COMPLETE" and rep["problems"] == [] and rep["rows_found"] == 60 * 24      # the foreign row is not taken
    assert rep["selector"]["version"] == stit_select.VERSION and int(rep["selector"]["version"]) >= 2  # the corrected selector
    assert not any(rep["leakage_check"].values())

    def rows(name):
        return [json.loads(x) for x in open(out / name, encoding="utf-8")]

    ev, r25, r50, p25 = rows("eval.jsonl"), rows("R0.25.jsonl"), rows("R0.5.jsonl"), rows("P0.25.jsonl")
    ev_spk, ev_txt = {x["speaker"] for x in ev}, {" ".join(x["ipa"].lower().split()) for x in ev}
    for sub in (r25, r50, p25):                                 # independent check of the builder's own leakage report
        assert not ({x["speaker"] for x in sub} & ev_spk) and not ({" ".join(x["ipa"].lower().split()) for x in sub} & ev_txt)
        assert all("prompt_audio" not in x for x in sub)        # prompts are assigned inside the subset by its consumer
        per = {}
        for x in sub:
            per[x["speaker"]] = per.get(x["speaker"], 0) + x["duration"]
        assert max(per.values()) <= 150.0 and min(sum(1 for y in sub if y["speaker"] == k) for k in per) >= 2
    assert {x["filename"] for x in r25} <= {x["filename"] for x in r50}                              # nested doses
    assert {x["speaker"] for x in p25} == {x["speaker"] for x in r25} or {x["speaker"] for x in p25} <= {x["speaker"] for x in r25}
    assert abs(sum(x["duration"] for x in p25) - sum(x["duration"] for x in r25)) <= 12.0             # equal seconds within one row
    cov = rep["subsets"]
    assert cov["P0.25"]["coverage"]["contexts"]["covered"] >= cov["R0.25"]["coverage"]["contexts"]["covered"]
    assert set(cov["R0.25"]["coverage"]["contexts"]["with_at_least"]) == {"2", "3", "5", "10"}        # exposure counts are part of the contract

    c = run("selection_curves.py", src, str(audio), out / "REPORT.json", tmp_path / "curves.json", "--budgets-min", "5,10")
    assert c.returncode == 0, c.stdout + c.stderr
    curves = json.load(open(tmp_path / "curves.json", encoding="utf-8"))
    assert set(curves["methods"]) == {"random", "breadth", "depth", "balanced", "rare_floor"} and curves["selector"]["version"] == stit_select.VERSION


def test_curves_refuse_a_report_without_the_held_out_texts(tmp_path):
    src, audio = corpus(tmp_path, readers=40)
    old = tmp_path / "old_report.json"
    old.write_text(json.dumps({"eval_readers": ["1000"], "limits": {"min_s": 2.0, "max_s": 20.0}}))
    c = run("selection_curves.py", src, str(audio), old, tmp_path / "curves.json")
    assert c.returncode != 0 and "eval_texts" in (c.stdout + c.stderr)

"""Queue entries: $HOME in ENVIRONMENT values is expanded like in arguments, and no variable reaches the runner as a literal
(the French curve of 13 December was dispatched with UPB_DONOR_MANIFEST='$HOME/...' and failed at once)."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(tmp_path, env, args=("ARM", "$HOME/x/ck.pt")):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"tag": "t", "entries": [{"id": "A-TRAIN", "step": "train", "args": list(args), "env": env, "gpu_h": 0.1}]}))
    return subprocess.run([sys.executable, str(ROOT / "experiments" / "nc1" / "entries.py"), str(spec)], capture_output=True, text=True)


def test_home_in_an_environment_value_is_expanded(tmp_path):
    r = render(tmp_path, {"UPB_DONOR_MANIFEST": "$HOME/data/R3.jsonl", "UPB_GATE_STAGE": "R6P"})
    assert r.returncode == 0, r.stderr
    cmd = json.loads(r.stdout)[0]["command"]
    assert "$" not in cmd.replace("{run_dir}", "") and f"UPB_DONOR_MANIFEST={os.path.expanduser('~')}/data/R3.jsonl " in cmd


def test_another_variable_in_an_environment_value_is_refused(tmp_path):
    for bad in ("$UPB_RUNTIME/data/R3.jsonl", "/data/$HOME/R3.jsonl", "${HOME}/R3.jsonl"):
        r = render(tmp_path, {"UPB_DONOR_MANIFEST": bad})
        assert r.returncode != 0 and "unexpanded variable" in r.stderr, bad


def test_the_specification_of_the_french_curve_renders_without_a_literal_variable():
    spec = ROOT / "reviews" / "20261213_night" / "specs" / "spec_w1_f2.json"
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "nc1" / "entries.py"), str(spec)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert all("$" not in e["command"].replace("{run_dir}", "") for e in json.loads(r.stdout))

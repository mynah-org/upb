"""experiments/nc1/run.sh: raw and EMA generations never share a directory (UPB_GEN_WEIGHTS=ema <-> arm *-EMA)."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")


pytestmark = pytest.mark.skipif(BASH is None or shutil.which("sha256sum") is None, reason="needs bash and sha256sum")
GNU_SUM = BASH is not None and subprocess.run("sha256sum --version 2>/dev/null | grep -q GNU", shell=True).returncode == 0     # `preserve` uses `sha256sum -c --quiet` (workers: GNU)
PANEL_SHA = "c1d64f18d8aa467136f327792eed9003918a483620f54eb8af8b0e417e0f3711"      # the preservation panel run.sh pins


def tree(tmp_path):
    (tmp_path / "experiments/nc1").mkdir(parents=True)
    (tmp_path / "standalone").mkdir()
    shutil.copy(REPO / "experiments/nc1/run.sh", tmp_path / "experiments/nc1/run.sh")
    rt = tmp_path / "rt"
    (tmp_path / "standalone/env.sh").write_text(
        f'UPB_RUNTIME="{rt}"; UPB_LEDGER="{tmp_path}/a/b/L.json"; UPB_STAGE="{tmp_path}/stage"; UPB_PY=python3; UPB_REPO="{tmp_path}"\n'
        'upb_commit() { echo abc1234; }\n')
    # stand-in for the pinned evaluator's launcher: records its arguments and, as the evaluator does, the weights used
    stub = ('#!/usr/bin/env bash\nmkdir -p "$1"; printf "%s\\n" "$@" > "$1/args.txt"; echo "rev=$UPB_EVAL_UPBN_REV" > "$1/rev.txt"\n'
            'w=raw; [[ " $* " == *" --weights ema "* ]] && w=ema; [[ -n "${STUB_RECORDS:-}" ]] && w=$STUB_RECORDS\n'
            'echo "{\\"contract\\": {\\"checkpoint\\": {\\"weights\\": \\"$w\\"}}}" > "$1/results.json"\n')
    (tmp_path / "standalone/run_generate.sh").write_text(stub)
    pan = tmp_path / "stage/regression/upb_native_r9/panels"; pan.mkdir(parents=True)
    (pan / "panel_test8.jsonl").write_text("x\n")
    run_sh = tmp_path / "experiments/nc1/run.sh"       # the pinned hash of the preservation panel -> the stand-in panel's
    import hashlib
    run_sh.write_text(run_sh.read_text().replace(PANEL_SHA, hashlib.sha256(b"x\n").hexdigest()))
    (tmp_path / "standalone/run_score.sh").write_text('#!/usr/bin/env bash\ntouch "$1/scored"\n')
    return rt


def run(tmp_path, step, args, weights=None, records=None):
    env = {k: v for k, v in os.environ.items() if k not in ("UPB_GEN_WEIGHTS", "STUB_RECORDS")}
    if records is not None:
        env["STUB_RECORDS"] = records
    if weights is not None:
        env["UPB_GEN_WEIGHTS"] = weights
    res = tmp_path / f"res_{len(list(tmp_path.glob('res_*.json')))}.json"
    p = subprocess.run([BASH, str(tmp_path / "experiments/nc1/run.sh"), step, str(res), *args], env=env, capture_output=True, text=True)
    return p.returncode, json.loads(res.read_text())


def test_raw_generation_passes_no_weights_option(tmp_path):
    rt = tree(tmp_path)
    rc, r = run(tmp_path, "gen", ["K0", "/ck.pt", "zx", "/p.jsonl"])
    assert rc == 0 and r["status"] == "COMPLETE"
    assert "--weights" not in (rt / "exp/nc1/K0/gen_zx/args.txt").read_text()


def test_ema_generation_goes_to_its_own_arm_with_the_option(tmp_path):
    rt = tree(tmp_path)
    rc, r = run(tmp_path, "read", ["K0-EMA", "/ck.pt", "zx", "/p.jsonl"], weights="ema")
    assert rc == 0, r
    lines = (rt / "exp/nc1/K0-EMA/gen_zx/args.txt").read_text().split("\n")
    assert lines[-3:-1] == ["--weights", "ema"] and (rt / "exp/nc1/K0-EMA/gen_zx/scored").exists()
    rc, r = run(tmp_path, "gen-lang", ["FR3-EMA", "/ck.pt", "fr1000", "/p.jsonl", "fr"], weights="ema")
    assert rc == 0 and "--weights\nema" in (rt / "exp/nc1/FR3-EMA/gen_fr1000/args.txt").read_text()


@pytest.mark.parametrize("step,args,weights", [
    ("gen", ["K0", "/ck.pt", "zx", "/p.jsonl"], "ema"),            # EMA into a raw arm's directory
    ("gen", ["K0-EMA", "/ck.pt", "zx", "/p.jsonl"], None),         # raw into an EMA arm's directory
    ("read", ["K0-EMA", "/ck.pt", "zx", "/p.jsonl"], "raw"),       # only `ema` is a value
    ("gen-lang", ["FR3", "/ck.pt", "fr", "/p.jsonl", "fr"], "ema"),
    ("score", ["K0-EMA", "zx"], "ema"),                            # not a generation step
    ("cleanup", ["K0"], "ema"),
])
def test_mismatched_weights_and_arm_are_refused_before_anything_is_written(tmp_path, step, args, weights):
    rt = tree(tmp_path)
    rc, r = run(tmp_path, step, args, weights)
    assert rc != 0 and r["status"] == "FAILED" and ("weights" in r["log_tail"] or "UPB_GEN_WEIGHTS" in r["log_tail"])
    assert not list((rt / "exp/nc1").glob("*/gen_*"))


def args_of(rt, arm, gen):
    return (rt / f"exp/nc1/{arm}/{gen}/args.txt").read_text().split("\n")


def test_every_generation_step_passes_the_option_on_ema_and_not_on_raw(tmp_path):
    rt = tree(tmp_path)
    for step, extra, gen in (("gen", ["zx", "/p.jsonl"], "gen_zx"), ("read", ["sx", "/p.jsonl"], "gen_sx"), ("preserve", [], "gen_pv"), ("gen-lang", ["fr", "/p.jsonl", "fr"], "gen_fr")):
        if step == "preserve" and not GNU_SUM:
            continue
        rc, r = run(tmp_path, step, ["K0-EMA", "/ck.pt", *extra], weights="ema")
        assert rc == 0 and r["gen_weights_requested"] == "ema", (step, r)
        assert args_of(rt, "K0-EMA", gen)[-3:-1] == ["--weights", "ema"], step
        rc, r = run(tmp_path, step, ["K0", "/ck.pt", *extra])
        assert rc == 0 and r["gen_weights_requested"] is None, (step, r)
        assert "--weights" not in args_of(rt, "K0", gen), step


def test_an_explicit_revision_does_not_displace_the_option(tmp_path):
    rt = tree(tmp_path)
    assert run(tmp_path, "read", ["G1-EMA", "/ck.pt", "zx", "/p.jsonl", "16ceef2"], weights="ema")[0] == 0
    assert args_of(rt, "G1-EMA", "gen_zx")[-3:-1] == ["--weights", "ema"] and (rt / "exp/nc1/G1-EMA/gen_zx/rev.txt").read_text() == "rev=16ceef2\n"
    if GNU_SUM:
        assert run(tmp_path, "preserve", ["G1-EMA", "/ck.pt", "16ceef2"], weights="ema")[0] == 0
        assert (rt / "exp/nc1/G1-EMA/gen_pv/rev.txt").read_text() == "rev=16ceef2\n" and args_of(rt, "G1-EMA", "gen_pv")[-3:-1] == ["--weights", "ema"]
    assert run(tmp_path, "gen-lang", ["FR3-EMA", "/ck.pt", "fr", "/p.jsonl", "fr", "c89b99e"], weights="ema")[0] == 0
    assert (rt / "exp/nc1/FR3-EMA/gen_fr/rev.txt").read_text() == "rev=c89b99e\n" and "c89b99e" not in args_of(rt, "FR3-EMA", "gen_fr")
    assert run(tmp_path, "gen-lang", ["FR3", "/ck.pt", "fr", "/p.jsonl", "fr"])[0] == 0
    assert (rt / "exp/nc1/FR3/gen_fr/rev.txt").read_text() == "rev=abc1234\n"          # default: this commit


@pytest.mark.parametrize("arm", ["K0-EMA/", "K0-EMA/.", "../K0-EMA", "K0-ema", "K0 -EMA", ""])
def test_an_arm_name_that_would_reach_an_ema_directory_raw_is_refused(tmp_path, arm):
    rt = tree(tmp_path)
    rc, r = run(tmp_path, "gen", [arm, "/ck.pt", "zx", "/p.jsonl"])
    assert rc != 0 and r["status"] == "FAILED" and not list(rt.glob("exp/nc1/*/gen_*")) and not list(rt.glob("exp/gen_*"))


def test_scoring_an_ema_arm_needs_no_variable(tmp_path):
    rt = tree(tmp_path)
    assert run(tmp_path, "gen", ["K0-EMA", "/ck.pt", "zx", "/p.jsonl"], weights="ema")[0] == 0
    rc, r = run(tmp_path, "score", ["K0-EMA", "zx"])
    assert rc == 0 and (rt / "exp/nc1/K0-EMA/gen_zx/scored").exists()


def test_a_generation_whose_record_names_other_weights_fails(tmp_path):
    rt = tree(tmp_path)
    rc, r = run(tmp_path, "read", ["K0-EMA", "/ck.pt", "zx", "/p.jsonl"], weights="ema", records="raw")     # the option was not honoured
    assert rc != 0 and "records 'raw'" in r["log_tail"] and not (rt / "exp/nc1/K0-EMA/gen_zx/scored").exists()
    rc, r = run(tmp_path, "gen-lang", ["K0", "/ck.pt", "fr", "/p.jsonl", "fr"], records="ema")
    assert rc != 0 and "records 'ema'" in r["log_tail"]
    if GNU_SUM:
        rc, r = run(tmp_path, "preserve", ["K0", "/ck.pt"], records="ema")
        assert rc != 0 and "records 'ema'" in r["log_tail"]


def test_a_complete_directory_found_with_the_wrong_record_is_not_scored(tmp_path):
    rt = tree(tmp_path)
    d = rt / "exp/nc1/K0-EMA/gen_zx"; d.mkdir(parents=True)                 # e.g. made by hand, raw, under an EMA name
    (d / "results.json").write_text(json.dumps({"contract": {"checkpoint": {"weights": "raw"}}}))
    rc, r = run(tmp_path, "read", ["K0-EMA", "/ck.pt", "zx", "/p.jsonl"], weights="ema")
    assert rc != 0 and not (d / "scored").exists() and not (d / "args.txt").exists()


def test_a_failed_attempt_is_moved_aside_and_the_repeat_keeps_the_option(tmp_path):
    rt = tree(tmp_path)
    d = rt / "exp/nc1/K0-EMA/gen_zx"; d.mkdir(parents=True); (d / "half.wav").write_text("x")
    assert run(tmp_path, "gen", ["K0-EMA", "/ck.pt", "zx", "/p.jsonl"], weights="ema")[0] == 0
    assert args_of(rt, "K0-EMA", "gen_zx")[-3:-1] == ["--weights", "ema"] and not (d / "half.wav").exists()
    assert len(list((rt / "exp/nc1/K0-EMA").glob("gen_zx.failed_*/half.wav"))) == 1


def test_entries_expand_the_home_prefix_and_refuse_another_variable(tmp_path):
    import sys
    spec = {"tag": "t", "entries": [{"id": "A", "step": "gen", "args": ["K0-EMA", "$HOME/x/ck.pt", "zx", "$HOME/p.jsonl"], "env": {"UPB_GEN_WEIGHTS": "ema"}, "gpu_h": 0.1}]}
    f = tmp_path / "s.json"; f.write_text(json.dumps(spec))
    out = subprocess.run([sys.executable, str(REPO / "experiments/nc1/entries.py"), str(f)], capture_output=True, text=True)
    cmd = json.loads(out.stdout)[0]["command"]
    assert "$" not in cmd and os.path.expanduser("~") + "/x/ck.pt" in cmd and cmd.startswith("UPB_GEN_WEIGHTS=ema UPB_STAGE_ESTIMATE_H=0.1 ")
    spec["entries"][0]["args"][1] = "$STAGE/ck.pt"; f.write_text(json.dumps(spec))
    out = subprocess.run([sys.executable, str(REPO / "experiments/nc1/entries.py"), str(f)], capture_output=True, text=True)
    assert out.returncode != 0 and "unexpanded" in out.stderr

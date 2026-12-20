"""Regression tests for the §59 PV47S expect-glob defect class.

The §59 stage-1 builder cloned PV47 queue entries per fresh gen-seed but
renamed only the run directory and --seed flag, leaving the expect stage
glob ``*__s47.wav`` / ``audio_s47`` in place. All ten generations verified
INCONCLUSIVE (technically COMPLETE) and their scores BLOCKED. The §60
builders assert fail-closed; these tests pin that behaviour on synthetic
entries (pure python, no worker needed).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B3EOS = ROOT / "reviews/20261220_s60/build_b3eos.py"
R1 = ROOT / "reviews/20261220_s60/build_r1.py"


def _pv47_pair():
    rnd = "SEQSTEP5B3AR-S23PV47-EMA"
    gen = {
        "id": "SA-E1-DGX2-SEQSTEP5B3AR-23-PV47-GEN",
        "command": (f"bash run.sh gen x {rnd} "
                    "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5B3AR-S23/train/"
                    "checkpoint_002000.pt pv8 panel.jsonl --seed 47"),
        "expect": {"version": 1, "stages": [
            {"name": "audio_s11", "glob": [f"/x/{rnd}/gen_pv8/wav/*__s11.wav"]},
            {"name": "audio_s47", "glob": [f"/x/{rnd}/gen_pv8/wav/*__s47.wav"]},
        ]},
        "status": "PASS",
    }
    sco = {
        "id": "SA-E1-DGX2-SEQSTEP5B3AR-23-PV47-SCORE",
        "command": f"bash preserve.sh {rnd}@/x/{rnd}/gen_pv8",
        "expect": {"version": 1, "stages": [
            {"name": "scored", "nonempty": [f"/x/{rnd}/{rnd}_preserve/recognition.json"]}]},
        "depends": ["SA-E1-DGX2-SEQSTEP5B3AR-23-PV47-GEN"],
        "status": "PASS",
    }
    return [gen, sco]


def test_b3eos_seed_globs_renamed(tmp_path):
    q = tmp_path / "q.json"
    out = tmp_path / "out.json"
    q.write_text(json.dumps(_pv47_pair()))
    r = subprocess.run([sys.executable, str(B3EOS), str(q), str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    entries = json.loads(out.read_text())
    gens = [e for e in entries if e["id"].endswith("-GEN")]
    assert len(gens) == 5
    for e in gens:
        seed = e["id"].split("PV47S")[1].split("-")[0]
        ds = json.dumps(e)
        assert "__s47" not in ds and "audio_s47" not in ds
        assert f"__s{seed}.wav" in ds and f"audio_s{seed}" in ds
        assert f"--seed {seed}" in e["command"]
        assert "checkpoint_002000.pt" in e["command"]
    scores = [e for e in entries if e["id"].endswith("-SCORE")]
    assert len(scores) == 5
    for e in scores:
        seed = e["id"].split("PV47S")[1].split("-")[0]
        assert e["depends"] == [f"SA-E1-DGX2-SEQSTEP5B3AR-23-PV47S{seed}-GEN"]
        assert "__s47" not in json.dumps(e)


def _b3b_entries():
    out = []
    for suffix in ("TRAIN", "DE500-GEN", "AR500-GEN", "AR500-SCORE"):
        cmd = "run.sh"
        if suffix == "TRAIN":
            cmd = ("bash r.sh train x SEQSTEP5B3AR-S23 "
                   "/x/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt "
                   "--seed 23 --steps 2000 --save-every 2000")
        elif suffix.endswith("GEN"):
            cmd = ("bash r.sh gen x SEQSTEP5B3AR-S23AR-EMA "
                   "/x/SEQSTEP5B3AR-S23/train/checkpoint_002000.pt ar500 m")
        elif suffix.endswith("SCORE"):
            cmd = ("bash preserve.sh SEQSTEP5B3AR-S23AR-EMA@"
                   "/x/SEQSTEP5B3AR-S23AR-EMA/gen_ar500")
        out.append({"id": f"SA-E1-DGX2-SEQSTEP5B3AR-23-{suffix}",
                    "command": cmd, "status": "PENDING"})
    # pad to the 13-entry shape the builder asserts on (ids unused beyond AR/TRAIN)
    fillers = ["ES500-GEN", "ES500-SCORE", "DE500-SCORE", "PT500-GEN",
               "PT500-SCORE", "PV500-GEN", "PV500-SCORE", "PV47-GEN", "PV47-SCORE"]
    for suffix in fillers:
        out.append({"id": f"SA-E1-DGX2-SEQSTEP5B3AR-23-{suffix}",
                    "command": "bash r.sh gen x SEQSTEP5B3AR-S23DE-EMA "
                               "/x/SEQSTEP5B3AR-S23/train/checkpoint_002000.pt de500 m",
                    "status": "PENDING"})
    return out


def test_r1_curve_checkpoints_and_seed(tmp_path):
    src = tmp_path / "b3b.json"
    out = tmp_path / "r1.json"
    src.write_text(json.dumps(_b3b_entries()))
    r = subprocess.run([sys.executable, str(R1), str(src), str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    entries = json.loads(out.read_text())
    train = [e for e in entries if e["id"].endswith("-TRAIN")][0]
    assert "--seed 11" in train["command"]
    assert "--save-every 500" in train["command"]
    assert "--steps 2000" in train["command"]
    for step in (500, 1000, 1500):
        gen = [e for e in entries if e["id"].endswith(f"AR500C{step}-GEN")][0]
        assert f"checkpoint_{step:06d}.pt" in gen["command"]
        assert f"SEQSTEP5R1AR-S11AR-C{step}-EMA" in json.dumps(gen)

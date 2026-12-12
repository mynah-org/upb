"""Seed replication of stage XZS: the arms are the seed-1 arms with the seed, the run name and the parent copy changed,
nothing starts by itself, and the lane on worker 1 is one serial chain (pure)."""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / "r9" / "next" / f"make_{name}_entries.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


N6, N5 = load("night6"), load("night5")
W1, W2 = N6.worker1(), N6.worker2()
BY = {e["id"]: e for e in W1 + W2}
REF = {e["id"]: e for e in N5.worker1()}


def test_everything_is_held_and_training_goes_through_the_ledger_gate():
    assert len(BY) == len(W1) + len(W2) and all(e["status"] == "HELD" and e["held_reason"] for e in W1 + W2)
    g = BY["R10n-XZS-GATE"]
    assert "budget_guard.py" in g["command"] and " 80 4.8 " in g["command"] and "audit_ledger.py gate" in g["command"] and "--worker w2" in g["command"]
    trains = [e for e in W2 if "run_acq3_train.sh" in e["command"]]
    assert len(trains) == 4 and all(e["held_reason"].startswith("LEDGER") and e["depends"] == ["R10n-XZS-GATE"] and "audit_ledger.py gate" in e["preflight"] for e in trains)
    assert all(t["id"] in g["command"] for t in trains)


def test_each_arm_is_the_seed_1_arm_with_only_seed_name_and_parent_copy_changed():
    seeds = {2: "20261211", 3: "20261212"}
    for arm in ("HYBRID", "FLAT"):
        ref = REF[f"R10n-XZS-R10-{arm}-XZS-TRAIN"]["command"]
        for s, value in seeds.items():
            cmd = BY[f"R10n-XZS-R10-{arm}-XZS-S{s}-TRAIN"]["command"]
            same = cmd.replace(f"R10-{arm}-XZS-S{s}", f"R10-{arm}-XZS").replace("/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt", "/runs/W2-HYBRID/train/checkpoint_008000.pt")
            assert re.sub(r"--seed \d+", "--seed X", same) == re.sub(r"--seed \d+", "--seed X", ref), (arm, s)
            assert f"--seed {value}" in cmd and "--exclude-donor-segments zˤ,sˤ" in cmd and "sˤ:s" not in cmd and "zˤ:z" not in cmd
    assert "/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt" in BY["R10n-XZS-R10-HYBRID-XZS-S2-TRAIN"]["command"]
    assert "/runs/W2-FLAT/train/checkpoint_008000.pt" in BY["R10n-XZS-R10-FLAT-XZS-S3-TRAIN"]["command"]


def test_worker_1_reads_every_arm_on_both_panels_in_one_serial_chain_that_survives_failures():
    known = set(BY) | {"R10r-XZ2-REL2-PE", "R10n-XQH-GATE"}
    assert all(set(e["depends"]) <= known for e in W1 + W2)
    fetches = [e for e in W1 if e["id"].startswith("R10u-FETCH-")]
    assert len(fetches) == 4 and all("FAILED" in e["allow_dependency_status"] for e in fetches)
    for f in fetches:
        run = f["id"].replace("R10u-FETCH-R10-", "")
        for kind in ("XZ2", "SX2"):
            p = BY[f"R10r-{kind}-{run}"]
            assert p["depends"] == [f["id"]] and p["allow_dependency_status"] == ["PASS"] and "budget_guard.py" in p["command"] and f"/runs/FROM-PEER/R10-{run}/checkpoint_001000.pt" in p["command"]
    assert all({"FAILED", "BLOCKED"} <= set(e["allow_dependency_status"]) for e in fetches)          # a failed fetch leaves BLOCKED panels behind
    assert [e["depends"] for e in fetches] == [["R10r-XZ2-REL2-PE"]] + [[f"R10r-XZ2-{r}", f"R10r-SX2-{r}"] for r in ("HYBRID-XZS-S2", "FLAT-XZS-S2", "HYBRID-XZS-S3")]
    for kind, name in (("XZ2", "kab_zx2.jsonl"), ("SX2", "kab_sx2.jsonl")):
        assert all(name in e["command"] for e in W1 if e["id"].startswith(f"R10r-{kind}-"))


def test_evaluations_are_ledger_held_and_no_output_collides_with_the_seed_1_entries():
    evals = [e for e in W2 if "-EVAL" in e["id"]]
    assert len(evals) == 8 and all(e["held_reason"].startswith("LEDGER") and e["id"] in BY["R10n-XZS-GATE"]["command"] for e in evals)
    new, old = [e["result_file"] for e in W1 + W2 if not e["id"].endswith("-GATE")], {e["result_file"] for e in REF.values()}
    assert len(set(new)) == len(new) and not set(new) & old
    for arm, parent in (("HYBRID", "/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt"), ("FLAT", "/runs/W2-FLAT/train/checkpoint_008000.pt")):
        assert all(parent in BY[f"R10n-XZS-R10-{arm}-XZS-S{s}-TRAIN"]["command"] for s in (2, 3))

"""The entries prepared for the evening of 2026-12-11: nothing can start by itself, nothing escapes the budget guard
or the ledger gate. Pure Python (the generator only builds JSON)."""
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tonight", ROOT / "experiments" / "r9" / "next" / "make_tonight_entries.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
W1, W2 = T.worker1(), T.worker2()
ALL = W1 + W2


def test_every_entry_is_held_and_ids_are_unique():
    assert all(e["status"] == "HELD" and e.get("held_reason") for e in ALL)
    assert len({e["id"] for e in ALL}) == len(ALL)


def test_every_gpu_command_goes_through_the_budget_guard_at_the_authorised_ceiling():
    for e in ALL:
        gpu = any(k in e["command"] for k in ("run_iv_panel.sh", "run_xz_eval.sh", "run_eos_dump.sh"))
        if gpu:
            assert "budget_guard.py" in e["command"] and " 60 " in e["command"], e["id"]
    gates = [e for e in ALL if e["id"].endswith("-GATE")]
    assert {e["id"] for e in gates} == {"R10n-UNSH-GATE", "R10n-XQH-GATE", "R10n-XJH-GATE"}
    for e in gates:
        assert all(k in e["command"] for k in ("budget_guard.py", "check_arm_commands.py", "audit_ledger.py gate", "qrelease.py")), e["id"]


def test_training_and_its_readouts_wait_for_their_stage_gate():
    by = {e["id"]: e for e in ALL}
    for e in ALL:
        if e["id"].endswith("-TRAIN"):
            stage = e["id"].split("-")[1]
            assert e["depends"] == [f"R10n-{stage}-GATE"] and "LEDGER" in e["held_reason"] and "run_acq3_train.sh" in e["command"]
        if "-EVAL" in e["id"]:
            assert by[e["depends"][0]]["id"].endswith("-TRAIN")


def test_the_minimal_causal_table_runs_first_in_its_declared_order_behind_the_validation():
    iv = [e for e in W1 if e["id"].startswith("R10t-IV-")]
    mini = iv[:len(T.MINIMAL)]
    assert [e["id"] for e in mini] == ["R10t-IV-ZX-" + n.upper().replace("_", "-") for n in T.MINIMAL]
    assert mini[0]["depends"] == ["R10v-GAP-CAUSAL"] and mini[0]["allow_dependency_status"] == ["PASS"]
    assert all(b["depends"] == [a["id"]] for a, b in zip(mini, mini[1:]))
    assert all(e["depends"] == [mini[-1]["id"]] for e in iv[len(mini):])               # nothing of the extended table before the minimal one
    assert next(e for e in W1 if e["id"] == "R10n-UNSH-GATE")["depends"] == [mini[-1]["id"]]


def test_every_specification_named_exists_and_outputs_are_new_directories_outside_standard_names():
    specs = ROOT / "experiments" / "r9" / "next" / "validation" / "specs"
    for n in T.MINIMAL + T.EXTENDED + T.PLAIN:
        assert (specs / f"{n}.json").is_file(), n
        assert json.load(open(specs / f"{n}.json", encoding="utf-8"))["select"]["segments"] in (["zˤ"], ["z"], [])
    for e in ALL:
        if e["id"].startswith("R10t-IV-"):
            assert e["result_file"].endswith("/iv_panel.json") and "test ! -e" in e["preflight"] and "gap_cycle_20261211/runs/IV/" in e["result_file"]
    plain = [e for e in W1 if e["id"].startswith("R10t-IV-ZT-")]
    assert len(plain) == len(T.PLAIN) and all("kab_ztwin.jsonl" in e["command"] for e in plain)     # injections are read on the plain-z panel


def test_held_out_arms_exclude_their_segments_from_the_rows_and_from_the_margin():
    cmd = {e["id"]: e["command"] for e in ALL}
    xj = cmd["R10n-XJH-R10-HYBRID-XJ-TRAIN"]
    assert "--exclude-donor-segments zˤ,ðˤ" in xj and "zˤ:z" not in xj and "ðˤ:ð" not in xj
    xq = cmd["R10n-XQH-R10-HYBRID-XQ-TRAIN"]
    assert "--exclude-donor-segments q " in xq and "q:k" not in xq
    seen, held = cmd["R10n-UNSH-R10-UNSH-A4K-TRAIN"], cmd["R10n-UNSH-R10-UNSH-XZ-TRAIN"]
    assert "W2-HYBRID-UNSH" in seen and "W2-HYBRID-UNSH" in held and "--exclude-donor-segments zˤ" in held and "--exclude-donor-segments" not in seen


def test_peer_fetches_are_last_in_the_lane():
    ids = [e["id"] for e in W1]
    first_fetch = min(i for i, x in enumerate(ids) if x.startswith("R10t-FETCH-"))
    assert not any(x.startswith(("R10t-IV-", "R10t-EOSDUMP-", "R10n-")) for x in ids[first_fetch:])

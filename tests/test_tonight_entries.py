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


def test_necessity_then_sufficiency_run_first_as_one_serial_chain_behind_the_validation():
    iv = [e for e in W1 if e["id"].startswith("R10t-IV-")]
    n = len(T.MINIMAL) + len(T.SUFFICIENCY)
    assert [e["id"] for e in iv[:n]] == ["R10t-IV-ZX-" + x.upper().replace("_", "-") for x in T.MINIMAL] + ["R10t-IV-ZT-" + x.upper().replace("_", "-") for x in T.SUFFICIENCY]
    assert iv[0]["depends"] == ["R10v-GAP-CAUSAL"] and iv[0]["allow_dependency_status"] == ["PASS"]
    assert all(b["depends"] == [a["id"]] and b["allow_dependency_status"] == ["PASS"] for a, b in zip(iv[:n], iv[1:n]))
    ids = [e["id"] for e in W1]
    assert ids.index(iv[n]["id"]) > max(i for i, x in enumerate(ids) if x.startswith(("R10t-FETCH-", "R10r-QX2", "R10r-XZ2-HYBRID")))   # extended cells after the peer readouts
    assert all(len(e["depends"]) == 1 for e in iv)


def test_the_optional_stage_is_last_and_the_dumps_do_not_wait_for_it():
    ids = [e["id"] for e in W1]
    assert ids.index("R10n-UNSH-GATE") > max(i for i, x in enumerate(ids) if x.startswith("R10t-IV-"))
    assert all(x.startswith(("R10n-UNSH", "R10r-XZ2-UNSH")) for x in ids[ids.index("R10n-UNSH-GATE"):])
    by = {e["id"]: e for e in W1}
    assert by["R10t-EOSDUMP-R10-HYBRID-XZ"]["depends"] == ["R10v-GAP-EOSDUMP"] and by["R10t-EOSDUMP-R10-FLAT-A4K"]["depends"] == ["R10t-EOSDUMP-R10-HYBRID-XZ"]
    assert not any("UNSH" in d for e in W1 if "UNSH" not in e["id"] for d in e["depends"])
    assert all("SUMMARY.json" in by[i]["preflight"] for i in ids if i.startswith("R10r-QX2"))


def test_every_specification_named_exists_and_outputs_are_new_directories_outside_standard_names():
    specs = ROOT / "experiments" / "r9" / "next" / "validation" / "specs"
    for n in T.MINIMAL + T.SUFFICIENCY + T.EXTENDED + T.PLAIN:
        assert (specs / f"{n}.json").is_file(), n
        assert json.load(open(specs / f"{n}.json", encoding="utf-8"))["select"]["segments"] in (["zˤ"], ["z"], [])
    for e in ALL:
        if e["id"].startswith("R10t-IV-"):
            assert e["result_file"].endswith("/iv_panel.json") and "test ! -e" in e["preflight"] and "gap_cycle_20261211/runs/IV/" in e["result_file"]
    plain = [e for e in W1 if e["id"].startswith("R10t-IV-ZT-")]
    assert len(plain) == len(T.PLAIN) + len(T.SUFFICIENCY) and all("kab_ztwin.jsonl" in e["command"] for e in plain)     # injections are read on the plain-z panel


def test_held_out_arms_exclude_their_segments_from_the_rows_and_from_the_margin():
    cmd = {e["id"]: e["command"] for e in ALL}
    xj = cmd["R10n-XJH-R10-HYBRID-XJ-TRAIN"]
    assert "--exclude-donor-segments zˤ,ðˤ" in xj and "zˤ:z" not in xj and "ðˤ:ð" not in xj
    xq = cmd["R10n-XQH-R10-HYBRID-XQ-TRAIN"]
    assert "--exclude-donor-segments q " in xq and "q:k" not in xq
    seen, held = cmd["R10n-UNSH-R10-UNSH-A4K-TRAIN"], cmd["R10n-UNSH-R10-UNSH-XZ-TRAIN"]
    assert "W2-HYBRID-UNSH" in seen and "W2-HYBRID-UNSH" in held and "--exclude-donor-segments zˤ" in held and "--exclude-donor-segments" not in seen


def test_peer_fetches_come_after_the_core_gpu_work_of_the_lane():
    ids = [e["id"] for e in W1]
    first_fetch = min(i for i, x in enumerate(ids) if x.startswith("R10t-FETCH-"))
    core = [x for x in ids if x.startswith("R10t-EOSDUMP-")] + ["R10t-IV-ZX-" + x.upper().replace("_", "-") for x in T.MINIMAL] + ["R10t-IV-ZT-" + x.upper().replace("_", "-") for x in T.SUFFICIENCY]
    assert all(ids.index(x) < first_fetch for x in core)


def test_the_lane_is_one_order_and_later_cells_wait_for_necessity_and_sufficiency():
    by = {e["id"]: e for e in W1}
    core = "R10t-IV-ZT-" + T.SUFFICIENCY[-1].upper().replace("_", "-")
    first_later = "R10t-IV-ZX-" + T.EXTENDED[0].upper().replace("_", "-")
    assert by[first_later]["depends"] == [core] and by[first_later]["allow_dependency_status"] == ["PASS"]
    peers = [e for e in W1 if e["id"].startswith(("R10r-QX2", "R10t-FETCH", "R10r-XZ2-HYBRID"))]
    assert all(b["depends"] == [a["id"]] for a, b in zip(peers, peers[1:]))            # a serial chain, no fan-out
    assert all("SUMMARY.json" in by[i]["preflight"] for i in by if "UNSH" in i and i.endswith(("-TRAIN", "-GATE")))


def test_worker_2_trains_the_hybrid_arms_from_its_own_verified_copy_of_the_parent():
    """The hybrid parent was trained on worker 1; the first generated entries pointed worker 2 at a path that only
    exists there (found at the reconnection of 2026-12-11, before anything was queued)."""
    trains = [e for e in W2 if e["id"].endswith("-TRAIN")]
    assert len(trains) == 2
    for e in trains:
        assert "/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt " in e["command"] and "/runs/W2-HYBRID/train/" not in e["command"], e["id"]

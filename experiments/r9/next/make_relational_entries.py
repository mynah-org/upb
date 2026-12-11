#!/usr/bin/env python3
"""Queue entries of the relational shuffled parent on worker 2 (written 2026-12-11 evening; nothing is added to a
queue by this file). The parent is trained as the matched parents were (run_parent_map.sh), with the declared map
`map_relational_free.json` of the CPU preparation: every segment's CORE is another segment's, modifiers and tones
are carried with the segment, so "plain + modifier" relations survive while true phonetic content does not.

  R10u-RELP-CANARY   20 steps through the launcher (never a parent): the launcher, the map inside the checkpoint,
                     the configuration against the matched shuffled parent's. HELD.
  R10u-RELP-TRAIN    the parent (8,000 steps, about 2.2 GPU-hours). HELD; released by hand only after the canary's
                     directory and the necessity table have been read.
Both go through the budget guard at the authorised ceiling and write only under the gap-cycle staging.
Acquisition arms on this parent are NOT generated here: they are a ledger stage of their own.
usage: make_relational_entries.py OUT.json"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("day", HERE.parent / "night" / "make_day_entries.py")
day = importlib.util.module_from_spec(spec); spec.loader.exec_module(day)
R9, QDIR, n1 = day.R9, day.QDIR, day.n1
G = "/home/gabriele/fable-upb-staging/gap_cycle_20261211"
MAP = f"{G}/runs/PREP_FROM_W1/map_relational_free.json"
OWNER = "OWNER: prepared entry, release by hand after the canary and the necessity table have been read"
H = ("Relational shuffled parent (2026-12-11 evening): corrected control of the held-out result. The shuffled arm of the campaign left every emphatic "
     "with its true vector (ledger NDR-01); this parent uses a declared map that deranges every core and keeps modifier relations. ")


STATUSES = ["COMPLETE", "STOPPED_EARLY", "STARTED", "FAILED", "TRAINER_CRASHED", "TRAINER_FAILED", "FAILED_MAP_NOT_USED", "FAILED_NO_TRAINER_RESULT", "FAILED_UNEXPECTED_STATUS",
            "FAILED_NO_CHECKPOINT", "FAILED_CHECKPOINT_READ", "FAILED_MAP_NOT_IN_CHECKPOINT"]        # every status train_parent_map.py can write


def entries():
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    out = []
    for name, est, extra, passes, timeout, what in (
            ("CANARY", 0.1, " --stop-at 20", ["STOPPED_EARLY"], 1800, "Canary: 20 steps, never a parent; first execution of the launcher."),
            ("TRAIN", 2.4, "", ["COMPLETE"], 14400, "The parent: 64,000 row exposures, the matched parents' recipe, seed and schedule.")):
        run = "W2-REL1" + ("-CANARY" if name == "CANARY" else "")
        o = f"{G}/runs/PARENT/{run}"
        out.append({"id": f"R10u-RELP-{name}", "status": "HELD", "held_reason": OWNER, "depends": [] if name == "CANARY" else ["R10u-RELP-CANARY"], "allow_dependency_status": ["PASS"],
                    "pass_statuses": passes, "fail_statuses": [x for x in STATUSES if x not in passes],
                    "timeout_s": timeout, "result_file": f"{o}/train/PARENT_MAP.json",
                    "preflight": f"set -e; test -s {MAP}; test -s {MAP}.report.json; test ! -e {o}; test -s {G}/experiments/r9/next/run_parent_map.sh",
                    "command": day.guard(L, f"RELP-{name}", est) + f"bash {G}/experiments/r9/next/run_parent_map.sh {run} {MAP} 64000{extra}", "hypothesis": H + what})
    return out


if __name__ == "__main__":
    json.dump(entries(), open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
    print(len(entries()), "entries (all HELD)")

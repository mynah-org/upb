#!/usr/bin/env python3
"""Reduce the disk footprint of trainings that have NOT started: keep only the final checkpoint (`--save-every` reduced
to its last step) and no step-0 checkpoint (`--no-initial-save`). Worker lock convention; only HELD / PENDING entries
whose command is a `run_acq3_train.sh` call; the previous command is kept in `command_history` with the reason; a copy
of the queue file is written beside it first. Nothing about the training itself changes: the checkpoints removed are
recovery points (an interrupted run then starts again instead of continuing), and a run with and without the initial
save was compared bit for bit (ledger NA-D07, power-cut scenario ZERO). Evaluations read the final checkpoint.
Written 2026-12-10 when the free space of worker 1 was found insufficient for the queued night (13 GB per arm with
three checkpoints; the launcher refuses to start below its 125 GB reserve). Nothing is deleted.
usage: qsave_final_only.py QUEUE.json REASON [--dry-run]     (every eligible entry; prints what it changed)"""
import fcntl
import json
import os
import re
import shutil
import sys
import time


def rewrite(command: str) -> str | None:
    """The command with only the final checkpoint, or None when it is not an eligible training command / already minimal."""
    if "run_acq3_train.sh" not in command:
        return None
    m = re.search(r"--save-every (\d+(?:,\d+)*)(?=\s|$)", command)
    s = re.search(r"--steps (\d+)(?=\s|$)", command)
    if not m or not s:
        return None
    steps = m.group(1).split(",")
    if steps[-1] != s.group(1):
        return None                                             # the last checkpoint must be the last step: anything else is not understood, not touched
    new = command[:m.start()] + f"--save-every {steps[-1]}" + command[m.end():]
    if "--no-initial-save" not in new:
        new += " --no-initial-save"
    return None if new == command else new


def main(argv: list[str]) -> int:
    path, reason, dry = os.path.realpath(argv[0]), argv[1], "--dry-run" in argv[2:]
    with open(path + ".lock", "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        q = json.load(open(path))
        changed = []
        for e in q:
            if not isinstance(e, dict) or e.get("status") not in ("HELD", "PENDING") or not isinstance(e.get("command"), str):
                continue
            new = rewrite(e["command"])
            if new is None:
                continue
            changed.append(e["id"])
            if not dry:
                e.setdefault("command_history", []).append({"command": e["command"], "reason": reason})
                e["command"] = new
        if changed and not dry:
            shutil.copy2(path, f"{path}.before_qsave_final_only_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
            tmp = path + ".qsave.tmp"
            with open(tmp, "w") as f:
                f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n"); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, path)
    print(("would change" if dry else "changed"), len(changed), changed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

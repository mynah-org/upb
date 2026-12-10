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
    if command.count("run_acq3_train.sh") != 1 or command.count("--save-every") != 1 or command.count("--steps") != 1:
        return None                                             # two trainings in one command, or an `=` form: not understood, not touched
    m = re.search(r"--save-every (\d+(?:,\d+)*)(?=\s|$)", command)
    s = re.search(r"--steps (\d+)(?=\s|$)", command)
    if not m or not s or min(m.start(), s.start()) < command.index("run_acq3_train.sh"):
        return None                                             # the options must be the training's own
    steps = m.group(1).split(",")
    if steps[-1] != s.group(1):
        return None                                             # the last checkpoint must be the last step: anything else is not understood, not touched
    # the flag goes beside the option it belongs with, never at the end of the command: a command that continues
    # after the training (`&& ...`, `| tee ...`) would hand it to the last program (review of 2026-12-10, finding 3)
    flag = "" if "--no-initial-save" in command else " --no-initial-save"
    new = command[:m.start()] + f"--save-every {steps[-1]}{flag}" + command[m.end():]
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
            dfd = os.open(os.path.dirname(path), os.O_RDONLY)
            try:
                os.fsync(dfd)
            except OSError:
                pass
            finally:
                os.close(dfd)
    print(("would change" if dry else "changed"), len(changed), changed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

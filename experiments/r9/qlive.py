#!/usr/bin/env python3
"""Is a job of a queue lane still alive although its worker is not? (operations review LO-07: a child process that
outlived its worker must never be duplicated.) Two independent signs, either one is enough:
  - the lane's job lock (<runtime>/job.lock, safeguards v3): the job's processes inherit its descriptor, the kernel
    keeps the flock while any of them lives;
  - the process group / session of the last child the worker reported in <runtime>/heartbeat.json (every worker
    version starts the job in its own session, so group id = session id = that pid) still has a member in /proc.
A reused pid can only make this answer "alive" (refusal), never "dead".
usage (diagnostic): qlive.py RUNTIME_DIR   -> prints the reasons, exit 1 if alive, 0 if not"""
import fcntl
import json
import os
import sys


def group_members(pgid: int, proc: str = "/proc") -> list[int]:
    """Pids whose process group or session is `pgid` (from /proc when there is one), else [pgid] when the group
    still answers a null signal (portable), else []."""
    out = []
    try:
        names = os.listdir(proc)
    except OSError:
        names = []
    for name in names:
        if not name.isdigit():
            continue
        try:
            stat = open(f"{proc}/{name}/stat").read()
            fields = stat[stat.rindex(")") + 2:].split()          # state ppid pgrp session ...
            if int(fields[2]) == pgid or int(fields[3]) == pgid:
                out.append(int(name))
        except (OSError, ValueError, IndexError):
            continue
    if not out:
        try:
            os.killpg(pgid, 0)
            out.append(pgid)
        except PermissionError:
            out.append(pgid)                                    # it exists and is not ours: alive
        except (ProcessLookupError, OSError):
            pass
    return out


def alive_reasons(runtime: str, proc: str = "/proc") -> list[str]:
    reasons = []
    lock = os.path.join(runtime, "job.lock")
    if os.path.exists(lock):
        with open(lock, "a+") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                reasons.append(f"job lock {lock} is held by a living process")
    try:
        hb = json.load(open(os.path.join(runtime, "heartbeat.json")))
        pid = hb.get("child_pid")
        if isinstance(pid, int) and pid > 1:
            members = group_members(pid, proc)
            if members:
                reasons.append(f"process group {pid} of entry {hb.get('entry')} has living members {members[:8]}")
    except (OSError, ValueError):
        pass
    return reasons


def runtime_of(queue_path: str) -> str:
    """Default runtime directory of a campaign lane's queue file (start_worker.sh layout)."""
    name = os.path.basename(queue_path)
    lane = name[len("campaign_20261209_"):-len(".json")] if name.startswith("campaign_20261209_") and name.endswith(".json") else name
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(queue_path))))), "worker-runtime", lane)


if __name__ == "__main__":
    r = alive_reasons(sys.argv[1])
    print("\n".join(r) or "no living job")
    raise SystemExit(1 if r else 0)

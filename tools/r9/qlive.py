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
    recs = _job_records(runtime)
    lane = next((r["lane"] for r in recs if isinstance(r.get("lane"), str)), os.path.basename(os.path.normpath(runtime)))   # the worker's own name for the lane
    scopes = lane_scopes(lane, supervised=any(r.get("job_scope") == "systemd" for r in recs))
    if scopes:
        reasons.append(f"control groups of this lane still hold processes: {scopes[:4]}")
    for hb in _job_records(runtime):
        pid = hb.get("child_pid")
        if isinstance(pid, int) and pid > 1:
            members = group_members(pid, proc)
            if members and not any(str(pid) in r for r in reasons):
                reasons.append(f"process group {pid} of entry {hb.get('entry')} has living members {members[:8]}")
    return reasons


def lane_token(lane: str) -> str:
    import hashlib
    return hashlib.sha256(lane.encode()).hexdigest()[:12]          # the worker's own formula (scripts/queue_worker.py lane_token)


def lane_scopes(lane: str, supervised: bool = False) -> list[str]:
    """Active systemd user scopes of the lane's jobs (safeguards v3 with --job-scope systemd). When the lane's worker
    recorded that it supervises by scopes (`supervised`) and the manager cannot be asked, the answer is UNKNOWN and is
    returned as a living sign (fail closed: second review round 2). Without that record, [] (the other signs decide)."""
    import subprocess
    env = dict(os.environ); env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        r = subprocess.run(["systemctl", "--user", "list-units", "--type=scope", "--all", "--no-legend", "--plain", f"upb*-{lane_token(lane)}-*.scope"], capture_output=True, text=True, timeout=15, env=env)
        if r.returncode != 0:
            raise OSError(r.stderr.strip()[:120])
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"UNKNOWN: the user manager did not answer ({type(exc).__name__}: {exc})"] if supervised else []
    return [f.split()[0] for f in r.stdout.splitlines() if len(f.split()) >= 3 and f.split()[2] in ("active", "activating", "deactivating")]


def boot_time(proc: str = "/proc") -> float | None:
    try:
        for line in open(f"{proc}/stat"):
            if line.startswith("btime "):
                return float(line.split()[1])
    except OSError:
        pass
    return None


def death_evidence(runtime: str, entry: dict, proc: str = "/proc") -> str | None:
    """Positive evidence that the job of a RUNNING entry is dead (second infrastructure review: an absent heartbeat
    is not evidence). Either the machine booted after the entry started (nothing survives a boot), or the heartbeat
    names THIS entry with a child whose process group has no member left. None = no evidence: do not recover."""
    import datetime as dt
    bt, started = boot_time(proc), entry.get("started_at")
    if bt and started:
        try:
            if dt.datetime.fromisoformat(started).timestamp() < bt:
                return "the machine booted after the entry started"
        except ValueError:
            pass
    recs = _job_records(runtime)
    supervised = any(r.get("job_scope") == "systemd" for r in recs)
    for hb in recs:
        pid = hb.get("child_pid")
        if hb.get("entry") == entry.get("id") and isinstance(pid, int) and pid > 1:
            if group_members(pid, proc):
                return None
            if supervised:                                      # the recorded pid is the scope's client: the control group decides
                lane = next((r["lane"] for r in recs if isinstance(r.get("lane"), str)), os.path.basename(os.path.normpath(runtime)))   # as alive_reasons: never the empty lane, whose pattern matches nothing
                if lane_scopes(lane, supervised=True):
                    return None
                return f"process group {pid} and every control group of the lane are empty"
            return f"process group {pid} of this entry has no member left"
    return None


def _job_records(runtime: str) -> list[dict]:
    """The last job the lane's worker started: last_job.json (safeguards v3, survives a worker restart), then the
    heartbeat (every version; a restarted worker overwrites it)."""
    out = []
    for name in ("last_job.json", "heartbeat.json"):
        try:
            rec = json.load(open(os.path.join(runtime, name)))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict):                               # a file holding anything else describes nothing
            out.append(rec)
    return out


def runtime_of(queue_path: str) -> str:
    """Default runtime directory of a campaign lane's queue file (start_worker.sh layout)."""
    name = os.path.basename(queue_path)
    lane = name[len("campaign_20261209_"):-len(".json")] if name.startswith("campaign_20261209_") and name.endswith(".json") else name
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(queue_path))))), "worker-runtime", lane)


if __name__ == "__main__":
    r = alive_reasons(sys.argv[1])
    print("\n".join(r) or "no living job")
    raise SystemExit(1 if r else 0)

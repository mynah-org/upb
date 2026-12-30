#!/usr/bin/env python3
"""Append entries to a queue under the worker's lock convention (exclusive flock on <queue>.lock, atomic replace).
Refuses duplicate ids. usage: qadd.py QUEUE.json < entries.json

After a successful append, qadd wakes the lane keeper (standalone/keeper_cron.sh)
immediately when the queue has the standalone runtime layout
(<base>/queues/<name>.json with <base>/worker/<name>/ present): without the wake,
newly queued work waits up to one 10-minute cron round when no worker is alive
(observed 2026-12-30: worker expired 13:20Z on an empty queue, entries queued
13:52Z, first possible keeper start 14:00Z). The wake only RUNS the keeper; every
keeper guard (locks, stop file, admission, start budget, disk) still decides, so
a wake can never start a second worker or bypass a gate. Wake failure never fails
the already-committed append. Set UPB_QADD_NO_WAKE=1 to disable.
"""
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path


def wake_keeper(queue_path, env=None):
    """Spawn the lane keeper detached iff the standalone layout matches.

    Returns a short status string; never raises.
    """
    env = os.environ if env is None else env
    if env.get("UPB_QADD_NO_WAKE"):
        return "skipped (UPB_QADD_NO_WAKE=1)"
    q = Path(queue_path)
    if q.suffix != ".json" or q.parent.name != "queues":
        return f"skipped (queue not under a queues/ dir: {q})"
    name = q.stem
    runtime = q.parent.parent / "worker" / name
    if not runtime.is_dir():
        return f"skipped (no keeper runtime for lane {name!r}: {runtime})"
    repo = Path(__file__).resolve().parents[2]
    cron = repo / "standalone" / "keeper_cron.sh"
    if not cron.is_file():
        return f"skipped (no keeper_cron.sh at {cron})"
    try:
        log = open(runtime / "keeper_cron.log", "ab")
        proc = subprocess.Popen(
            ["/bin/bash", str(cron), name],
            stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            start_new_session=True, cwd=str(repo))
    except Exception as e:  # append already committed; wake is best-effort
        return f"FAILED to spawn keeper ({type(e).__name__}: {e}); cron round will retry"
    return f"keeper wake spawned pid={proc.pid} lane={name}"


def main():
    path = sys.argv[1]
    path = os.path.realpath(path)          # one lock file per queue, whatever spelling of the path is given (the worker resolves it too)
    new = json.load(sys.stdin)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "standalone"))
    from cmdrender import validate_command          # noqa: E402  (worker .format pass: refuse doomed entries at queue-add time)
    def _validate_strings(value, where, problems):
        if isinstance(value, str):
            problems += [f"{where}: {p}" for p in validate_command(value)]
        elif isinstance(value, list):
            for _i, _v in enumerate(value):
                _validate_strings(_v, f"{where}[{_i}]", problems)
        elif isinstance(value, dict):
            for _k, _v in value.items():
                _validate_strings(_v, f"{where}.{_k}", problems)


    for _e in new:
        if isinstance(_e, dict):
            _problems = []
            if not isinstance(_e.get("command"), str) or not _e.get("command"):
                _problems.append("command: missing or not a non-empty string")
            for _field in ("command", "result_file", "preflight", "source_identity"):
                _v = _e.get(_field)
                if _v is not None and not isinstance(_v, str):
                    _problems.append(f"{_field}: not a string ({type(_v).__name__})")
            if _e.get("env") is not None:
                if not isinstance(_e["env"], dict) or not all(isinstance(_k, str) and isinstance(_v, str) for _k, _v in _e["env"].items()):
                    _problems.append("env: must be dict[str, str]")
            for _field in ("command", "result_file", "preflight", "source_identity", "env", "expect"):
                if _field in _e and _e[_field] is not None:
                    _validate_strings(_e[_field], _field, _problems)
            if _problems:
                sys.exit(f"entry {_e.get('id')!r} would die at worker dispatch: {'; '.join(_problems)}")
    with open(path + ".lock", "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        q = json.load(open(path))
        have = {x["id"] for x in q if isinstance(x, dict) and isinstance(x.get("id"), str)}        # malformed items carry no usable id
        bad = [e for e in new if not isinstance(e, dict) or not isinstance(e.get("id"), str) or not isinstance(e.get("status"), str)]
        if bad:
            sys.exit(f"{len(bad)} new entries are malformed (an object with a string id and a status is required): nothing added")
        dup = [e["id"] for e in new if e["id"] in have]
        if dup:
            sys.exit(f"duplicate ids {dup}")
        known = have | {e["id"] for e in new}
        missing = sorted({d for e in new for d in e.get("depends", []) if d not in known})
        if missing:
            sys.exit(f"unknown dependencies {missing}")
        tmp = path + ".qadd.tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps(q + new, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, path)
        print("added", [e["id"] for e in new], "queue length", len(q) + len(new))
    print(wake_keeper(path))


if __name__ == "__main__":
    main()

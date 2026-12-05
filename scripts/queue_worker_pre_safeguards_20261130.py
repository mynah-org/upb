#!/usr/bin/env python3
"""Persistent dependency-aware UPB experiment worker.

This worker is intentionally self-contained so it can survive the coordinator
session. Each DGX owns one queue and runtime registry; all commands are trusted
research commands from the canonical branch. It never mutates model parents or
release branches.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


TERMINAL = {"PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE_HISTORY"}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def load_queue(path):
    with open(path) as f:
        return json.load(f)


def save_queue(path, queue):
    atomic_write(path, queue)


def append_jsonl(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def interpolate(value, ctx):
    if isinstance(value, str):
        return value.format(**ctx)
    if isinstance(value, dict):
        return {k: interpolate(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate(v, ctx) for v in value]
    return value


def result_status(entry, result, returncode):
    if returncode != 0:
        return "FAILED"
    if not isinstance(result, dict):
        return "INCONCLUSIVE"
    raw = str(result.get("promotion_status", result.get("status", ""))).upper()
    if raw in {str(x).upper() for x in entry.get("pass_statuses", [])}:
        return "PASS"
    if raw in {str(x).upper() for x in entry.get("fail_statuses", [])}:
        return "FAIL"
    return "INCONCLUSIVE"


def read_result(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"status": "INVALID_RESULT", "error": f"{type(exc).__name__}: {exc}"}


def gpu_snapshot():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True, stderr=subprocess.STDOUT, timeout=5)
        return out.strip().splitlines()
    except Exception as exc:
        return [f"unavailable:{type(exc).__name__}:{exc}"]


def run_entry(entry, args, queue):
    run_id = f"{entry['id']}-{dt.datetime.now().strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = args.runtime / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    pocket_root = os.environ.get("UPB_POCKET_ROOT", str(args.root.parent / "upb-pocket-tts"))
    training_root = os.environ.get("UPB_TRAINING_ROOT", str(args.root.parent / "runtime" / "training"))
    ctx = {"root": str(args.root), "evac": str(args.root.parent), "coord": str(args.coord), "runtime": str(args.runtime), "run_dir": str(run_dir), "python": args.python, "pocket": pocket_root, "training": training_root, "metadata": str(args.root / "datasets/doreco_beja_quantity/metadata_fullphones.jsonl"), "host": socket.gethostname()}
    command = interpolate(entry["command"], ctx)
    env = os.environ.copy()
    env.update({k: interpolate(v, ctx) for k, v in entry.get("env", {}).items()})
    env.update({"UPB_QUEUE_EXPERIMENT": entry["id"], "UPB_RUN_DIR": str(run_dir), "UPB_CANONICAL_COMMIT": args.commit})
    log = run_dir / "process.log"
    provenance = {"id": entry["id"], "worker": args.worker, "run_id": run_id, "started_at": now(), "host": socket.gethostname(), "canonical_commit": args.commit, "command": command, "env_keys": sorted(entry.get("env", {})), "timeout_s": entry.get("timeout_s", 1800), "gpu_before": gpu_snapshot()}
    atomic_write(run_dir / "provenance.json", provenance)
    with open(log, "w") as output:
        output.write(json.dumps(provenance, indent=2) + "\n\n$ " + command + "\n\n")
        output.flush()
        proc = subprocess.Popen(["bash", "-lc", command], cwd=str(args.coord), env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + float(entry.get("timeout_s", 1800))
        limit_mb = entry.get("max_gpu_memory_mb")
        while proc.poll() is None and time.monotonic() < deadline:
            if limit_mb:
                snap = "\n".join(gpu_snapshot())
                nums = []
                for line in snap.splitlines():
                    try: nums.append(int(line.split(",")[1].strip().split()[0]))
                    except Exception: pass
                if nums and max(nums) > int(limit_mb):
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=15)
                    output.write(f"\nRESOURCE_LIMIT gpu_memory_mb={max(nums)} limit={limit_mb}\n")
                    break
            time.sleep(2)
        timed_out = proc.poll() is None
        if timed_out:
            os.killpg(proc.pid, signal.SIGTERM)
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        returncode = proc.returncode if proc.returncode is not None else -signal.SIGTERM
    result_path = Path(interpolate(entry.get("result_file", "{run_dir}/results.json"), ctx))
    result = read_result(result_path)
    status = "FAILED" if timed_out else result_status(entry, result, returncode)
    if timed_out:
        status = "FAILED"
    provenance.update({"finished_at": now(), "returncode": returncode, "timed_out": timed_out, "status": status, "result_file": str(result_path), "result_sha256": sha256(result_path) if result_path.exists() else None, "gpu_after": gpu_snapshot()})
    atomic_write(run_dir / "provenance.json", provenance)
    return status, run_id, result, provenance


def choose(queue):
    statuses = {x["id"]: x.get("status", "PENDING") for x in queue}
    for entry in queue:
        if entry.get("status") != "PENDING":
            continue
        deps = entry.get("depends", [])
        if all(statuses.get(d) in set(entry.get("allow_dependency_status", ["PASS", "FAIL", "INCONCLUSIVE", "COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE", "COMPLETE_HISTORY"])) for d in deps):
            return entry
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--coord", type=Path, required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--poll-s", type=float, default=10)
    ap.add_argument("--max-runtime-s", type=float, default=43200)
    args = ap.parse_args()
    args.runtime.mkdir(parents=True, exist_ok=True)
    ledger = args.runtime / "runtime_registry.jsonl"
    started = time.monotonic()
    (args.runtime / "heartbeat").write_text(now() + "\n")
    while time.monotonic() - started < args.max_runtime_s:
        queue = load_queue(args.queue)
        atomic_write(args.runtime / "queue.json", queue)
        (args.runtime / "heartbeat").write_text(now() + "\n")
        entry = choose(queue)
        if entry is None:
            time.sleep(args.poll_s)
            continue
        entry["status"] = "RUNNING"; entry["started_at"] = now(); entry["worker_host"] = socket.gethostname()
        save_queue(args.queue, queue)
        status, run_id, result, provenance = run_entry(entry, args, queue)
        queue = load_queue(args.queue)
        current = next(x for x in queue if x["id"] == entry["id"])
        current.update({"status": status, "run_id": run_id, "finished_at": provenance["finished_at"], "result_sha256": provenance["result_sha256"], "returncode": provenance["returncode"]})
        save_queue(args.queue, queue)
        atomic_write(args.runtime / "queue.json", queue)
        append_jsonl(ledger, {"experiment": entry["id"], "status": status, "run_id": run_id, "result": result, "provenance": provenance})
        time.sleep(1)


if __name__ == "__main__":
    main()

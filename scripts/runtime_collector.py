#!/usr/bin/env python3
"""Continuously collect queue/runtime ledgers from both DGX workers.

DGX1 owns the collector so the queue workers remain independent.  The peer
copy is best-effort: a transient SSH failure is recorded in the heartbeat and
does not stop either experiment worker.
"""
import argparse
import datetime as dt
import json
import shutil
import subprocess
import time
from pathlib import Path


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.copy2(src, dst)
        return True
    return False


def merge_ledgers(paths, out):
    rows = {}
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = row.get("run_id") or f"{row.get('experiment')}:{row.get('status')}:{row.get('provenance', {}).get('finished_at')}"
            rows[key] = row
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in sorted(rows)))
    tmp.replace(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-runtime", type=Path, required=True)
    ap.add_argument("--peer", required=True)
    ap.add_argument("--peer-runtime", required=True)
    ap.add_argument("--shared-dir", type=Path, required=True)
    ap.add_argument("--interval-s", type=float, default=15)
    args = ap.parse_args()
    args.shared_dir.mkdir(parents=True, exist_ok=True)
    peer_copy = args.shared_dir / "peer-runtime"
    heartbeat = args.shared_dir / "collector-heartbeat"
    while True:
        local_registry = args.local_runtime / "runtime_registry.jsonl"
        local_queue = args.local_runtime / "queue.json"
        copy_file(local_registry, args.shared_dir / "dgx1-runtime_registry.jsonl")
        copy_file(local_queue, args.shared_dir / "dgx1-queue.json")
        peer_error = None
        try:
            peer_copy.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                "rsync", "-az", "--timeout=10", f"{args.peer}:{args.peer_runtime}/",
                str(peer_copy) + "/",
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except Exception as exc:
            peer_error = f"{type(exc).__name__}: {exc}"
        merge_ledgers([
            args.shared_dir / "dgx1-runtime_registry.jsonl",
            peer_copy / "runtime_registry.jsonl",
        ], args.shared_dir / "shared_registry.jsonl")
        heartbeat.write_text(json.dumps({
            "updated_at": now(),
            "peer": args.peer,
            "peer_error": peer_error,
            "shared_registry": str(args.shared_dir / "shared_registry.jsonl"),
        }, indent=2) + "\n")
        time.sleep(args.interval_s)


if __name__ == "__main__":
    main()

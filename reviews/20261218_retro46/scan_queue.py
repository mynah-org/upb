#!/usr/bin/env python3
"""Extract per-train-entry UPB_REPLAY_MANIFEST intent from a worker queue JSON.

Usage: cpu.sh scan_queue.py WORKER_LABEL QUEUE_PATH
Read-only. Prints TSV: worker, entry_id, status, arm, intended_replay_manifest, replay_languages_flag
Only entries whose command contains 'run.sh train' are printed.
"""
import json
import re
import sys

worker, qpath = sys.argv[1], sys.argv[2]
with open(qpath, encoding="utf-8") as f:
    q = json.load(f)
entries = q.get("entries", q) if isinstance(q, dict) else q
print("worker\tentry_id\tstatus\trecorded_at\tarm\tintended_replay\tentry_file")
n = 0
for e in entries:
    cmd = e.get("command", "") or ""
    if "run.sh train" not in cmd:
        continue
    n += 1
    m = re.search(r"UPB_REPLAY_MANIFEST=(\S+)", cmd)
    intended = m.group(1) if m else "<absent-default>"
    am = re.search(r"run\.sh train\s+\S+\s+(\S+)", cmd)
    arm = am.group(1) if am else "<unparsed>"
    rl = re.search(r"--replay-languages\s+(\S+)", cmd)
    rlf = rl.group(1) if rl else "<absent>"
    print("\t".join([
        worker,
        str(e.get("id", "")),
        str(e.get("status", "")),
        str(e.get("recorded_at") or e.get("finished_at") or e.get("started_at") or ""),
        arm,
        intended,
        str(e.get("entry_file") or e.get("source") or ""),
    ]) + f"\treplay_flag={rlf}")
print(f"# train entries: {n}", file=sys.stderr)

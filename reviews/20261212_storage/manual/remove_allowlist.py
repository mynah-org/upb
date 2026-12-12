#!/usr/bin/env python3
"""Remove the individual files of an allowlist (build_allowlist.py), one by one, on an idle machine.

usage: remove_allowlist.py ALLOWLIST.tsv QUEUES_DIR REMOVAL_MANIFEST.jsonl [--execute]

Refuses to start if any queue entry is RUNNING or a compute process is on the GPU. For each line: the file must still
be the ordinary single-name file of the allowlist (device, inode, size, modification time), open in no process; its
sha256 is computed and written with path and sizes to the removal manifest (synced to disk) BEFORE it is unlinked. A
file that fails a check is recorded as skipped and the others proceed. No directory, pattern or link is ever removed."""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time


def open_inodes():
    out = set()
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    try:
                        st = os.stat(f"/proc/{pid}/fd/{fd}"); out.add((st.st_dev, st.st_ino))
                    except OSError:
                        pass
            except OSError:
                pass
    return out


def main(a):
    execute = "--execute" in a
    a = [x for x in a if x != "--execute"]
    allow, qdir, out = a
    running = [e.get("id") for q in glob.glob(os.path.join(qdir, "*.json")) for e in json.load(open(q)) if isinstance(e, dict) and e.get("status") == "RUNNING"]
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()
    if running or gpu:
        raise SystemExit(f"not idle: running entries {running}, GPU processes {gpu}")
    rows = [l.rstrip("\n").split("\t") for l in open(allow) if l.strip()]
    free0 = os.statvfs(os.path.expanduser("~")); free0 = free0.f_bavail * free0.f_frsize
    if not execute:
        print(json.dumps({"dry_run": True, "files": len(rows), "allocated_gib": round(sum(int(r[4]) for r in rows) / 2**30, 2), "free_gib": round(free0 / 2**30, 1)})); return
    jf = open(out, "x")

    def log(rec):
        jf.write(json.dumps(rec) + "\n"); jf.flush(); os.fsync(jf.fileno())
    log({"event": "start", "allowlist": os.path.abspath(allow), "allowlist_sha256": hashlib.sha256(open(allow, "rb").read()).hexdigest(), "files": len(rows), "free_bytes": free0, "host": os.uname().nodename, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    n = freed = 0
    for group, reason, p, size, alloc, dev, ino, mt in rows:
        try:
            st = os.lstat(p)
            want = (int(dev), int(ino), int(size), int(mt), 1)
            if not os.path.isfile(p) or os.path.islink(p) or os.path.realpath(p) != os.path.normpath(p) or (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_nlink) != want:
                log({"event": "skipped", "path": p, "why": "not the file of the allowlist any more"}); continue
            if (st.st_dev, st.st_ino) in open_inodes():
                log({"event": "skipped", "path": p, "why": "open in a process"}); continue
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            st2 = os.lstat(p)
            if (st2.st_dev, st2.st_ino, st2.st_size, st2.st_mtime_ns, st2.st_nlink) != want:
                log({"event": "skipped", "path": p, "why": "changed while it was hashed"}); continue
            log({"event": "removing", "group": group, "reason": reason, "path": p, "bytes": st.st_size, "allocated": st.st_blocks * 512, "sha256": h.hexdigest()})
            os.unlink(p)
            n += 1; freed += st.st_blocks * 512
        except OSError as exc:
            log({"event": "error", "path": p, "error": f"{type(exc).__name__}: {exc}"})
    os.sync()
    free1 = os.statvfs(os.path.expanduser("~")); free1 = free1.f_bavail * free1.f_frsize
    end = {"event": "end", "removed": n, "allocated_removed_bytes": freed, "free_bytes": free1, "free_gained_bytes": free1 - free0, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    log(end); print(json.dumps(end))


if __name__ == "__main__":
    main(sys.argv[1:])

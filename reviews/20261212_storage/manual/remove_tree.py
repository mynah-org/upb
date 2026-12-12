#!/usr/bin/env python3
"""Remove ONE verified rebuildable directory (a download cache, a virtual environment), file by file, with a record.

usage: remove_tree.py TARGET_DIR MANIFEST.jsonl WHY [--execute]

Refuses: a target that is a link, is not under the home directory, is the home directory or one level under it,
holds a mount point, or has a file open in any process. Every file and link is written to the manifest (path, size,
allocated bytes, link target) BEFORE it is removed; directories are removed only when empty, bottom-up. Nothing
outside TARGET_DIR is touched: links are removed as links, never followed."""
import json
import os
import sys
import time


def main(a):
    execute = "--execute" in a
    a = [x for x in a if x != "--execute"]
    target, out, why = os.path.abspath(a[0]), a[1], a[2]
    home = os.path.expanduser("~")
    if os.path.islink(target) or not os.path.isdir(target) or os.path.realpath(target) != target or not target.startswith(home + os.sep) or target.count(os.sep) < home.count(os.sep) + 2:
        raise SystemExit("refused: the target must be a real directory at least two levels under the home directory")
    dev = os.lstat(target).st_dev
    rows, dirs_all, inodes = [], [], set()
    for d, dirs, files in os.walk(target, topdown=True, followlinks=False):
        dirs_all.append(d)
        for x in list(dirs):
            p = os.path.join(d, x)
            if os.path.islink(p):
                rows.append((p, os.lstat(p), os.readlink(p))); dirs.remove(x)
            elif os.lstat(p).st_dev != dev:
                raise SystemExit(f"refused: a mount point inside the target: {p}")
        for f in files:
            p = os.path.join(d, f); st = os.lstat(p)
            rows.append((p, st, os.readlink(p) if os.path.islink(p) else None))
            inodes.add((st.st_dev, st.st_ino))
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    try:
                        st = os.stat(f"/proc/{pid}/fd/{fd}")
                        if (st.st_dev, st.st_ino) in inodes:
                            raise SystemExit(f"refused: a file of the target is open in process {pid}")
                    except OSError:
                        pass
            except OSError:
                pass
    seen, alloc = set(), 0
    for p, st, _ in rows:
        if (st.st_dev, st.st_ino) not in seen:
            seen.add((st.st_dev, st.st_ino)); alloc += st.st_blocks * 512
    fs = os.statvfs(home); free0 = fs.f_bavail * fs.f_frsize
    if not execute:
        print(json.dumps({"dry_run": True, "target": target, "entries": len(rows), "allocated_gib": round(alloc / 2**30, 2)})); return
    with open(out, "x") as jf:
        jf.write(json.dumps({"event": "start", "target": target, "why": why, "entries": len(rows), "allocated": alloc, "free_bytes": free0, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        for p, st, link in rows:
            jf.write(json.dumps({"path": p, "bytes": st.st_size, "allocated": st.st_blocks * 512, "link": link}) + "\n")
        jf.flush(); os.fsync(jf.fileno())
        n = 0
        for p, st, link in rows:
            os.unlink(p); n += 1
        for d in sorted(dirs_all, key=len, reverse=True):
            os.rmdir(d)
        os.sync()
        fs = os.statvfs(home); free1 = fs.f_bavail * fs.f_frsize
        end = {"event": "end", "removed_entries": n, "free_bytes": free1, "free_gained_bytes": free1 - free0, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        jf.write(json.dumps(end) + "\n"); print(json.dumps(end))


if __name__ == "__main__":
    main(sys.argv[1:])

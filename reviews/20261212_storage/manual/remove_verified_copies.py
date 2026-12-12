#!/usr/bin/env python3
"""Remove from a staging COPY every file whose content is byte-identical to a live file at the mapped path.

usage: remove_verified_copies.py COPY_ROOT LIVE_ROOT MANIFEST.jsonl [--map SUB=LIVE_SUB ...] [--execute]

For each regular file under COPY_ROOT the live counterpart is LIVE_ROOT/<relative path> (or, with --map, the mapped
path). The copy is removed only if the counterpart is a different inode of equal size and equal sha256; both hashes
are written to the manifest first. A file with no identical counterpart is KEPT and listed. Directories are left."""
import hashlib
import json
import os
import sys
import time


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def main(a):
    execute = "--execute" in a
    a = [x for x in a if x != "--execute"]
    maps = [a[i + 1].split("=", 1) for i, x in enumerate(a) if x == "--map"]
    copy, live, out = os.path.abspath(a[0]), os.path.abspath(a[1]), a[2]
    fs = os.statvfs(live); free0 = fs.f_bavail * fs.f_frsize
    jf = open(out, "x") if execute else None
    n = kept = alloc = 0
    for d, dirs, files in os.walk(copy):
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
        for f in sorted(files):
            p = os.path.join(d, f)
            if os.path.islink(p):
                kept += 1; continue
            r = os.path.relpath(p, copy)
            cands = [os.path.join(live, r)] + [os.path.join(live, to, r[len(frm):].lstrip("/")) for frm, to in maps if r.startswith(frm)]
            st = os.lstat(p); same = None
            for q in cands:
                try:
                    sq = os.stat(q)
                except OSError:
                    continue
                if os.path.isfile(q) and (sq.st_dev, sq.st_ino) != (st.st_dev, st.st_ino) and sq.st_size == st.st_size and not os.path.realpath(q).startswith(copy + os.sep):
                    if execute:
                        h1, h2 = sha(p), sha(q)
                        if h1 == h2:
                            same = (q, h1)
                    else:
                        same = (q, None)
                    if same:
                        break
            if not same:
                kept += 1
                if jf:
                    jf.write(json.dumps({"kept": p, "why": "no identical live counterpart"}) + "\n")
                continue
            n += 1; alloc += st.st_blocks * 512
            if execute:
                jf.write(json.dumps({"removed": p, "identical_to": same[0], "sha256": same[1], "bytes": st.st_size, "allocated": st.st_blocks * 512}) + "\n"); jf.flush()
                if n % 500 == 0:
                    os.fsync(jf.fileno())
                os.unlink(p)
    if execute:
        os.sync(); fs = os.statvfs(live); free1 = fs.f_bavail * fs.f_frsize
        end = {"event": "end", "removed": n, "kept": kept, "allocated_removed": alloc, "free_gained_bytes": free1 - free0, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        jf.write(json.dumps(end) + "\n"); jf.close(); print(json.dumps(end))
    else:
        print(json.dumps({"dry_run": True, "same_size_counterpart": n, "kept": kept, "allocated_gib": round(alloc / 2**30, 2)}))


if __name__ == "__main__":
    main(sys.argv[1:])

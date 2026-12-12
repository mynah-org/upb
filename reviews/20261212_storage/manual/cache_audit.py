#!/usr/bin/env python3
"""Read-only audit of Hugging Face hub caches under the home directory.

usage: cache_audit.py OUT.json [--verify PATH_PREFIX ...]

Finds every `models--*` / `datasets--*` directory, and for each: repository id, revisions present (snapshots/*),
allocated size (each inode once), newest access and modification time, whether any snapshot entry is a regular file
instead of a link to a blob (a local modification or a copy), incomplete downloads. With --verify, for caches under
the given prefixes every blob is hashed and compared with its name (sha256 for 64-hex names, git blob sha1 for 40-hex
names): a mismatch is a local modification or a damaged file."""
import hashlib
import json
import os
import sys
import time


def blob_ok(p, name):
    if len(name) == 64:
        h = hashlib.sha256()
    elif len(name) == 40:
        h = hashlib.sha1(); h.update(b"blob %d\0" % os.path.getsize(p))
    else:
        return None
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest() == name


def main(a):
    out = a[0]
    verify = [os.path.expanduser(a[i + 1]) for i, x in enumerate(a) if x == "--verify"]
    home = os.path.expanduser("~")
    repos = []
    for d, dirs, files in os.walk(home):
        keep = []
        for x in dirs:
            p = os.path.join(d, x)
            if os.path.islink(p):
                continue
            if x.startswith(("models--", "datasets--", "spaces--")) and os.path.isdir(os.path.join(p, "blobs")):
                repos.append(p)
            elif x not in ("proc", "sys", "__pycache__", "node_modules"):
                keep.append(x)
        dirs[:] = keep
    rows = []
    for r in sorted(repos):
        alloc = n = 0; at = mt = 0; seen = set(); bad = []; unknown = 0; incomplete = 0
        do = any(r.startswith(v) for v in verify)
        for f in os.listdir(os.path.join(r, "blobs")):
            p = os.path.join(r, "blobs", f)
            st = os.lstat(p)
            if (st.st_dev, st.st_ino) in seen:
                continue
            seen.add((st.st_dev, st.st_ino)); alloc += st.st_blocks * 512; n += 1; at = max(at, st.st_atime); mt = max(mt, st.st_mtime)
            if f.endswith(".incomplete"):
                incomplete += 1
            elif do:
                ok = blob_ok(p, f)
                if ok is None:
                    unknown += 1
                elif not ok:
                    bad.append(f)
        revs, local = [], 0
        sn = os.path.join(r, "snapshots")
        if os.path.isdir(sn):
            for rev in sorted(os.listdir(sn)):
                revs.append(rev)
                for d2, _, fs in os.walk(os.path.join(sn, rev)):
                    for f in fs:
                        p = os.path.join(d2, f)
                        if not os.path.islink(p):
                            local += 1; st = os.lstat(p)
                            if (st.st_dev, st.st_ino) not in seen:
                                seen.add((st.st_dev, st.st_ino)); alloc += st.st_blocks * 512
        kind, _, rest = os.path.basename(r).partition("--")
        rows.append({"cache": os.path.dirname(r).replace(home, "~"), "kind": kind, "repo": rest.replace("--", "/"), "revisions": revs, "blobs": n, "allocated": alloc,
                     "last_access": time.strftime("%Y-%m-%d", time.gmtime(at)) if at else None, "last_modified": time.strftime("%Y-%m-%d", time.gmtime(mt)) if mt else None,
                     "snapshot_entries_not_links": local, "incomplete": incomplete, "verified": do, "blobs_not_matching_their_name": bad, "blobs_of_unknown_naming": unknown})
    with open(out, "x") as f:
        json.dump({"schema": "upb-hf-cache-audit/1", "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "repos": rows}, f, indent=1)
    by = {}
    for x in rows:
        by[x["cache"]] = by.get(x["cache"], 0) + x["allocated"]
    for k, v in sorted(by.items(), key=lambda x: -x[1]):
        print(f"{v / 2**30:7.1f} GiB  {k}")
    print("repos", len(rows), "total", round(sum(by.values()) / 2**30, 1))


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
"""Storage lifecycle of the lab machines: inventory, classification, duplicates, cleanup proposals, archives and an
explicitly authorised prune. Standard library only (zstd through its command when present). Nothing is removed
without an authorisation file that names the exact proposal; every other command only reads and writes its own output.

  inventory ROOT OUT.jsonl [--min-mb N]         one record per file of at least N MB (default 1): allocated bytes
                                                (blocks actually used), apparent bytes, inode, links, mtime
  refs OUT.json FILE_OR_DIR [...]               absolute paths named inside queue files, run configurations and
                                                checkpoint indexes (what is still referenced; `live` = named by an
                                                entry that has not finished)
  classify INVENTORY POLICY.json REFS.json OUT.json
                                                every file gets ONE class of the policy; a file no rule names is
                                                UNKNOWN; a referenced file is never REBUILDABLE or REDUNDANT
  duplicates INVENTORY OUT.json [--min-mb N]    exact duplicates by full sha256 among files of equal size on
                                                different inodes (hardlinks are one file and are not duplicates)
  propose CLASSIFIED DUPLICATES OUT.json        the removals that the policy allows: REBUILDABLE files, and REDUNDANT
                                                files with a verified copy that stays; nothing else, ever
  prune PROPOSAL AUTHORISATION.json REFS.json OUT.json
                                                executes a proposal: each item is re-checked just before (same size
                                                and mtime, not referenced, not open, its retained copy still there
                                                with the same hash), then removed; the report lists what was done
  archive DIR OUT.tar.zst                       manifest of every file (sha256), tar + zstd, then `verify`
  verify ARCHIVE.tar.zst                        streams the archive back and compares every member with its manifest
  guard OUT.json NEED_GB [--path P] [--reserve G] [--warn G]
                                                free space after NEED_GB against the reserve: exit 0 / 4

Policy (JSON): {"protected": [glob...], "rules": [{"class", "glob": [...], "reason"}...]} — first match wins;
`protected` is checked first and can never be proposed. Classes: ACTIVE, RECENT, HISTORICAL, PROTECTED,
REBUILDABLE, REDUNDANT, UNKNOWN. Age is never a criterion. Authorisation (JSON): {"proposal_sha256", "classes":
[...], "authorised": "who, when", "mode": "delete"} — written by a person, for one proposal file."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time

CLASSES = ("ACTIVE", "RECENT", "HISTORICAL", "PROTECTED", "REBUILDABLE", "REDUNDANT", "UNKNOWN")
REMOVABLE = ("REBUILDABLE", "REDUNDANT")
LIVE_STATES = ("PENDING", "RUNNING", "HELD")


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    """Full hash WITHOUT leaving the file in the page cache: on the unified-memory machines a cache filled by bulk
    hashing makes GPU allocations fail (a queue entry died of it on 2026-12-11). Every 256 MB read is advised away;
    where the call does not exist the hash is still right and the caller must not run next to GPU jobs."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        fd, done, mark = f.fileno(), 0, 0
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
            done += len(b)
            if done - mark >= 1 << 28 and hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, mark, done - mark, os.POSIX_FADV_DONTNEED); mark = done
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    return h.hexdigest()


def write_json(path: str, body) -> None:
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def walk(root: str, min_bytes: int):
    """Regular files under root (symlinks are not followed, other filesystems are not entered)."""
    dev = os.stat(root).st_dev
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            it = list(os.scandir(d))
        except OSError:
            yield {"path": d, "error": "unreadable directory"}
            continue
        for e in it:
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                yield {"path": e.path, "error": "unreadable"}
                continue
            if e.is_dir(follow_symlinks=False):
                if st.st_dev == dev:
                    stack.append(e.path)
            elif e.is_file(follow_symlinks=False) and st.st_size >= min_bytes:
                yield {"path": e.path, "bytes": st.st_size, "allocated": st.st_blocks * 512, "inode": st.st_ino, "links": st.st_nlink, "mtime": int(st.st_mtime)}


def inventory(root: str, out: str, min_mb: float = 1.0) -> dict:
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    root = os.path.abspath(root)
    n = alloc = errors = 0
    seen = set()
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for r in walk(root, int(min_mb * 1e6)):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if "error" in r:
                errors += 1
                continue
            n += 1
            if r["inode"] not in seen:                    # a hardlinked file occupies its blocks once
                seen.add(r["inode"]); alloc += r["allocated"]
    os.replace(out + ".tmp", out)
    return {"root": root, "files": n, "allocated_bytes": alloc, "unreadable": errors}


def read_inventory(path: str) -> list[dict]:
    return [r for r in (json.loads(x) for x in open(path, encoding="utf-8") if x.strip()) if "error" not in r]


PATH_RE = re.compile(r"(/[A-Za-z0-9_.+@%=-]+(?:/[A-Za-z0-9_.+@%=-]+)+)")


def refs_of_text(text: str) -> set[str]:
    return set(PATH_RE.findall(text))


def collect_refs(sources: list[str]) -> dict:
    """{path: "live" | "named"}: live when a queue entry that has not finished names it."""
    out: dict[str, str] = {}
    files = []
    for s in sources:
        if os.path.isdir(s):
            for d, _, names in os.walk(s):
                files += [os.path.join(d, n) for n in names if n.endswith((".json", ".jsonl", ".sha256", ".txt", ".cfg")) and os.path.getsize(os.path.join(d, n)) < 50e6]
        else:
            files.append(s)
    for p in files:
        try:
            text = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        entries = None
        if p.endswith(".json"):
            try:
                q = json.loads(text)
                if isinstance(q, list) and q and all(isinstance(e, dict) and "id" in e and "status" in e for e in q):
                    entries = q
            except ValueError:
                pass
        if entries is None:
            for x in refs_of_text(text):
                out.setdefault(x, "named")
        else:
            for e in entries:
                state = "live" if e.get("status") in LIVE_STATES else "named"
                for x in refs_of_text(json.dumps(e, ensure_ascii=False)):
                    if state == "live" or x not in out:
                        out[x] = state
    return out


def referenced(path: str, refs: dict) -> str | None:
    """A file is referenced when it, or a directory above it, is named."""
    p = path
    while p and p != "/":
        if p in refs:
            return refs[p]
        p = os.path.dirname(p)
    return None


def match(path: str, globs: list[str]) -> bool:
    """Globs may start with `~/` (the home of whoever runs the tool): a policy file carries no machine path."""
    return any(fnmatch.fnmatchcase(path, os.path.expanduser(g)) for g in globs)


def classify(records: list[dict], policy: dict, refs: dict) -> list[dict]:
    for r in policy.get("rules", []):
        if r["class"] not in CLASSES:
            raise SystemExit(f"unknown class {r['class']!r} in the policy")
    out = []
    for r in records:
        path, ref = r["path"], referenced(r["path"], refs)
        if match(path, policy.get("protected", [])):
            cls, why = "PROTECTED", "protected path of the policy"
        else:
            rule = next((x for x in policy.get("rules", []) if match(path, x["glob"])), None)
            cls, why = (rule["class"], rule.get("reason", "")) if rule else ("UNKNOWN", "no rule names this file")
            if ref == "live":
                cls, why = "ACTIVE", f"named by a queue entry that has not finished (rule said {cls})"
            elif ref and cls in REMOVABLE:
                cls, why = "UNKNOWN", f"rule said {cls}, but the file is still named by a record: decide by hand"
        out.append({**r, "class": cls, "reason": why, "referenced": ref})
    return out


def duplicates(records: list[dict], min_bytes: int, hasher=sha256_file) -> list[dict]:
    by_size: dict[int, dict[int, list[str]]] = {}
    for r in records:
        if r["bytes"] >= min_bytes:
            by_size.setdefault(r["bytes"], {}).setdefault(r["inode"], []).append(r["path"])
    groups = []
    for size, inodes in sorted(by_size.items(), reverse=True):
        if len(inodes) < 2:
            continue
        by_hash: dict[str, list[list[str]]] = {}
        for paths in inodes.values():
            try:
                by_hash.setdefault(hasher(paths[0]), []).append(sorted(paths))
            except OSError:
                continue
        for h, copies in by_hash.items():
            if len(copies) > 1:
                groups.append({"sha256": h, "bytes": size, "copies": sorted(copies)})
    return groups


def propose(classified: list[dict], dup_groups: list[dict]) -> list[dict]:
    by_path = {r["path"]: r for r in classified}
    items = []
    keeper_of = {}
    for g in dup_groups:
        flat = [p for c in g["copies"] for p in c]
        keep = [p for p in flat if by_path.get(p, {}).get("class") != "REDUNDANT"]      # a copy that the policy does NOT call redundant stays
        for p in flat:
            if keep:
                keeper_of[p] = (keep[0], g["sha256"])
    for r in classified:
        if r["class"] == "REBUILDABLE" and not r.get("referenced"):
            items.append({"path": r["path"], "allocated": r["allocated"], "bytes": r["bytes"], "mtime": r["mtime"], "class": "REBUILDABLE", "reason": r["reason"], "sha256": None, "retained": None,
                          "restore": "rebuilt by the tool that made it"})
        elif r["class"] == "REDUNDANT" and not r.get("referenced") and r["path"] in keeper_of and keeper_of[r["path"]][0] != r["path"]:
            keep, h = keeper_of[r["path"]]
            items.append({"path": r["path"], "allocated": r["allocated"], "bytes": r["bytes"], "mtime": r["mtime"], "class": "REDUNDANT", "reason": r["reason"], "sha256": h, "retained": keep,
                          "restore": f"copy from {keep}"})
    return items


def open_paths() -> set[str]:
    out = set()
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if pid.isdigit():
            try:
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    out.add(os.readlink(f"/proc/{pid}/fd/{fd}"))
            except OSError:
                continue
    return out


def prune(proposal_path: str, auth: dict, refs: dict, policy_protected: list[str], is_open=None, hasher=sha256_file) -> dict:
    body = json.load(open(proposal_path, encoding="utf-8"))
    digest = hashlib.sha256(open(proposal_path, "rb").read()).hexdigest()
    if auth.get("proposal_sha256") != digest or auth.get("mode") != "delete" or not str(auth.get("authorised") or "").strip():
        raise SystemExit("the authorisation is not for this proposal (sha256), does not say mode delete, or names nobody")
    allowed = set(auth.get("classes") or [])
    if not allowed <= set(REMOVABLE):
        raise SystemExit(f"an authorisation can only name {REMOVABLE}")
    busy = open_paths() if is_open is None else is_open
    done, skipped, freed = [], [], 0
    for it in body["items"]:
        p, why = it["path"], None
        try:
            st = os.stat(p, follow_symlinks=False)
        except OSError:
            st = None
        if it["class"] not in allowed:
            why = "class not authorised"
        elif st is None:
            why = "no longer there"
        elif st.st_size != it["bytes"] or int(st.st_mtime) != it["mtime"]:
            why = "changed since the proposal"
        elif match(p, policy_protected):
            why = "protected path"
        elif referenced(p, refs):
            why = "referenced now"
        elif p in busy:
            why = "open by a process"
        elif it["class"] == "REDUNDANT":
            keep = it.get("retained")
            if not keep or keep == p or not os.path.isfile(keep) or os.path.samefile(keep, p):
                why = "no separate retained copy"
            elif hasher(keep) != it["sha256"] or hasher(p) != it["sha256"]:
                why = "hash of the file or of its retained copy is not the proposal's"
        if why:
            skipped.append({"path": p, "why": why})
            continue
        last_link = st.st_nlink == 1
        os.unlink(p)
        done.append({"path": p, "allocated": it["allocated"], "sha256": it.get("sha256"), "retained": it.get("retained")})
        freed += it["allocated"] if last_link else 0
    return {"schema": "upb-storage-prune/1", "proposal": os.path.abspath(proposal_path), "proposal_sha256": digest, "authorised": auth["authorised"],
            "removed": done, "skipped": skipped, "freed_bytes": freed, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def manifest_of(root: str) -> list[dict]:
    out = []
    for d, _, names in sorted(os.walk(root)):
        for n in sorted(names):
            p = os.path.join(d, n)
            if os.path.isfile(p) and not os.path.islink(p):
                out.append({"path": os.path.relpath(p, root), "bytes": os.path.getsize(p), "sha256": sha256_file(p)})
    return out


def archive(root: str, out: str) -> dict:
    if os.path.exists(out) or os.path.exists(out + ".manifest.json"):
        raise SystemExit(f"{out} or its manifest exists")
    root = os.path.abspath(root)
    man = manifest_of(root)
    write_json(out + ".manifest.json", {"schema": "upb-storage-archive/1", "root": root, "files": man})
    with open(out + ".part", "wb") as f:
        tar = subprocess.Popen(["tar", "-C", os.path.dirname(root), "-cf", "-", os.path.basename(root)], stdout=subprocess.PIPE,
                               env={**os.environ, "COPYFILE_DISABLE": "1"})        # no resource-fork members on macOS: a member outside the manifest fails the verification
        z = subprocess.Popen(["zstd", "-q", "-T2", "-10", "-c"], stdin=tar.stdout, stdout=f)
        tar.stdout.close()
        if z.wait() != 0 or tar.wait() != 0:
            raise SystemExit("tar or zstd failed: the partial archive is left as .part")
    os.replace(out + ".part", out)
    rep = verify(out)
    return {**rep, "source_bytes": sum(m["bytes"] for m in man), "archive_bytes": os.path.getsize(out)}


def verify(arch: str) -> dict:
    """Stream the archive and compare EVERY member with the manifest (names, sizes, sha256); a clean exit of the
    compressor is not a verification."""
    man = json.load(open(arch + ".manifest.json", encoding="utf-8"))
    want = {m["path"]: m for m in man["files"]}
    top = os.path.basename(man["root"])
    z = subprocess.Popen(["zstd", "-q", "-d", "-c", arch], stdout=subprocess.PIPE)
    seen, bad = set(), []
    with tarfile.open(fileobj=z.stdout, mode="r|") as t:
        for m in t:
            if not m.isfile():
                continue
            rel = os.path.relpath(m.name, top)
            h, f = hashlib.sha256(), t.extractfile(m)
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
            w = want.get(rel)
            if w is None or w["bytes"] != m.size or w["sha256"] != h.hexdigest():
                bad.append(rel)
            seen.add(rel)
    rc = z.wait()
    missing = sorted(set(want) - seen)
    ok = rc == 0 and not bad and not missing
    return {"schema": "upb-storage-archive-verify/1", "archive": os.path.abspath(arch), "status": "COMPLETE" if ok else "FAILED", "files": len(want), "differing": bad[:20], "missing": missing[:20]}


def guard(path: str, need_gb: float, reserve_gb: float, warn_gb: float) -> dict:
    st = os.statvfs(path)
    free = st.f_bavail * st.f_frsize / 2 ** 30
    after = free - need_gb
    status = "FAILED" if after < reserve_gb else "WARNING" if after < warn_gb else "COMPLETE"
    return {"schema": "upb-disk-guard/1", "status": status, "path": path, "free_gib": round(free, 1), "need_gib": need_gb, "after_gib": round(after, 1), "reserve_gib": reserve_gb, "warn_gib": warn_gb,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def opt(argv: list[str], name: str, default):
    return type(default)(argv[argv.index(name) + 1]) if name in argv else default


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__); return 2
    cmd, a = argv[0], argv[1:]
    if cmd == "inventory":
        print(json.dumps(inventory(a[0], a[1], opt(a, "--min-mb", 1.0))))
    elif cmd == "refs":
        write_json(a[0], collect_refs(a[1:]))
    elif cmd == "classify":
        out = classify(read_inventory(a[0]), json.load(open(a[1])), json.load(open(a[2])))
        tot: dict[str, int] = {}
        seen = set()
        for r in out:
            if r["inode"] not in seen:
                seen.add(r["inode"]); tot[r["class"]] = tot.get(r["class"], 0) + r["allocated"]
        write_json(a[3], {"schema": "upb-storage-classes/1", "allocated_gib_by_class": {k: round(v / 2 ** 30, 1) for k, v in sorted(tot.items())}, "files": out})
        print(json.dumps({k: round(v / 2 ** 30, 1) for k, v in sorted(tot.items())}))
    elif cmd == "duplicates":
        g = duplicates(read_inventory(a[0]), int(opt(a, "--min-mb", 100.0) * 1e6))
        write_json(a[1], {"schema": "upb-storage-duplicates/1", "groups": g})
        print(json.dumps({"groups": len(g), "duplicate_gib": round(sum(x["bytes"] * (len(x["copies"]) - 1) for x in g) / 2 ** 30, 1)}))
    elif cmd == "propose":
        items = propose(json.load(open(a[0]))["files"], json.load(open(a[1]))["groups"])
        write_json(a[2], {"schema": "upb-storage-proposal/1", "items": items, "allocated_gib": round(sum(i["allocated"] for i in items) / 2 ** 30, 1)})
        print(json.dumps({"items": len(items), "allocated_gib": round(sum(i["allocated"] for i in items) / 2 ** 30, 1)}))
    elif cmd == "prune":
        if os.path.exists(a[3]):
            raise SystemExit(f"{a[3]} exists")
        policy = json.load(open(opt(a, "--policy", ""))) if "--policy" in a else {}
        rep = prune(a[0], json.load(open(a[1])), json.load(open(a[2])), policy.get("protected", []))
        write_json(a[3], rep)
        print(json.dumps({"removed": len(rep["removed"]), "skipped": len(rep["skipped"]), "freed_gib": round(rep["freed_bytes"] / 2 ** 30, 2)}))
    elif cmd == "archive":
        rep = archive(a[0], a[1]); print(json.dumps(rep)); return 0 if rep["status"] == "COMPLETE" else 4
    elif cmd == "verify":
        rep = verify(a[0]); print(json.dumps(rep)); return 0 if rep["status"] == "COMPLETE" else 4
    elif cmd == "guard":
        rep = guard(opt(a, "--path", os.path.expanduser("~")), float(a[1]), opt(a, "--reserve", 150.0), opt(a, "--warn", 350.0))
        write_json(a[0], rep); print(json.dumps(rep)); return 4 if rep["status"] == "FAILED" else 0
    else:
        print(__doc__); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

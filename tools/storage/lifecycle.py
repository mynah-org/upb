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
  prune PROPOSAL AUTHORISATION.json REFS.json POLICY.json OUT.json
                                                executes a proposal: each item is re-checked just before (same size
                                                inode and mtime, not protected, not referenced, not open, its retained copy still there
                                                with the same hash), then removed; the report lists what was done
  archive DIR OUT.tar.zst                       manifest of every file (sha256), tar + zstd, then `verify`
  verify ARCHIVE.tar.zst                        streams the archive back and compares every member with its manifest
  guard OUT.json NEED_GB [--path P] [--reserve G] [--warn G]
                                                free space after NEED_GB against the reserve: exit 0 / 4

Policy (JSON): {"protected": [glob...], "rules": [{"class", "glob": [...], "reason"}...]} — first match wins;
`protected` is checked first and can never be proposed. A glob is fnmatch: `*` also crosses `/` (a rule names a
whole subtree, never one directory level). The references file must be rebuilt just before a prune: a stale one
does not know an entry queued since. Classes: ACTIVE, RECENT, HISTORICAL, PROTECTED,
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
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "x", encoding="utf-8") as f:              # never onto an existing file
        json.dump(body, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.link(tmp, path); os.unlink(tmp)                       # a link refuses an existing name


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
                yield {"path": e.path, "bytes": st.st_size, "allocated": st.st_blocks * 512, "inode": st.st_ino, "dev": st.st_dev, "links": st.st_nlink, "mtime": int(st.st_mtime), "mtime_ns": st.st_mtime_ns}


def inventory(root: str, out: str, min_mb: float = 1.0) -> dict:
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    root = os.path.abspath(root)
    n = alloc = errors = 0
    seen = set()
    tmp = f"{out}.tmp.{os.getpid()}"
    with open(tmp, "x", encoding="utf-8") as f:
        for r in walk(root, int(min_mb * 1e6)):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if "error" in r:
                errors += 1
                continue
            n += 1
            if r["inode"] not in seen:                    # a hardlinked file occupies its blocks once
                seen.add(r["inode"]); alloc += r["allocated"]
    os.link(tmp, out); os.unlink(tmp)
    return {"root": root, "files": n, "allocated_bytes": alloc, "unreadable": errors}


def read_inventory(path: str) -> list[dict]:
    return [r for r in (json.loads(x) for x in open(path, encoding="utf-8") if x.strip()) if "error" not in r]


PATH_RE = re.compile(r"""(?:(?<=[\s"'=:(\[,])|^)(~?/[^\s"'<>;|&()\[\]{},]+)""", re.M)


def refs_of_text(text: str) -> set[str]:
    """Absolute or home-relative paths named in a text, in the forms a file may be found under: as written
    (normalised), and with symbolic links resolved. Non-ASCII names are kept; trailing punctuation is dropped."""
    out = set()
    for x in PATH_RE.findall(text):
        x = os.path.normpath(os.path.expanduser(x.rstrip(".:")))
        if x.count("/") >= 2:
            out.add(x); out.add(os.path.realpath(x))
    return out


def collect_refs(sources: list[str]) -> dict:
    """{path: "live" | "named"}: live when a queue entry that has not finished names it. Every regular file given (or
    found under a directory given) is read as text, line by line whatever its size; binary files give nothing."""
    out: dict[str, str] = {}
    files = []
    for s in sources:
        if os.path.isdir(s):
            for d, _, names in os.walk(s):
                files += [os.path.join(d, n) for n in names if not n.endswith((".pt", ".npz", ".wav", ".safetensors", ".bin", ".zst", ".gz"))]
        else:
            files.append(s)
    for p in files:
        entries = None
        if p.endswith(".json"):
            try:
                if os.path.getsize(p) < 200e6:
                    q = json.load(open(p, encoding="utf-8"))
                    if isinstance(q, list) and q and all(isinstance(e, dict) and "id" in e and "status" in e for e in q):
                        entries = q
            except (OSError, ValueError):
                pass
        if entries is None:
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        for x in refs_of_text(line):
                            out.setdefault(x, "named")
            except OSError:
                continue
        else:
            for e in entries:
                state = "live" if e.get("status") in LIVE_STATES else "named"
                for x in refs_of_text(json.dumps(e, ensure_ascii=False)):
                    if state == "live" or x not in out:
                        out[x] = state
    return out


def referenced(path: str, refs: dict) -> str | None:
    """A file is referenced when it, or a directory above it, is named — under its own path or its resolved one.
    "live" wins over "named"."""
    best = None
    for start in {path, os.path.realpath(path)}:
        p = start
        while p and p != "/":
            if p in refs:
                if refs[p] == "live":
                    return "live"
                best = refs[p]
            p = os.path.dirname(p)
    return best


def match(path: str, globs: list[str]) -> bool:
    """Globs may start with `~/` (the home of whoever runs the tool): a policy file carries no machine path."""
    return any(fnmatch.fnmatchcase(path, os.path.expanduser(g)) for g in globs)


def classify(records: list[dict], policy: dict, refs: dict) -> list[dict]:
    for r in policy.get("rules", []):
        if r["class"] not in CLASSES:
            raise SystemExit(f"unknown class {r['class']!r} in the policy")
    prot = policy.get("protected") or []
    if not prot or not any(match(r["path"], prot) for r in records):
        raise SystemExit("the policy protects nothing in this inventory (empty list, or `~` is another home than the inventory's): refused")
    out = []
    for r in records:
        path, ref = r["path"], referenced(r["path"], refs)
        if match(path, prot):
            cls, why = "PROTECTED", "protected path of the policy"
        else:
            rule = next((x for x in policy.get("rules", []) if match(path, x["glob"])), None)
            cls, why = (rule["class"], rule.get("reason", "")) if rule else ("UNKNOWN", "no rule names this file")
            if ref == "live":
                cls, why = "ACTIVE", f"named by a queue entry that has not finished (rule said {cls})"
            elif ref and cls in REMOVABLE:
                cls, why = "UNKNOWN", f"rule said {cls}, but the file is still named by a record: decide by hand"
        out.append({**r, "class": cls, "reason": why, "referenced": ref})
    # one file, several names: a name is never removable while another name of the same file is protected, live or named
    by_inode: dict = {}
    for r in out:
        by_inode.setdefault((r.get("dev"), r["inode"]), []).append(r)
    for group in by_inode.values():
        if len(group) > 1 and any(r["class"] in REMOVABLE for r in group) and any(r["class"] in ("PROTECTED", "ACTIVE") or r["referenced"] for r in group):
            for r in group:
                if r["class"] in REMOVABLE:
                    r["class"], r["reason"] = "UNKNOWN", f"rule said {r['class']}, but another name of the same file is protected or referenced"
    return out


def duplicates(records: list[dict], min_bytes: int, hasher=sha256_file) -> list[dict]:
    """Groups of files with equal content on different inodes. A file that changed since the inventory, or while it
    was hashed, is left out; a file that occupies no blocks (sparse) is not worth a hash."""
    by_size: dict[int, dict[tuple, list[dict]]] = {}
    for r in records:
        if r["bytes"] >= min_bytes and r["allocated"] > 0:
            by_size.setdefault(r["bytes"], {}).setdefault((r.get("dev"), r["inode"]), []).append(r)
    groups = []
    for size, inodes in sorted(by_size.items(), reverse=True):
        if len(inodes) < 2:
            continue
        by_hash: dict[str, list[dict]] = {}
        for names in inodes.values():
            first = names[0]
            try:
                a = os.stat(first["path"], follow_symlinks=False)
                h = hasher(first["path"])
                b = os.stat(first["path"], follow_symlinks=False)
            except OSError:
                continue
            same = lambda st: (st.st_ino, st.st_size, st.st_mtime_ns) == (first["inode"], first["bytes"], first.get("mtime_ns", st.st_mtime_ns))   # noqa: E731
            if not same(a) or not same(b):
                continue
            by_hash.setdefault(h, []).append({"paths": sorted(x["path"] for x in names), "allocated": first["allocated"]})
        for h, copies in by_hash.items():
            if len(copies) > 1:
                copies = sorted(copies, key=lambda c: c["paths"])
                groups.append({"sha256": h, "bytes": size, "copies": [c["paths"] for c in copies], "allocated": [c["allocated"] for c in copies]})
    return groups


def propose(classified: list[dict], dup_groups: list[dict]) -> list[dict]:
    by_path = {r["path"]: r for r in classified}
    items, keeper_of = [], {}
    for g in dup_groups:
        flat = [p for c in g["copies"] for p in c]
        # the copy that stays must be a classified file that the policy does NOT call removable: never a cache, never
        # another redundant copy, never a file the classification does not know
        keep = [p for p in flat if by_path.get(p, {}).get("class") not in (None, *REMOVABLE)]
        for p in flat:
            if keep:
                keeper_of[p] = (keep[0], g["sha256"])
    fields = lambda r: {"path": r["path"], "allocated": r["allocated"], "bytes": r["bytes"], "mtime": r["mtime"], "mtime_ns": r.get("mtime_ns"), "inode": r["inode"], "dev": r.get("dev")}   # noqa: E731
    for r in classified:
        if r["class"] == "REBUILDABLE" and not r.get("referenced"):
            items.append({**fields(r), "class": "REBUILDABLE", "reason": r["reason"], "sha256": None, "retained": None, "restore": "rebuilt by the tool that made it"})
        elif r["class"] == "REDUNDANT" and not r.get("referenced") and r["path"] in keeper_of:
            keep, h = keeper_of[r["path"]]
            k = by_path[keep]
            if (k.get("dev"), k["inode"]) == (r.get("dev"), r["inode"]):
                continue                                           # another name of the kept file: nothing to reclaim, nothing to remove
            items.append({**fields(r), "class": "REDUNDANT", "reason": r["reason"], "sha256": h, "retained": keep, "restore": f"copy from {keep}"})
    return items


def open_files() -> set | None:
    """(device, inode) of every file a process of this user has open, or None when that cannot be known (no /proc).
    One descriptor that closes while it is read does not hide the others of its process."""
    if not os.path.isdir("/proc"):
        return None
    out = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue                                         # another user's process, or one that ended
        for fd in fds:
            try:
                st = os.stat(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            out.add((st.st_dev, st.st_ino))
    return out


def prune(proposal_path: str, auth: dict, refs: dict, policy_protected: list[str], is_open=open_files, hasher=sha256_file, rules: list | None = None) -> dict:
    """`is_open`: a function returning the set of (device, inode) open now, called before EVERY removal. `rules`: the
    policy's rules; when given, an item is removed only if the policy STILL gives its path the class of the proposal."""
    import stat
    raw = open(proposal_path, "rb").read()
    body, digest = json.loads(raw), hashlib.sha256(raw).hexdigest()
    if auth.get("proposal_sha256") != digest or auth.get("mode") != "delete" or not str(auth.get("authorised") or "").strip():
        raise SystemExit("the authorisation is not for this proposal (sha256), does not say mode delete, or names nobody")
    allowed = set(auth.get("classes") or [])
    if not allowed <= set(REMOVABLE):
        raise SystemExit(f"an authorisation can only name {REMOVABLE}")
    if not policy_protected:
        raise SystemExit("no protected list: the prune needs the policy it was proposed under")
    kept_paths = {os.path.realpath(it["retained"]) for it in body["items"] if it.get("retained")}
    kept_inodes = set()
    for k in kept_paths:
        try:
            st = os.stat(k)
            kept_inodes.add((st.st_dev, st.st_ino))
        except OSError:
            pass
    done, skipped, freed = [], [], 0
    for it in body["items"]:
        p, why = it["path"], None
        try:
            st = os.stat(p, follow_symlinks=False)
        except OSError:
            st = None
        busy = is_open()
        if it["class"] not in allowed:
            why = "class not authorised"
        elif st is None:
            why = "no longer there"
        elif not stat.S_ISREG(st.st_mode):
            why = "not a regular file"
        elif st.st_size != it["bytes"] or st.st_ino != it.get("inode") or st.st_mtime_ns != it.get("mtime_ns"):
            why = "changed since the proposal"
        elif match(p, policy_protected) or match(os.path.realpath(p), policy_protected):
            why = "protected path"
        elif rules is not None and next((x["class"] for x in rules if match(p, x["glob"])), "UNKNOWN") != it["class"]:
            why = "the policy no longer gives this path the proposal's class"
        elif os.path.realpath(p) in kept_paths or (st.st_dev, st.st_ino) in kept_inodes:
            why = "it is the retained copy of another item"
        elif referenced(p, refs):
            why = "referenced now"
        elif busy is None:
            why = "open files cannot be listed on this system"
        elif (st.st_dev, st.st_ino) in busy:
            why = "open by a process"
        elif it["class"] == "REDUNDANT":
            keep = it.get("retained")
            if not keep or not os.path.isfile(keep) or os.path.islink(keep) or os.path.samefile(keep, p):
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


GROUP_REASONS = ("intermediate", "optimizer_intermediate", "optimizer_last")


def protected_match(path: str, globs: list[str]) -> bool:
    """A protected glob matches the path as written or resolved, with `~` expanded both as written and resolved (a home
    reached through a symbolic link, a tree mounted elsewhere)."""
    home, real_home = os.path.expanduser("~"), os.path.realpath(os.path.expanduser("~"))
    cands = {path, os.path.realpath(path)}
    for g in globs:
        for pat in {os.path.expanduser(g), g.replace("~", real_home, 1) if g.startswith("~") else g, g.replace("~", home, 1) if g.startswith("~") else g}:
            if any(fnmatch.fnmatchcase(c, pat) for c in cands):
                return True
    return False


def live_text(queue_files: list[str]) -> str | None:
    """Every entry of the given queue files that has not PASSED, as text: a failed or blocked entry can be retried, a
    status this tool does not know is not assumed to be final. None — fail closed — when no queue is given, a queue
    cannot be read, or its top level is not a list of entries."""
    if not queue_files:
        return None
    out = []
    for q in queue_files:
        try:
            body = json.load(open(q, encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(body, list) or not all(isinstance(e, dict) for e in body):
            return None
        out += [json.dumps(e, ensure_ascii=False) for e in body if e.get("status") != "PASS"]
    return "\n".join(out)


def running_entries(queue_files: list[str]) -> list[str] | None:
    """The ids of the entries that are RUNNING in the given queue files; None — fail closed — if one cannot be read."""
    out = []
    for q in queue_files:
        try:
            body = json.load(open(q, encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(body, list) or not all(isinstance(e, dict) for e in body):
            return None
        out += [str(e.get("id")) for e in body if e.get("status") == "RUNNING"]
    return out


_GENERIC = {"run", "runs", "train", "ckpt", "ckpts", "checkpoints", "checkpoint", "out", "output", "model", "models"}


def _tail(parts: list[str]) -> str:
    """The end of a path that still identifies it: two components, three when the last directory name says nothing."""
    return "/".join(parts[-3:] if len(parts) >= 3 and parts[-2] in _GENERIC else parts[-2:])


def _mentioned(token: str, text: str) -> bool:
    """`token` in `text` as a whole path piece (not inside a longer name)."""
    import re
    return bool(token) and re.search(r"(?<![A-Za-z0-9_.\-])" + re.escape(token) + r"(?![A-Za-z0-9_.\-])", text) is not None


def _dir_tail(parts: list[str]) -> str:
    """The end of a DIRECTORY path that identifies it: its last two components (`a6/run`, `runs/W2-x`), three only when
    both say nothing (`…/<name>/train/run`)."""
    return "/".join(parts[-3:] if len(parts) >= 3 and parts[-1] in _GENERIC and parts[-2] in _GENERIC else parts[-2:])


def named_live(path: str, live: str) -> bool:
    """Does a live entry name the file — as written, resolved, with `~`, by its identifying end (another prefix, a
    `$VAR/…` template) — or its RUN DIRECTORY, with or without a trailing slash (any file of a run that a live entry
    works on is left alone)?"""
    home = os.path.expanduser("~")
    parts = [x for x in path.split("/") if x]
    forms = {path, os.path.realpath(path), _tail(parts)}
    if path.startswith(home + os.sep):
        forms.add("~" + path[len(home):])
    if any(f and f in live for f in forms):
        return True
    return len(parts) >= 3 and _mentioned(_dir_tail(parts[:-1]), live)


def tree_in_use(root: str, live: str) -> bool:
    """Is the family's tree the one live entries work in? Recognised when named in full, resolved, with `~`, by its last
    two components, after a shell variable (`$STAGE/<tree>`, `${STAGE}/<tree>`), and — when the tree's name says
    something — as a path piece of its own (`<tree>/r2/run` relative to a working directory, `/…/<tree>`). Then nothing
    of it is removed: a tree that is still worked in is pruned when its lanes are empty."""
    import re
    home = os.path.expanduser("~")
    r = os.path.normpath(root)
    parts = [x for x in r.split("/") if x]
    forms = {r, os.path.realpath(r), "/".join(parts[-2:])}
    if r.startswith(home + os.sep):
        forms.add("~" + r[len(home):])
    if any(_mentioned(f, live) for f in forms):
        return True
    last = re.escape(parts[-1]) if parts else ""
    if not last:
        return False
    if re.search(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?/" + last + r"(?![A-Za-z0-9_.\-])", live):
        return True
    return parts[-1] not in _GENERIC and re.search(r"(?:(?<![A-Za-z0-9_.\-])" + last + r"/|/" + last + r"(?![A-Za-z0-9_.\-]))", live) is not None


_UNSET = object()


def _decisions_now(body: dict, families: list[str]) -> dict:
    """Decisions recomputed from the manifest's own inputs by the manifest tool that sits beside this file."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("family_manifest", os.path.join(os.path.dirname(os.path.abspath(__file__)), "family_manifest.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.current_decisions(body, families)


def _named_now(body: dict, entries: list[dict]) -> list[str]:
    import importlib.util
    spec = importlib.util.spec_from_file_location("family_manifest", os.path.join(os.path.dirname(os.path.abspath(__file__)), "family_manifest.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.named_now(body, entries)


class _QueueLocks:
    """The queue files' own locks (`<queue>.lock`, the convention of the queue tools and of the workers), held together
    for a WHOLE execution — recomputation, every removal, the check after: no entry can be added, released, started or
    change state in between (a worker marks an entry RUNNING under this lock)."""

    def __init__(self, queue_files: list[str], wait_s: float = 30.0):
        # the workers lock the RESOLVED path; one lock per real queue file, always in the same order
        self.paths, self.wait_s, self.fds = sorted({os.path.realpath(q) + ".lock" for q in queue_files}), wait_s, []

    def __enter__(self):
        import fcntl
        deadline = time.time() + self.wait_s
        try:
            for p in self.paths:
                fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
                self.fds.append(fd)
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                    except BlockingIOError:                  # held by somebody else: wait; any other error is not retried
                        if time.time() > deadline:
                            raise TimeoutError(f"queue lock busy: {p}")
                        time.sleep(0.2)
        except BaseException:                                # nothing stays locked or open when the set is not complete
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *a):
        for fd in self.fds:
            try:
                os.close(fd)                                 # closing releases the lock
            except OSError:
                pass
        self.fds = []
        return False


def _move_noreplace(dfd: int, src: str, dst: str) -> None:
    """Rename src to dst inside the directory `dfd` ATOMICALLY and ONLY IF dst does not exist (FileExistsError
    otherwise): the kernel's no-replace rename (Linux renameat2 RENAME_NOREPLACE; macOS renameatx_np RENAME_EXCL).
    Where neither exists, NotImplementedError: the caller removes nothing."""
    import ctypes
    import ctypes.util
    libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
    a, b = os.fsencode(src), os.fsencode(dst)
    if hasattr(libc, "renameat2"):
        rc = libc.renameat2(ctypes.c_int(dfd), ctypes.c_char_p(a), ctypes.c_int(dfd), ctypes.c_char_p(b), ctypes.c_uint(1))
    elif hasattr(libc, "renameatx_np"):
        rc = libc.renameatx_np(ctypes.c_int(dfd), ctypes.c_char_p(a), ctypes.c_int(dfd), ctypes.c_char_p(b), ctypes.c_uint(4))
    else:
        raise NotImplementedError("no no-replace rename on this system")
    if rc != 0:
        e = ctypes.get_errno()
        raise FileExistsError(e, os.strerror(e), dst) if e == 17 else OSError(e, os.strerror(e), dst)


def _state(path: str):
    st = os.stat(path, follow_symlinks=False)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_nlink), st


def prune_manifest(manifest_path: str, auth: dict, policy_protected: list[str], queue_files: list[str], execute: bool = False, is_open=open_files, hasher=sha256_file,
                   journal: str | None = None, max_age_h: float = 24.0, decisions_now=_decisions_now, named_now=_named_now) -> dict:
    """Remove the files an owner approved from a family manifest (tools/storage/family_manifest.py). Dry run unless
    `execute`. The authorisation:
      {"manifest_sha256": "...", "mode": "delete", "authorised": "who, when", "families": [...], "reasons": [...],
       "expected_files": N, "expected_bytes": B, "expected_set_sha256": S}     (what the DRY RUN of the same scope reported)
    Refused as a whole: an authorisation for another manifest, without a name, with unknown families or reasons; a
    manifest made on another host; running as root; no protected list; no queue file; and, when executing, a set of
    removable files that is not exactly the one the owner saw (expected_files / expected_bytes) or no journal.
    A file is removed only if ALL hold at the moment of removal: REMOVE with an authorised reason in an authorised
    family; a regular file with the manifest's device, inode, size and modification time (nanoseconds) and ONE name;
    no symbolic link anywhere in its path; under the family's root; under no protected path; no live queue entry
    names it or its run (queues are read again before every file); no process has it open; its run still holds the
    kept last checkpoint of the manifest, unchanged. A manifest older than `max_age_h` is refused for execution.
    Before anything is removed the decisions are RECOMPUTED from the manifest's own inputs (records, links, milestones
    as they are now): if any file of the approved set is no longer removable, the whole run is refused. Each file is
    removed under the queue files' own locks: a NO-REPLACE rename to a private name (the kernel refuses if the name
    exists), a check that the renamed file is the inode that was hashed (else it goes back, again without replacing
    anything), the inode held open, the unlink, and a check that the held inode has no name left. After the run the
    decisions are computed once more and any removed file that was named DURING the run is reported.
    An execution runs only on a QUIET machine: the queue locks are taken first and held to the end, and it is refused
    if any entry is RUNNING — so no queue job writes records, links or files while the dependencies are recomputed and
    the files removed. It also needs `accepted_omissions_sha256`: the manifest's identity of everything the reference
    scan did not read, and refuses if the scan leaves out something else now.
    NOT enforceable here, stated: a process outside the queues (another session, a manual command) that writes a
    record naming a file of the approved set, or renames inside the family tree, during the execution. Each file is hashed, everything is checked AGAIN, the hash is written to the
    journal and synced, and only then it is unlinked. An error on one file is recorded and the others go on.
    Nothing is ever moved, overwritten or truncated."""
    import platform
    import re
    import stat
    raw = open(manifest_path, "rb").read()
    body, digest = json.loads(raw), hashlib.sha256(raw).hexdigest()
    if auth.get("manifest_sha256") != digest or auth.get("mode") != "delete" or not str(auth.get("authorised") or "").strip():
        raise SystemExit("the authorisation is not for this manifest (sha256), does not say mode delete, or names nobody")
    fams, reasons = set(auth.get("families") or []), set(auth.get("reasons") or [])
    if not fams or not reasons or not reasons <= set(GROUP_REASONS) or not fams <= set(body["families"]):
        raise SystemExit(f"the authorisation must name families of the manifest and reasons among {GROUP_REASONS}")
    if not policy_protected:
        raise SystemExit("no protected list: the prune needs the storage policy")
    if not queue_files:
        raise SystemExit("no queue file: the prune must know what is still to run")
    if body.get("host") != platform.node():
        raise SystemExit(f"the manifest was made on {body.get('host')!r}, this is {platform.node()!r}")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise SystemExit("not as root: the protected paths are written relative to the owner's home")
    try:
        import calendar
        age_h = (time.time() - calendar.timegm(time.strptime(body["generated_at"], "%Y-%m-%dT%H:%M:%SZ"))) / 3600
    except (KeyError, ValueError):
        raise SystemExit("the manifest does not say when it was made")
    if execute and not 0 <= age_h <= max_age_h:
        raise SystemExit(f"the manifest is {age_h:.1f} hours old (limit {max_age_h}): records written since are not in it — make a new one")
    if execute and not journal:
        raise SystemExit("executing needs a journal file")

    def check(f, root, anchors, live=_UNSET, busy=_UNSET):
        """-> (why the file may not be removed now or None, its state). `live` / `busy`: values read once for the
        pre-pass; when absent they are read now (before and after every hash)."""
        p = f["path"]
        try:
            state, st = _state(p)
        except OSError:
            return "no longer there", None
        a = anchors.get(f["run"])
        try:
            a_state = _state(a["path"])[0] if a else None
        except OSError:
            a_state = None
        if live is _UNSET:
            live = live_text(queue_files)
        if busy is _UNSET:
            busy = is_open()
        if not stat.S_ISREG(st.st_mode):
            return "not a regular file", state
        if state[:3] != (f["inode"][0], f["inode"][1], f["bytes"]) or state[3] != f.get("mtime_ns"):
            return "changed since the manifest", state
        if state[4] != 1:
            return "has another name now", state
        if os.path.realpath(p) != os.path.normpath(p):
            return "a symbolic link in its path", state
        if not os.path.normpath(p).startswith(root):
            return "outside the family's root", state
        if protected_match(p, policy_protected):
            return "protected path", state
        if live is None:
            return "a queue file cannot be read, or is not a list of entries", state
        if tree_in_use(root, live):
            return "the family's tree is in use by queue entries that have not passed", state
        if named_live(p, live):
            return "named by a live queue entry (the file or its run)", state
        if a is None or a_state is None or a_state[:3] != (a["inode"][0], a["inode"][1], a["bytes"]) or a_state[3] != a.get("mtime_ns"):
            return "the run's kept last checkpoint is missing or changed", state
        if busy is None:
            return "open files cannot be listed on this system", state
        if state[:2] in busy:
            return "open by a process", state
        return None, state

    plan = []
    for name in sorted(fams):
        fam = body["families"][name]
        root = os.path.normpath(os.path.realpath(fam["root"])) + os.sep
        anchors = {}
        for f in fam["files"]:
            m = re.fullmatch(r"checkpoint_(\d+)\.pt", os.path.basename(f["path"]))
            if f["decision"] == "KEEP" and m and int(m.group(1)) == f.get("run_last_step"):
                anchors[f["run"]] = f
        plan += [(name, f, root, anchors) for f in fam["files"] if f["decision"] == "REMOVE" and f["reason"] in reasons]
    seen, eligible, skipped = set(), [], []
    live0, busy0 = live_text(queue_files), is_open()         # read once for the pre-pass; read again around every hash when executing
    for name, f, root, anchors in plan:
        if tuple(f["inode"]) in seen:
            continue                                         # overlapping families: one inode, one decision
        seen.add(tuple(f["inode"]))
        why, _ = check(f, root, anchors, live0, busy0)       # one reading for the whole pre-pass, also when it failed (then every file is skipped)
        (skipped if why else eligible).append({"path": f["path"], "why": why} if why else (name, f, root, anchors))
    would_files, would_bytes = len(eligible), sum(f["allocated"] for _, f, _, _ in eligible)
    # the identity of the SET the owner sees: two different sets of equal count and size do not share it
    set_sha = hashlib.sha256("\n".join(sorted(f"{f['path']}\t{f['inode'][0]}\t{f['inode'][1]}\t{f['bytes']}" for _, f, _, _ in eligible)).encode()).hexdigest()
    report = {"schema": "upb-storage-prune-manifest/2", "manifest": os.path.abspath(manifest_path), "manifest_sha256": digest, "host": platform.node(), "authorised": auth["authorised"],
              "families": sorted(fams), "reasons": sorted(reasons), "executed": bool(execute), "would_remove_files": would_files, "would_free_bytes": would_bytes, "would_remove_set_sha256": set_sha, "omissions_sha256": body.get("omissions_sha256"), "skipped": skipped,
              "removed": [], "freed_bytes": 0, "journal": journal}
    if not execute:
        report["not_read_by_the_reference_scan"] = {k: body.get(k) for k in ("skipped_directories", "broken_links", "scan_errors")}    # what accepted_omissions_sha256 accepts
        report["would_remove"] = [{"path": f["path"], "allocated": f["allocated"], "family": name, "reason": f["reason"], "run_kept_checkpoint": anchors[f["run"]]["path"]} for name, f, _, anchors in eligible]
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return report
    if not body.get("omissions_sha256") or auth.get("accepted_omissions_sha256") != body["omissions_sha256"]:
        raise SystemExit(f"the authorisation must accept what the reference scan did not read (accepted_omissions_sha256 = {body.get('omissions_sha256')}): "
                         "the unreadable records and directories, the links not walked and the skipped data / package directories listed in the manifest")
    if body.get("scan_errors") is None or body["scan_errors"]:
        raise SystemExit(f"the manifest's reference scan could not read {len(body.get('scan_errors') or [])} record(s), directories or links (scan_errors): "
                         "no authorisation waives that — make them readable or take their root out deliberately, and make a new manifest")
    locks = _QueueLocks(queue_files, 60.0)
    try:
        locks.__enter__()                                    # held to the end: nothing can be queued, released or STARTED during the execution
    except (TimeoutError, OSError) as exc:
        raise SystemExit(f"{exc}: nothing removed")
    try:
        running = running_entries(queue_files)
        if running is None or running:
            raise SystemExit(f"queue entries are RUNNING ({running}): the removal runs only on a quiet machine — a running job may write records that this run cannot see")
        if auth.get("expected_files") != would_files or auth.get("expected_bytes") != would_bytes or auth.get("expected_set_sha256") != set_sha:
            raise SystemExit(f"the removable set is {would_files} files / {would_bytes} bytes / set {set_sha[:12]}, the authorisation expects {auth.get('expected_files')} / {auth.get('expected_bytes')} / "
                             f"{str(auth.get('expected_set_sha256'))[:12]}: run the dry run again and have THAT approved")
        # the dependency picture is recomputed NOW from the manifest's own inputs: a record, a link or a milestone written
        # since the dry run may keep a file that was removable then. Any difference refuses the whole run.
        now = decisions_now(body, sorted(fams))
        if now.get("__scan_errors__") is None or now["__scan_errors__"]:
            raise SystemExit(f"the reference scan cannot read some records, directories or links NOW ({(now.get('__scan_errors__') or ['unknown'])[:3]}): nothing removed")
        if now.get("__omissions_sha256__") != body["omissions_sha256"]:
            raise SystemExit("the reference scan leaves out other records or directories now than when the manifest was made: make a new manifest and have its dry run approved")
        stale = sorted(f["path"] for _, f, _, _ in eligible if now.get(f["path"]) != ("REMOVE", f["reason"]))
        if stale:
            raise SystemExit(f"{len(stale)} file(s) of the approved set are no longer removable by the current records, links and milestones (e.g. {stale[:3]}): make a new manifest and have its dry run approved")
        jf = open(journal, "a", encoding="utf-8")

        class JournalError(Exception):
            pass

        def log(rec):
            try:
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n"); jf.flush(); os.fsync(jf.fileno())
            except OSError as exc:                               # ANY journal failure ends the run: nothing more is removed
                raise JournalError(f"{type(exc).__name__}: {exc}") from exc
        try:
            log({"event": "start", "manifest_sha256": digest, "authorised": auth["authorised"], "files": would_files, "bytes": would_bytes, "set_sha256": set_sha, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            for name, f, root, anchors in eligible:
                p, gone = f["path"], False
                try:
                    why, before = check(f, root, anchors)
                    if why:
                        skipped.append({"path": p, "why": why}); log({"event": "skipped", "path": p, "why": why}); continue
                    h = hasher(p)
                    if True:                                         # (the queue locks are held for the whole execution, above)
                        why, after = check(f, root, anchors)         # everything again: the hash took time
                        if why or after != before:
                            w = why or "changed while it was hashed"
                            skipped.append({"path": p, "why": w}); log({"event": "skipped", "path": p, "why": w}); continue
                        rec = {"path": p, "allocated": f["allocated"], "bytes": f["bytes"], "sha256": h, "family": name, "reason": f["reason"], "run_kept_checkpoint": anchors[f["run"]]["path"]}
                        # the directory is held open and compared; the file is first RENAMED inside it to a private name
                        # (atomic), the renamed file is checked to be the very inode that was hashed, and only then is it
                        # unlinked. A parent swapped for a link cannot redirect this, and a file put under the old name in
                        # the last instant is never the one removed: if the renamed file is not ours it is renamed back.
                        base = os.path.basename(p)
                        dfd = os.open(os.path.dirname(p), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
                        try:
                            dst = os.fstat(dfd)
                            want = os.stat(os.path.dirname(os.path.normpath(p)), follow_symlinks=False)
                            if (dst.st_dev, dst.st_ino) != (want.st_dev, want.st_ino) or os.path.realpath(p) != os.path.normpath(p):
                                skipped.append({"path": p, "why": "its directory changed at the last check"}); log({"event": "skipped", "path": p, "why": "its directory changed at the last check"}); continue
                            private = f".upb-prune-{os.getpid()}-{h[:16]}.removing"
                            log({"event": "removing", **rec, "private_name": private})    # the tombstone is on disk BEFORE anything is touched
                            try:
                                _move_noreplace(dfd, base, private)                       # never onto an existing name
                            except FileExistsError:
                                skipped.append({"path": p, "why": "its private name exists already: nothing moved"}); log({"event": "skipped", "path": p, "why": "private name exists"}); continue
                            got = os.stat(private, dir_fd=dfd, follow_symlinks=False)
                            if (got.st_dev, got.st_ino, got.st_size, got.st_mtime_ns, got.st_nlink) != before:
                                try:                                                      # not the file that was hashed: back under its name, unless a file has taken that name meanwhile
                                    _move_noreplace(dfd, private, base)
                                    w = "another file was under this name at the last instant: restored"
                                except FileExistsError:
                                    w = f"another file was under this name at the last instant and the name was taken again: it is left as {private}, nothing overwritten"
                                skipped.append({"path": p, "why": w}); log({"event": "restored", "path": p, "why": w}); continue
                            held = os.open(private, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)   # the inode itself, whatever happens to the name
                            try:
                                hs = os.fstat(held)
                                if (hs.st_dev, hs.st_ino, hs.st_size, hs.st_mtime_ns, hs.st_nlink) != before:
                                    skipped.append({"path": p, "why": f"the private name no longer holds the hashed file: left as {private}"}); log({"event": "skipped", "path": p, "why": "private name changed"}); continue
                                rec["allocated"] = hs.st_blocks * 512
                                os.unlink(private, dir_fd=dfd)
                                if os.fstat(held).st_nlink != 0:                          # the name was swapped in the last microseconds: the hashed file still exists, something else went
                                    report["wrong_file_removed"] = {"path": p, "private_name": private}
                                    log({"event": "WRONG-FILE-REMOVED", "path": p, "private_name": private})
                                    raise JournalError("the private name was replaced between its check and the unlink: stopped")
                            finally:
                                os.close(held)
                            gone = True
                            report["removed"].append(rec); report["freed_bytes"] += rec["allocated"]      # it is gone: recorded whatever happens to the journal next
                            try:
                                os.fsync(dfd)                        # the directory entry's removal is on disk
                            except OSError:
                                rec["directory_sync_failed"] = True  # removed, but its durability across a power cut is not confirmed
                        finally:
                            os.close(dfd)
                    log({"event": "removed", "path": p})
                except TimeoutError as exc:
                    skipped.append({"path": p, "why": str(exc)}); log({"event": "skipped", "path": p, "why": str(exc)})
                except OSError as exc:
                    if not gone:
                        skipped.append({"path": p, "why": f"error: {type(exc).__name__}: {exc}"})
                    log({"event": "error", "path": p, "error": f"{type(exc).__name__}: {exc}"})
            # what cannot be PREVENTED without every writer honouring a lock is at least SEEN: the decisions are computed
            # once more after the run; a removed file that a record, link or milestone written DURING the run now names is
            # reported (the journal holds its hash)
            if report["removed"]:
                run_of = {f["path"]: f["run"] for _, f, _, _ in eligible}
                report["named_during_the_run"] = named_now(body, [{"path": r["path"], "run": run_of[r["path"]]} for r in report["removed"]])
            log({"event": "end", "removed": len(report["removed"]), "freed_bytes": report["freed_bytes"], "named_during_the_run": report.get("named_during_the_run", []), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        except JournalError as exc:                              # stop at once; the report still says what was removed
            report["journal_failed"] = str(exc)
        finally:
            try:
                jf.close()
            except OSError:
                pass
    finally:
        locks.__exit__(None, None, None)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return report


def manifest_of(root: str) -> dict:
    """Every entry under root: regular files (size, sha256; a hardlinked file under each of its names), symbolic
    links (their target, never followed) and directories (so that an empty one is not lost)."""
    files, links, dirs = [], [], []
    for d, subdirs, names in sorted(os.walk(root)):
        rel = os.path.relpath(d, root)
        if rel != ".":
            dirs.append(rel)
        for n in sorted(names + [x for x in subdirs if os.path.islink(os.path.join(d, x))]):
            p = os.path.join(d, n)
            if os.path.islink(p):
                links.append({"path": os.path.relpath(p, root), "target": os.readlink(p)})
            elif os.path.isfile(p):
                files.append({"path": os.path.relpath(p, root), "bytes": os.path.getsize(p), "sha256": sha256_file(p)})
    return {"files": files, "links": links, "dirs": sorted(dirs)}


def compare_manifests(a: dict, b: dict) -> dict:
    """Does copy B hold everything of tree A? Files are matched by relative path; equal = same size AND same sha256.
    COMPLETE only when no file of A is missing or different in B (files only B has are reported, not an error).
    A manifest without hashes proves nothing: an entry without sha256 on either side counts as different."""
    fa, fb = {f["path"]: f for f in a["files"]}, {f["path"]: f for f in b["files"]}
    missing = sorted(p for p in fa if p not in fb)
    different = sorted(p for p in fa if p in fb and not (fa[p].get("sha256") and fa[p].get("sha256") == fb[p].get("sha256") and fa[p]["bytes"] == fb[p]["bytes"]))
    la, lb = {x["path"]: x["target"] for x in a.get("links", [])}, {x["path"]: x["target"] for x in b.get("links", [])}
    links = sorted(p for p in la if lb.get(p) != la[p])
    return {"schema": "upb-storage-compare/1", "status": "COMPLETE" if fa and not missing and not different and not links else "FAILED", "files_in_a": len(fa), "equal": len(fa) - len(missing) - len(different),
            "bytes_equal": sum(fa[p]["bytes"] for p in fa if p not in missing and p not in different), "missing_in_b": missing[:200], "missing_count": len(missing),
            "different": different[:200], "different_count": len(different), "links_missing_or_different": links[:200], "only_in_b": len([p for p in fb if p not in fa])}


def archive(root: str, out: str) -> dict:
    """Manifest, then tar + zstd written by this process (every regular file as a regular member, so a hardlinked
    file is stored under each name), verified from the .part file BEFORE it gets its final name."""
    if os.path.exists(out) or os.path.exists(out + ".manifest.json"):
        raise SystemExit(f"{out} or its manifest exists")
    root = os.path.abspath(root)
    top = os.path.basename(root)
    man = manifest_of(root)
    write_json(out + ".manifest.json", {"schema": "upb-storage-archive/2", "root": root, **man})
    with open(out + ".part", "wb") as f:
        z = subprocess.Popen(["zstd", "-q", "-T2", "-10", "-c"], stdin=subprocess.PIPE, stdout=f)
        try:
            with tarfile.open(fileobj=z.stdin, mode="w|") as t:
                for d in man["dirs"]:
                    ti = tarfile.TarInfo(os.path.join(top, d)); ti.type = tarfile.DIRTYPE; ti.mode = 0o755
                    t.addfile(ti)
                for ln in man["links"]:
                    ti = tarfile.TarInfo(os.path.join(top, ln["path"])); ti.type = tarfile.SYMTYPE; ti.linkname = ln["target"]
                    t.addfile(ti)
                for m in man["files"]:
                    src = os.path.join(root, m["path"])
                    ti = t.gettarinfo(src, arcname=os.path.join(top, m["path"]))
                    ti.type, ti.linkname, ti.size = tarfile.REGTYPE, "", os.path.getsize(src)
                    with open(src, "rb") as fh:
                        t.addfile(ti, fh)
        finally:
            z.stdin.close()
            rc = z.wait()
    if rc != 0:
        raise SystemExit("zstd failed: the partial archive is left as .part")
    rep = verify(out + ".part", out + ".manifest.json")
    if rep["status"] != "COMPLETE":
        return {**rep, "archive": os.path.abspath(out + ".part"), "note": "verification failed: the file keeps its .part name"}
    os.replace(out + ".part", out)
    return {**rep, "archive": os.path.abspath(out), "source_bytes": sum(m["bytes"] for m in man["files"]), "archive_bytes": os.path.getsize(out)}


def verify(arch: str, manifest: str | None = None) -> dict:
    """Stream the archive and compare EVERY member with the manifest: regular files by name, size and sha256, links
    by target, directories by name; a member outside the archive's top directory, of another type, or not in the
    manifest fails; so does a manifest entry that is not in the archive, and a stream that ends early. A clean exit
    of the compressor is not a verification."""
    man = json.load(open(manifest or arch + ".manifest.json", encoding="utf-8"))
    files = {m["path"]: m for m in man["files"]}
    links = {m["path"]: m["target"] for m in man.get("links", [])}
    dirs = set(man.get("dirs", []))
    top = os.path.basename(man["root"])
    seen, bad, error = set(), [], None
    z = subprocess.Popen(["zstd", "-q", "-d", "-c", arch], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        with tarfile.open(fileobj=z.stdout, mode="r|") as t:
            for m in t:
                name = os.path.normpath(m.name)
                rel = os.path.relpath(name, top)
                if name != top and (rel.startswith("..") or os.path.isabs(name)):
                    bad.append(m.name); continue
                if name == top and m.isdir():
                    continue
                if m.isreg():
                    h, f = hashlib.sha256(), t.extractfile(m)
                    for b in iter(lambda: f.read(1 << 22), b""):
                        h.update(b)
                    w = files.get(rel)
                    if w is None or w["bytes"] != m.size or w["sha256"] != h.hexdigest():
                        bad.append(rel)
                elif m.issym():
                    if links.get(rel) != m.linkname:
                        bad.append(rel)
                elif m.isdir():
                    if rel not in dirs:
                        bad.append(rel)
                else:
                    bad.append(rel)
                seen.add(rel)
        while z.stdout.read(1 << 20):                              # drain: nothing may follow, and the compressor must end by itself
            pass
    except (tarfile.TarError, EOFError, OSError) as e:
        error = repr(e)[:200]
    finally:
        if z.poll() is None and error:
            z.kill()
        rc = z.wait()
    missing = sorted((set(files) | set(links) | dirs) - seen)
    ok = rc == 0 and error is None and not bad and not missing
    return {"schema": "upb-storage-archive-verify/2", "archive": os.path.abspath(arch), "status": "COMPLETE" if ok else "FAILED", "files": len(files), "links": len(links), "dirs": len(dirs),
            "differing": bad[:20], "missing": missing[:20], "error": error}


def guard(path: str, need_gb: float, reserve_gb: float, warn_gb: float) -> dict:
    import math
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in (need_gb, reserve_gb, warn_gb)):
        raise SystemExit("need, reserve and warning must be finite numbers that are not negative")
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
        print(json.dumps({"groups": len(g), "reclaimable_gib": round(sum(sum(sorted(x["allocated"])[:-1]) for x in g) / 2 ** 30, 1)}))
    elif cmd == "propose":
        items = propose(json.load(open(a[0]))["files"], json.load(open(a[1]))["groups"])
        write_json(a[2], {"schema": "upb-storage-proposal/1", "items": items, "allocated_gib": round(sum(i["allocated"] for i in items) / 2 ** 30, 1)})
        print(json.dumps({"items": len(items), "allocated_gib": round(sum(i["allocated"] for i in items) / 2 ** 30, 1)}))
    elif cmd == "prune":
        if len(a) != 5:
            raise SystemExit("usage: prune PROPOSAL AUTHORISATION.json REFS.json POLICY.json OUT.json")
        if os.path.exists(a[4]):
            raise SystemExit(f"{a[4]} exists")
        pol = json.load(open(a[3]))
        rep = prune(a[0], json.load(open(a[1])), json.load(open(a[2])), pol.get("protected") or [], rules=pol.get("rules") or [])
        write_json(a[4], rep)
        print(json.dumps({"removed": len(rep["removed"]), "skipped": len(rep["skipped"]), "freed_gib": round(rep["freed_bytes"] / 2 ** 30, 2)}))
    elif cmd == "archive":
        rep = archive(a[0], a[1]); print(json.dumps(rep)); return 0 if rep["status"] == "COMPLETE" else 4
    elif cmd == "verify":
        rep = verify(a[0]); print(json.dumps(rep)); return 0 if rep["status"] == "COMPLETE" else 4
    elif cmd == "prune-manifest":       # prune-manifest MANIFEST AUTHORISATION.json POLICY.json OUT.json QUEUE.json [...] [--execute]
        ex = "--execute" in a
        a = [x for x in a if x != "--execute"]
        if len(a) < 5 or os.path.exists(a[3]) or os.path.exists(a[3] + ".journal.jsonl"):
            raise SystemExit("usage: prune-manifest MANIFEST AUTHORISATION.json POLICY.json OUT.json QUEUE.json [QUEUE.json ...] [--execute]   (OUT and OUT.journal.jsonl must not exist; without --execute nothing is removed)")
        rep = prune_manifest(a[0], json.load(open(a[1])), json.load(open(a[2])).get("protected") or [], a[4:], execute=ex, journal=(a[3] + ".journal.jsonl") if ex else None)
        write_json(a[3], rep)
        print(json.dumps({"executed": rep["executed"], "journal_failed": rep.get("journal_failed"), "would_remove_files": rep["would_remove_files"], "would_free_bytes": rep["would_free_bytes"], "would_free_gib": round(rep["would_free_bytes"] / 2 ** 30, 2), "would_remove_set_sha256": rep["would_remove_set_sha256"],
                          "removed": len(rep["removed"]), "freed_gib": round(rep["freed_bytes"] / 2 ** 30, 2), "skipped": len(rep["skipped"])}))
        if rep.get("journal_failed"):
            return 5                                          # a halted run is not a clean one
    elif cmd == "manifest":                                   # manifest ROOT OUT.json: every file with size and sha256 (cache-neutral read)
        if len(a) != 2 or os.path.exists(a[1]):
            raise SystemExit("usage: manifest ROOT OUT.json (OUT must not exist)")
        m = manifest_of(a[0])
        write_json(a[1], {"schema": "upb-storage-manifest/1", "root": os.path.abspath(a[0]), "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **m})
        print(json.dumps({"files": len(m["files"]), "bytes": sum(f["bytes"] for f in m["files"]), "links": len(m["links"])}))
    elif cmd == "compare":                                    # compare A.json B.json OUT.json: does B hold everything of A?
        if len(a) != 3 or os.path.exists(a[2]):
            raise SystemExit("usage: compare A.json B.json OUT.json (OUT must not exist)")
        rep = compare_manifests(json.load(open(a[0])), json.load(open(a[1])))
        write_json(a[2], rep); print(json.dumps({k: rep[k] for k in ("status", "files_in_a", "equal", "missing_count", "different_count", "only_in_b")}))
        return 0 if rep["status"] == "COMPLETE" else 4
    elif cmd == "guard":
        rep = guard(opt(a, "--path", os.path.expanduser("~")), float(a[1]), opt(a, "--reserve", 150.0), opt(a, "--warn", 350.0))
        write_json(a[0], rep); print(json.dumps(rep)); return 4 if rep["status"] == "FAILED" else 0
    else:
        print(__doc__); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

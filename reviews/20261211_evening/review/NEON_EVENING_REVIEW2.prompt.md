Independent review of four pieces of code written tonight for a research campaign on two lab GPU machines. Do not call any tool or command: everything is inlined below; answer from this text only. Be adversarial; say plainly when a file is clean. Output: numbered findings with severity (BLOCKER / HIGH / MEDIUM / LOW), file and function, a concrete failing scenario (inputs -> wrong behaviour) and the minimal fix; then a verdict per file.

1. tools/storage/lifecycle.py (+ tests, policy, docs/storage.md): storage lifecycle tool. The dangerous command is `prune`. Look for ANY way a file that is protected, referenced by a pending or running job, unique, or changed since the proposal could be removed; ways the dependency detection (`collect_refs`, `referenced`, the path regular expression) misses a reference (relative paths, paths with spaces or non-ASCII characters, symlinks, a parent named only by its directory, hardlinks: removing one name of a hardlinked file whose other name is referenced); glob semantics of `match` (fnmatch `*` crosses `/`); duplicate detection (same inode, sparse files, files changing during the scan); whether `propose` can pick as "retained" a copy that is itself proposed; archive verification (a member outside the manifest, a truncated stream, symlinks, an empty directory); the free-space guard. State whether the tests really exercise the destructive paths.
2. tools/coordinator/broker.py and tick.sh (+ tests): the only path by which an unattended LLM agent may add or hold queue entries. Look for: releasing an entry of an unapproved or edited plan; approval-file parsing tricks; an entry that bypasses the budget guard (the check is a substring test on its command); race between the status read and qadd; a refusal that still changes something; tick.sh: a failure path that neither counts nor pauses, a digest that changes on every tick (so it never skips) or never changes, the lock, `set -u` traps, the daily cap. The documented limit (same Unix user: not an access control) is known; do not report it again, but say what minimal OS-level measure would make it one.
3. experiments/r9/next/eos_label_dump.py (+ tests, with eos_replay.label_item inlined): labels of head-silenced end-of-speech dumps (every item ran to the frame cap, so the audio holds the text and then babble). Look at `align_last` (is the content end really the end of the last expected phone; what if the last phone also occurs earlier in the text, or in the babble; the cost of the alignment up to that point), `energy_end`, `label`, and whether a cut or garbled item can get a confident label. The labels train a stop head: a label that is too early teaches truncation.
4. experiments/r9/next/make_night5_entries.py (+ tests, NIGHT_PLAN.md): queue entries of tonight's chain. Look for an entry that can run without its release condition, a training arm on a parent that did not finish, a failure that blocks the whole lane, a fetch that waits for hours in the middle of a lane, wrong option strings (held-out segment lists and twin-pair lists must agree), and reading rules in NIGHT_PLAN.md that would let a result be over-read.


===== FILE: tools/storage/lifecycle.py =====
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


===== FILE: tests/test_storage_lifecycle.py =====
"""Storage lifecycle tool on synthetic directories: what may be proposed, what the prune refuses, archive
verification. Destructive paths are exercised only under pytest's temporary directory (pure Python + tar/zstd)."""
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lifecycle", ROOT / "tools" / "storage" / "lifecycle.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)


def world(tmp):
    """runs/A (a parent, protected), runs/B (its exact copy elsewhere), cache/x (rebuildable), smoke/s (rebuildable
    but still named by a pending entry), misc/u (no rule), runs/C hardlinked to A."""
    for d in ("runs/A", "runs/B", "cache", "smoke", "misc", "runs/C", "q"):
        (tmp / d).mkdir(parents=True)
    (tmp / "runs/A/ck.pt").write_bytes(b"P" * 5000)
    (tmp / "runs/B/ck.pt").write_bytes(b"P" * 5000)
    os.link(tmp / "runs/A/ck.pt", tmp / "runs/C/ck.pt")
    (tmp / "cache/x.bin").write_bytes(b"c" * 3000)
    (tmp / "smoke/s.pt").write_bytes(b"s" * 2000)
    (tmp / "misc/u.dat").write_bytes(b"u" * 1000)
    queue = [{"id": "E1", "status": "PENDING", "command": f"run --parent {tmp}/smoke/s.pt"}, {"id": "E0", "status": "PASS", "command": f"x {tmp}/misc/u.dat"}]
    (tmp / "q/queue.json").write_text(json.dumps(queue))
    policy = {"protected": [f"{tmp}/runs/A/*"],
              "rules": [{"class": "REDUNDANT", "glob": [f"{tmp}/runs/B/*"], "reason": "copy of a parent"},
                        {"class": "REBUILDABLE", "glob": [f"{tmp}/cache/*", f"{tmp}/smoke/*"], "reason": "cache"},
                        {"class": "RECENT", "glob": [f"{tmp}/runs/*"], "reason": "campaign"}]}
    L.inventory(str(tmp), str(tmp / "inv.jsonl"), min_mb=0)
    recs = [r for r in L.read_inventory(str(tmp / "inv.jsonl")) if "/inv.jsonl" not in r["path"] and "/q/" not in r["path"]]
    refs = L.collect_refs([str(tmp / "q")])
    return recs, policy, refs


def by(classified):
    return {os.path.relpath(r["path"], os.path.commonpath([x["path"] for x in classified])): r for r in classified}


def test_classes_fail_closed(tmp_path):
    recs, policy, refs = world(tmp_path)
    c = by(L.classify(recs, policy, refs))
    assert c["runs/A/ck.pt"]["class"] == "PROTECTED" and c["runs/B/ck.pt"]["class"] == "REDUNDANT" and c["cache/x.bin"]["class"] == "REBUILDABLE"
    assert c["smoke/s.pt"]["class"] == "ACTIVE"                      # a pending entry names it, whatever the rule says
    assert c["misc/u.dat"]["class"] == "UNKNOWN" and c["runs/C/ck.pt"]["class"] == "RECENT"
    with pytest.raises(SystemExit):
        L.classify(recs, {"rules": [{"class": "OLD", "glob": ["*"]}]}, refs)


def test_duplicates_are_by_content_and_hardlinks_are_one_file(tmp_path):
    recs, _, _ = world(tmp_path)
    (tmp_path / "runs/B/other.pt").write_bytes(b"Q" * 5000)          # same size, other content
    L.inventory(str(tmp_path / "runs"), str(tmp_path / "inv2.jsonl"), min_mb=0)
    g = L.duplicates(L.read_inventory(str(tmp_path / "inv2.jsonl")), 1)
    assert len(g) == 1 and g[0]["sha256"] == hashlib.sha256(b"P" * 5000).hexdigest()
    assert sorted(len(c) for c in g[0]["copies"]) == [1, 2]          # the hardlinked pair is ONE copy with two names


def proposal(tmp, extra_refs=None):
    recs, policy, refs = world(tmp)
    refs = {**refs, **(extra_refs or {})}
    cl = L.classify(recs, policy, refs)
    items = L.propose(cl, L.duplicates(recs, 1))
    p = tmp / "proposal.json"
    p.write_text(json.dumps({"items": items}))
    auth = {"proposal_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "classes": ["REBUILDABLE", "REDUNDANT"], "authorised": "test", "mode": "delete"}
    return items, p, auth, refs, policy


def test_only_rebuildable_and_verified_redundant_files_are_proposed(tmp_path):
    items, *_ = proposal(tmp_path)
    got = {os.path.relpath(i["path"], tmp_path): i for i in items}
    assert set(got) == {"cache/x.bin", "runs/B/ck.pt"}
    assert got["runs/B/ck.pt"]["retained"].endswith(("runs/A/ck.pt", "runs/C/ck.pt")) and got["runs/B/ck.pt"]["sha256"]


def test_prune_needs_the_authorisation_of_this_exact_proposal(tmp_path):
    items, p, auth, refs, policy = proposal(tmp_path)
    for bad in ({**auth, "proposal_sha256": "0" * 64}, {**auth, "mode": "quarantine"}, {**auth, "authorised": " "}, {**auth, "classes": ["UNKNOWN"]}):
        with pytest.raises(SystemExit):
            L.prune(str(p), bad, refs, policy["protected"], is_open=set())
    assert (tmp_path / "cache/x.bin").exists() and (tmp_path / "runs/B/ck.pt").exists()
    rep = L.prune(str(p), auth, refs, policy["protected"], is_open=set())
    assert len(rep["removed"]) == 2 and not rep["skipped"] and not (tmp_path / "cache/x.bin").exists() and not (tmp_path / "runs/B/ck.pt").exists()
    assert (tmp_path / "runs/A/ck.pt").read_bytes() == b"P" * 5000 and (tmp_path / "smoke/s.pt").exists() and (tmp_path / "misc/u.dat").exists()


@pytest.mark.parametrize("case", ["changed", "referenced", "open", "copy_gone", "copy_differs", "protected", "class"])
def test_prune_rechecks_every_item_just_before_removing_it(tmp_path, case):
    items, p, auth, refs, policy = proposal(tmp_path)
    dup, cache = str(tmp_path / "runs/B/ck.pt"), str(tmp_path / "cache/x.bin")
    busy, protected = set(), list(policy["protected"])
    keep = next(i["retained"] for i in items if i["path"] == dup)
    if case == "changed":
        Path(cache).write_bytes(b"d" * 3000); os.utime(cache, (1, 1))
    elif case == "referenced":
        refs = {**refs, cache: "named", dup: "named"}
    elif case == "open":
        busy = {cache, dup}
    elif case == "copy_gone":
        for q in (tmp_path / "runs/A/ck.pt", tmp_path / "runs/C/ck.pt"):
            q.unlink()
    elif case == "copy_differs":
        Path(keep).write_bytes(b"X" * 5000)                           # written through the hardlink: both names of the kept copy change
    elif case == "protected":
        protected += [f"{tmp_path}/cache/*", f"{tmp_path}/runs/B/*"]
    elif case == "class":
        auth = {**auth, "classes": []}
    rep = L.prune(str(p), auth, refs, protected, is_open=busy)
    survivors = {"changed": [cache], "copy_gone": [dup], "copy_differs": [dup]}.get(case, [cache, dup])
    for s in survivors:
        assert os.path.exists(s), (case, s)
    assert {x["path"] for x in rep["skipped"]} == set(survivors)


def test_an_archive_is_verified_member_by_member_and_a_damaged_one_fails(tmp_path):
    if not shutil.which("zstd"):
        pytest.skip("zstd not installed")
    src = tmp_path / "exp"; (src / "sub").mkdir(parents=True)
    (src / "a.txt").write_text("alpha\n" * 500); (src / "sub" / "b.bin").write_bytes(os.urandom(4096))
    rep = L.archive(str(src), str(tmp_path / "exp.tar.zst"))
    assert rep["status"] == "COMPLETE" and rep["files"] == 2 and (src / "a.txt").exists()          # the source is never touched
    man = tmp_path / "exp.tar.zst.manifest.json"
    body = json.loads(man.read_text()); body["files"][0]["sha256"] = "0" * 64
    man.write_text(json.dumps(body))
    assert L.verify(str(tmp_path / "exp.tar.zst"))["status"] == "FAILED"
    body["files"].append({"path": "never/there", "bytes": 1, "sha256": "1" * 64}); body["files"][0]["sha256"] = rep and L.sha256_file(str(src / body["files"][0]["path"]))
    man.write_text(json.dumps(body))
    assert L.verify(str(tmp_path / "exp.tar.zst"))["missing"] == ["never/there"]


def test_the_disk_guard_refuses_below_the_reserve(tmp_path):
    free = L.guard(str(tmp_path), 0, 0, 0)["free_gib"]
    assert L.guard(str(tmp_path), 0, free + 1, free + 2)["status"] == "FAILED"
    assert L.guard(str(tmp_path), 0, 0, free + 1)["status"] == "WARNING" and L.guard(str(tmp_path), 0, 0, 0)["status"] == "COMPLETE"


===== FILE: config/storage_policy.json =====
{
 "schema": "upb-storage-policy/1",
 "note": "First match wins after `protected`. A file no rule names is UNKNOWN and is never proposed. Age is not a criterion. REBUILDABLE is only for caches a tool refills by itself; failed attempts, smoke evidence and anything inside an evacuation or moved-aside tree are never rebuildable.",
 "thresholds_gib": {"healthy": 500, "warning": 350, "critical": 150},
 "protected": [
  "~/upb-remote-evacuation-20261129/*",
  "*/moved_aside/*", "*/_moved_aside/*", "*moved_aside*",
  "~/mynah-s2s-ml-archive/*",
  "~/fable-upb-staging/regression/upb_native_r9/runs/W2-*",
  "~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/W2-*",
  "~/fable-upb-staging/gap_cycle_*/runs/PARENT/*",
  "~/fable-upb-staging/regression/upb_native/english24l/*",
  "~/frankenstein-lab/afrique*",
  "~/fable-upb-staging/data/*", "~/fable-upb-staging/run/*", "~/disk/ft-audio/*",
  "~/fable-upb-staging/preserved_tmp_evidence_*",
  "~/fable-upb-staging/gap_cycle_*.failed_*", "~/fable-upb-staging/gap_cycle_*.superseded_*"
 ],
 "rules": [
  {"class": "REBUILDABLE", "glob": ["~/.cache/pip/*", "~/.cache/uv/*", "*/__pycache__/*", "*/.ruff_cache/*", "*/.pytest_cache/*"], "reason": "tool cache, refilled on use"},
  {"class": "RECENT", "glob": ["~/fable-upb-staging/regression/upb_native_r9/*", "~/fable-upb-staging/gap_cycle_*"], "reason": "current UPB campaign (R9 / R10): last, best and cited checkpoints, evidence"},
  {"class": "HISTORICAL", "glob": ["~/frankenstein-lab/phon/*", "~/disk/mix/*", "~/fable-upb-staging/regression/*", "~/fable-upb-staging/weekend/*", "~/fable-upb-staging/checkpoints/*"], "reason": "finished campaigns (phoneme TTS mixed / EU / AFR models, UPB before R9): owner decision per family"}
 ]
}


===== FILE: docs/storage.md =====
# Storage on the lab machines: retention classes, admission, maintenance

Two machines, one 3.75 TB filesystem each, no other data volume. They fill at the rate the running campaign writes
checkpoints (one full training state is about 5 GB; more than half of each disk is `.pt` files). The audit of
2026-12-10 (`reviews/20261210_storage_audit/`) holds the breakdown, the duplicates and the families; this page is the
standing policy and the procedure. Tool: `tools/storage/lifecycle.py` (standard library; tests
`tests/test_storage_lifecycle.py`). Policy file: `config/storage_policy.json`.

## Classes (one per file; age is never a criterion)

| class | what | may the tool propose its removal |
|---|---|---|
| ACTIVE | named by a queue entry that has not finished; full recovery state of a running job | never |
| RECENT | the current campaign: last, best and cited checkpoints, evidence | never |
| HISTORICAL | finished campaigns: compact inference artifacts, selected full states, evidence | never (owner decision per family, with a manifest) |
| PROTECTED | parents, releases, provenance and evacuation archives, moved-aside trees, datasets, failed attempts kept as evidence | never |
| REBUILDABLE | caches a tool refills by itself (`pip`, `uv`, `__pycache__`, linters) | yes, when no record names the file |
| REDUNDANT | an exact copy (full sha256, another inode) of a file that stays | yes, with the retained copy named and re-hashed |
| UNKNOWN | no rule names it, or a rule called it removable while a record still names it | never |

Raw and EMA weight sets are both kept wherever a comparison used them. A hardlinked file is one file. "Same name and
size" is not identity: only a full hash is.

## Thresholds (free space per machine, `config/storage_policy.json`)
Healthy at least 500 GiB; warning below 350 GiB; critical below 150 GiB or when the projected peak of the released
work does not fit. A stage is refused by the guard, never made to fit by deleting; a running job is never stopped
for a storage target. (On 2026-12-11 evening the machines were at 196 and 402 GiB: both below the warning line,
which is why the cleanup list below matters.)

## Admission (before releasing work)
1. `python3 tools/storage/lifecycle.py guard OUT.json NEED_GIB` — exit 4 below the reserve. NEED = the entries' own
   bytes: a parent of 8,000 steps keeps five full states (about 25 GiB), an acquisition arm one (5 GiB), a panel
   readout about 0.3 GiB, an EOS dump of 400 items about 1 GiB.
2. The parent wrappers already refuse to start below need + 100 GiB. Generated entries do not yet carry
   `expected_bytes`: until they do, compute the sum by hand and write it in the plan of the night.

## Checkpoints at the source
Decided 2026-12-10 for the acquisition trainer: final state only for short arms (no step 0, no intermediate), rolling
recovery state every 250 steps replaced atomically for parents. Still a PROPOSAL, not implemented (needs a new pinned
trainer revision and its review; the contract of running jobs is not changed): a light snapshot type (raw + EMA
weights + encoder, no optimiser) for evaluation and as a parent, beside the full resumable state
(`reviews/20261210_storage_audit/CHECKPOINT_LIFECYCLE_PROPOSAL.md`, steps 1-4). Pruning never races a reader: an
artifact is removed only when no unfinished entry and no record names it (`refs`), and only from a proposal.

## Maintenance procedure (low priority I/O, at a safe boundary: no parent being written)
```
T=~/upb/tools/storage/lifecycle.py; O=~/storage_audit_YYYYMMDD; mkdir -p $O
ionice -c3 nice -n 19 python3 $T inventory $HOME $O/inventory.jsonl --min-mb 50
python3 $T refs $O/refs.json QUEUE_FILES...                # what is still named, and by a live entry
python3 $T classify $O/inventory.jsonl ~/upb/config/storage_policy.json $O/refs.json $O/classified.json
ionice -c3 nice -n 19 python3 $T duplicates $O/inventory.jsonl $O/duplicates.json --min-mb 1000
python3 $T propose $O/classified.json $O/duplicates.json $O/proposal.json
```
Bulk hashing (`duplicates`, `archive`, `verify`) reads hundreds of GB: the tool advises each file out of the page
cache as it reads, and the page-cache guard of the campaign tree (`cache_guard.sh`) must be running; even so, do not
start it while a GPU entry is about to load a model if free memory is already low (2026-12-11: a first version
without this filled the cache and one queue entry failed at model load with a CUDA out-of-memory error).

Read the proposal. Removal needs an authorisation file written by a person for that exact proposal
(`{"proposal_sha256", "classes", "authorised", "mode": "delete"}`); `prune` then re-checks every item just before
removing it (unchanged, not referenced, not open, its retained copy present with the same hash) and writes what it
did. An archive (`archive DIR OUT.tar.zst`) is verified member by member against its manifest; an original is never
removed because the archive command exited 0 — only after `verify` says COMPLETE and a restore of a sample was read.

## What needs the owner (the tool never proposes these)
Historical scientific checkpoints, unique experiment artifacts, whole experiment directories, anything inside an
evacuation or moved-aside tree, the 5 % root reserve of the filesystems. The list with sizes, hashes and what would
remain is prepared per family in `reviews/<date>_storage*/` and executed only on a written GO.


===== FILE: tools/coordinator/broker.py =====
#!/usr/bin/env python3
"""Deterministic broker between a research agent and the lab queues. Not an agent: it decides nothing scientific.
It is the ONLY path by which an unattended agent may change a queue, and it changes it in three ways only:

  status  OUT.json                    both queues (the peer's from a FRESH snapshot), budget, free disk, heartbeat
  release PLAN.json ID [ID...]        add entries of an APPROVED plan to this machine's queue (qadd), after the budget
                                      and disk guards pass for the sum of their estimates; entries keep the status
                                      the plan gives them (a ledger-held entry stays HELD: its gate releases it)
  hold    REASON ID [ID...]           put PENDING entries back on HELD (qhold): always allowed

Refusals (exit 4, nothing changed): a plan whose sha256 is not in the approvals file; an id that is not in the plan
or already in a queue; a peer snapshot older than the limit or unreadable; a budget or disk guard that does not
pass; a pause file. Every call appends one line to the broker log, refused or not.

Configuration: a JSON file given by UPB_BROKER_CONFIG (default ~/upb-broker/config.json):
  {"queue", "peer_snapshot", "peer_snapshot_time", "peer_refresh": [command...], "budget_guard", "qadd", "qhold",
   "approvals", "log", "pause_file", "heartbeat", "ceiling_h", "prefix", "disk_path", "disk_reserve_gib",
   "max_snapshot_age_s"}
A plan: {"schema": "upb-broker-plan/1", "title", "entries": [queue entries, each with "id", "status",
"estimate_h" (GPU-hours, 0 for CPU), "expected_gib"]}. The approvals file holds one line per approved plan:
"<sha256>  <who, when>"; it is written by the owner, never by the broker.

Limit, stated plainly: the broker and the agent run as the same user, so nothing but the agent's own sandbox stops
it from editing a queue file directly. The broker makes the allowed path explicit, checked and logged; it is not an
access control. Do not call the result unattended autonomy until a run of several days has shown it."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

FINAL = ("PASS", "FAIL", "FAILED", "INCONCLUSIVE", "BLOCKED", "SKIPPED")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def approved(plan_sha: str, approvals_text: str) -> str | None:
    """The approval line's author for this plan, or None. A line is '<sha256>  <who, when>'; '#' starts a comment."""
    for line in approvals_text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and not line.lstrip().startswith("#") and parts[0] == plan_sha and parts[1].strip():
            return parts[1].strip()
    return None


def select(plan: dict, ids: list[str], queued: set[str]) -> tuple[list[dict], list[str]]:
    """Entries of the plan to add, in the plan's order, and the reasons to refuse the whole call."""
    problems = []
    if plan.get("schema") != "upb-broker-plan/1" or not isinstance(plan.get("entries"), list):
        return [], ["not a upb-broker-plan/1"]
    by = {e.get("id"): e for e in plan["entries"]}
    if len(by) != len(plan["entries"]) or None in by:
        problems.append("the plan has entries without an id or with a repeated id")
    for i in ids:
        if i not in by:
            problems.append(f"{i} is not in the plan")
        elif i in queued:
            problems.append(f"{i} is already in a queue")
    chosen = [e for e in plan["entries"] if e.get("id") in ids]
    known = queued | set(ids)
    for e in chosen:
        if e.get("status") not in ("PENDING", "HELD"):
            problems.append(f"{e['id']}: status {e.get('status')} (a plan entry is PENDING or HELD)")
        if not isinstance(e.get("estimate_h"), (int, float)) or e["estimate_h"] < 0 or not isinstance(e.get("expected_gib"), (int, float)) or e["expected_gib"] < 0:
            problems.append(f"{e['id']}: no estimate_h / expected_gib")
            continue
        if not isinstance(e.get("command"), str) or not e.get("result_file"):
            problems.append(f"{e['id']}: no command or result file")
        elif e["estimate_h"] > 0 and "budget_guard.py" not in e["command"] and "budget_guard.py" not in str(e.get("preflight", "")) and not e["id"].endswith("-GATE"):
            problems.append(f"{e['id']}: a GPU entry whose own command does not run the budget guard")
        for d in e.get("depends") or []:
            if d not in known:
                problems.append(f"{e['id']}: unknown dependency {d}")
    return chosen, problems


def decide(chosen: list[dict], budget: dict, free_gib: float, reserve_gib: float, snapshot_age_s: float | None, max_age_s: float, paused: bool) -> list[str]:
    """Reasons to refuse a release (empty = go). `budget` is the budget guard's own output for the sum of estimates."""
    r = []
    if paused:
        r.append("pause file present")
    if snapshot_age_s is None or snapshot_age_s > max_age_s:
        r.append(f"peer snapshot age {snapshot_age_s} s (limit {max_age_s})")
    if budget.get("status") != "COMPLETE":
        r.append(f"budget guard {budget.get('status')}: used {budget.get('used_h')} + {budget.get('stage_estimate_h')} of {budget.get('ceiling_h')}")
    need = sum(e["expected_gib"] for e in chosen)
    if free_gib - need < reserve_gib:
        r.append(f"disk: {free_gib:.0f} GiB free, {need:.0f} needed, reserve {reserve_gib:.0f}")
    return r


def log(cfg: dict, record: dict) -> None:
    os.makedirs(os.path.dirname(cfg["log"]), exist_ok=True)
    with open(cfg["log"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": now(), **record}, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())


def run(cmd: list[str], stdin: str | None = None, timeout: int = 300) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-2000:]
    except (OSError, subprocess.TimeoutExpired) as e:
        return 99, repr(e)


def snapshot_age(cfg: dict) -> float | None:
    try:
        return max(0.0, time.time() - float(open(cfg["peer_snapshot_time"]).read().split()[0]))
    except (OSError, ValueError, IndexError):
        return None


def queue_ids(path: str) -> list[dict]:
    q = json.load(open(path, encoding="utf-8"))
    if not isinstance(q, list):
        raise ValueError(f"{path} is not a queue")
    return q


def budget(cfg: dict, estimate: float, out: str) -> dict:
    rc, txt = run(["python3", cfg["budget_guard"], out, str(cfg["ceiling_h"]), str(estimate), cfg["prefix"], cfg["queue"], cfg["peer_snapshot"]])
    try:
        return json.load(open(out))
    except (OSError, ValueError):
        return {"status": "UNREADABLE", "detail": txt[-300:], "rc": rc}


def free_gib(path: str) -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2 ** 30


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("status", "release", "hold"):
        print(__doc__); return 2
    cfg = json.load(open(os.environ.get("UPB_BROKER_CONFIG", os.path.expanduser("~/upb-broker/config.json"))))
    cmd = argv[0]
    os.makedirs(os.path.dirname(cfg["log"]), exist_ok=True)
    if cmd == "hold":
        reason, ids = argv[1], argv[2:]
        rc, txt = run(["python3", cfg["qhold"], cfg["queue"], f"BROKER: {reason}", *ids])
        log(cfg, {"command": "hold", "ids": ids, "reason": reason, "rc": rc, "output": txt[-300:]})
        print(txt); return 0 if rc == 0 else 4
    if cfg.get("peer_refresh"):
        run(list(cfg["peer_refresh"]), timeout=180)                # a failed refresh shows as an old snapshot below
    age = snapshot_age(cfg)
    try:
        mine, peer = queue_ids(cfg["queue"]), queue_ids(cfg["peer_snapshot"])
    except (OSError, ValueError) as e:
        log(cfg, {"command": cmd, "refused": [f"queue unreadable: {e!r}"]})
        print(f"REFUSED: queue unreadable: {e!r}", file=sys.stderr); return 4
    paused = os.path.exists(cfg["pause_file"])
    tmp = os.path.join(os.path.dirname(cfg["log"]), f"budget_{os.getpid()}.json")
    if cmd == "status":
        counts = lambda q: {s: sum(e.get("status") == s for e in q) for s in sorted({e.get("status") for e in q})}      # noqa: E731
        open_ = lambda q: [{"id": e["id"], "status": e["status"]} for e in q if e.get("status") not in FINAL][:60]         # noqa: E731
        body = {"schema": "upb-broker-status/1", "at": now(), "paused": paused, "peer_snapshot_age_s": age, "budget": budget(cfg, 0.0, tmp),
                "free_gib": round(free_gib(cfg["disk_path"]), 1), "this_queue": {"counts": counts(mine), "not_final": open_(mine)},
                "peer_queue": {"counts": counts(peer), "not_final": open_(peer)}}
        try:
            body["heartbeat"] = json.load(open(cfg["heartbeat"]))
        except (OSError, ValueError):
            body["heartbeat"] = None
        if os.path.exists(tmp):
            os.unlink(tmp)
        with open(argv[1] + ".tmp", "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, indent=1)
        os.replace(argv[1] + ".tmp", argv[1])
        print(json.dumps({k: body[k] for k in ("paused", "peer_snapshot_age_s", "free_gib")} | {"used_h": body["budget"].get("used_h"), "ceiling_h": body["budget"].get("ceiling_h")}))
        return 0
    plan_p, ids = argv[1], argv[2:]
    plan_sha = sha256_file(plan_p)
    try:
        who = approved(plan_sha, open(cfg["approvals"], encoding="utf-8").read())
    except OSError:
        who = None
    refusals = [] if who else [f"plan {plan_sha[:12]} is not in the approvals file"]
    chosen, problems = select(json.load(open(plan_p, encoding="utf-8")), ids, {e["id"] for e in mine} | {e["id"] for e in peer})
    refusals += problems
    if not refusals:
        b = budget(cfg, sum(e["estimate_h"] for e in chosen), tmp)
        refusals += decide(chosen, b, free_gib(cfg["disk_path"]), float(cfg["disk_reserve_gib"]), age, float(cfg["max_snapshot_age_s"]), paused)
    if os.path.exists(tmp):
        os.unlink(tmp)
    if refusals or not chosen:
        refusals = refusals or ["nothing to release"]
        log(cfg, {"command": "release", "plan_sha256": plan_sha, "ids": ids, "refused": refusals})
        print("REFUSED: " + "; ".join(refusals), file=sys.stderr); return 4
    entries = [{k: v for k, v in e.items() if k not in ("estimate_h", "expected_gib")} | {"released": {"by": f"broker, plan {plan_sha[:12]} approved by {who}", "at": now()}} for e in chosen]
    rc, txt = run(["python3", cfg["qadd"], cfg["queue"]], stdin=json.dumps(entries, ensure_ascii=False))
    log(cfg, {"command": "release", "plan_sha256": plan_sha, "approved_by": who, "ids": [e["id"] for e in entries], "rc": rc, "output": txt[-300:]})
    print(txt); return 0 if rc == 0 else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


===== FILE: tools/coordinator/tick.sh =====
#!/usr/bin/env bash
# One tick of the persistent coordination loop: decide whether an agent turn is worth running, run it through
# run_agent.sh, and stop the loop when it is not safe to go on. Deterministic; the agent is only called at the end.
#   skip    nothing changed since the last turn (queues, STATE.md, HEAD) — no tokens spent
#   refuse  pause file present, dirty tree, free disk under the reserve, daily cap of turns reached
#   pause   after 2 consecutive failed turns, or an authentication failure: the pause file is written and every later
#           tick refuses until a person removes it
# usage: tick.sh TASK.md        (from the repository root; run by cron or a tmux loop, e.g. every 20 minutes)
# State directory: UPB_TICK_STATE (default ~/upb-broker/tick): last_digest, turns_YYYYMMDD, failures, PAUSE, log.jsonl
# Environment: UPB_TICK_MAX_TURNS (per UTC day, default 24), UPB_TICK_RESERVE_GIB (default 150), UPB_TICK_QUEUES
# (space-separated queue files to watch), UPB_TICK_MODE (read-only | write, default read-only), UPB_TICK_AGENT
# (the command run for a turn, default tools/coordinator/run_agent.sh; a test gives a stub).
# exit: 0 turn ran · 3 skipped (unchanged) · 4 refused · 5 paused now · 2 usage
set -uo pipefail
TASK=${1:?task file}
S=${UPB_TICK_STATE:-$HOME/upb-broker/tick}; mkdir -p "$S"
MAX=${UPB_TICK_MAX_TURNS:-24}; RESERVE=${UPB_TICK_RESERVE_GIB:-150}; MODE=${UPB_TICK_MODE:-read-only}
AGENT=${UPB_TICK_AGENT:-tools/coordinator/run_agent.sh}
DAY=$(date -u +%Y%m%d); NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
say() { printf '{"at": "%s", "outcome": "%s", "detail": "%s"}\n' "$NOW" "$1" "$2" >> "$S/log.jsonl"; echo "$1: $2"; }
test -s "$TASK" || { echo "no task file" >&2; exit 2; }
git rev-parse --show-toplevel > /dev/null 2>&1 || { echo "not in a repository" >&2; exit 2; }
exec 9> "$S/tick.lock"; flock -n 9 || { say refused "another tick is running"; exit 4; }
[[ -e "$S/PAUSE" ]] && { say refused "pause file $S/PAUSE: $(head -c 200 "$S/PAUSE")"; exit 4; }
[[ -z "$(git status --porcelain)" ]] || { say refused "dirty tree"; exit 4; }
free=$(df --output=avail -BG "$HOME" 2>/dev/null | tail -1 | tr -dc 0-9); free=${free:-0}
(( free >= RESERVE )) || { say refused "free disk ${free} GiB under the reserve ${RESERVE}"; exit 4; }
turns=$(cat "$S/turns_$DAY" 2>/dev/null || echo 0)
(( turns < MAX )) || { say refused "daily cap of $MAX turns reached"; exit 4; }
# what the agent would see: queue states (id and status only: a heartbeat or a timestamp is not a change), STATE.md, HEAD
digest=$( { git rev-parse HEAD; sha256sum STATE.md 2>/dev/null; for q in ${UPB_TICK_QUEUES:-}; do
    python3 -c "import json,sys; print(sorted((e['id'], e['status']) for e in json.load(open(sys.argv[1]))))" "$q" 2>/dev/null || echo "UNREADABLE $q"; done; sha256sum "$TASK"; } | sha256sum | cut -d' ' -f1)
if [[ "$digest" == "$(cat "$S/last_digest" 2>/dev/null)" ]]; then say skipped "nothing changed"; exit 3; fi
OUT="$S/turns/$DAY-$(date -u +%H%M%S)"; mkdir -p "$S/turns"
echo $((turns + 1)) > "$S/turns_$DAY"
rc=0; bash "$AGENT" --mode "$MODE" "$TASK" "$OUT" > "$S/last_turn.out" 2>&1 || rc=$?
if (( rc == 0 )); then
  echo "$digest" > "$S/last_digest"; echo 0 > "$S/failures"; say ran "$OUT"; exit 0
fi
fails=$(( $(cat "$S/failures" 2>/dev/null || echo 0) + 1 )); echo "$fails" > "$S/failures"
if (( rc == 5 )); then echo "$NOW authentication failure of every provider (run_agent.sh exit 5): log in again, then remove this file" > "$S/PAUSE"; say paused "authentication"; exit 5; fi
if (( fails >= 2 )); then echo "$NOW two consecutive failed turns (last exit $rc, $OUT): read $S/last_turn.out, then remove this file" > "$S/PAUSE"; say paused "two failed turns"; exit 5; fi
say refused "turn failed (exit $rc), failure $fails of 2"; exit 4


===== FILE: tests/test_broker.py =====
"""Broker and tick wrapper of the persistent coordinator: refusals and failure handling. The broker's decisions are
pure; its command line is exercised with stub queue tools in a temporary directory. The tick wrapper needs Linux
tools (flock, GNU df) and is skipped where they are missing."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("broker", ROOT / "tools" / "coordinator" / "broker.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)


def entry(i, **kw):
    return {"id": i, "status": "PENDING", "depends": [], "command": "python3 x/budget_guard.py o 80 1 R10 q p && bash run.sh", "result_file": f"/r/{i}.json", "estimate_h": 1.0, "expected_gib": 0.001, **kw}


PLAN = {"schema": "upb-broker-plan/1", "title": "t", "entries": [entry("A"), entry("B", depends=["A"]), entry("C", depends=["Z"]), entry("D", command="bash unguarded.sh"), entry("E", status="RUNNING")]}


def test_only_an_approved_plan_counts_and_comments_do_not_approve():
    sha = "a" * 64
    assert B.approved(sha, f"# {sha}  me\n{sha}  owner, 2026-12-12\n") == "owner, 2026-12-12"
    assert B.approved(sha, f"# {sha}  me\n") is None and B.approved(sha, f"{sha}\n") is None and B.approved(sha, "b" * 64 + "  owner\n") is None


def test_selection_refuses_ids_outside_the_plan_queued_ids_unknown_dependencies_and_unguarded_gpu_entries():
    chosen, p = B.select(PLAN, ["A", "B"], set())
    assert [e["id"] for e in chosen] == ["A", "B"] and p == []
    assert B.select(PLAN, ["A", "X"], set())[1] == ["X is not in the plan"]
    assert "A is already in a queue" in B.select(PLAN, ["A"], {"A"})[1]
    assert any("unknown dependency Z" in x for x in B.select(PLAN, ["C"], set())[1])
    assert any("does not run the budget guard" in x for x in B.select(PLAN, ["D"], set())[1])
    assert any("status RUNNING" in x for x in B.select(PLAN, ["E"], set())[1])
    assert B.select(PLAN, ["B"], set())[1] and B.select(PLAN, ["B"], {"A"})[1] == []          # a dependency must be queued or released with it
    assert B.select({"entries": []}, ["A"], set())[1] == ["not a upb-broker-plan/1"]
    assert B.select({**PLAN, "entries": [entry("A", estimate_h=None)]}, ["A"], set())[1]


def test_release_is_refused_on_pause_stale_peer_budget_and_disk():
    ok = {"status": "COMPLETE"}
    ch = [entry("A", expected_gib=30)]
    assert B.decide(ch, ok, 500, 150, 60, 1200, False) == []
    assert B.decide(ch, ok, 500, 150, 60, 1200, True) == ["pause file present"]
    assert B.decide(ch, ok, 500, 150, None, 1200, False) and B.decide(ch, ok, 500, 150, 5000, 1200, False)
    assert B.decide(ch, {"status": "FAILED", "used_h": 79, "stage_estimate_h": 2, "ceiling_h": 80}, 500, 150, 60, 1200, False)
    assert B.decide(ch, {"status": "UNREADABLE"}, 500, 150, 60, 1200, False)
    assert B.decide(ch, ok, 170, 150, 60, 1200, False) and B.decide(ch, ok, 181, 150, 60, 1200, False) == []


def setup(tmp, budget_status="COMPLETE", snapshot_age=10):
    (tmp / "q.json").write_text(json.dumps([{"id": "OLD", "status": "PASS"}]))
    (tmp / "peer.json").write_text(json.dumps([{"id": "PEER1", "status": "RUNNING"}]))
    (tmp / "snap.txt").write_text(str(time.time() - snapshot_age))
    (tmp / "guard.py").write_text("import json,sys\njson.dump({'status': %r, 'used_h': 1, 'ceiling_h': 80, 'stage_estimate_h': float(sys.argv[3])}, open(sys.argv[1], 'w'))\n" % budget_status)
    (tmp / "qadd.py").write_text("import json,sys\nq=json.load(open(sys.argv[1])); q+=json.load(sys.stdin); json.dump(q, open(sys.argv[1], 'w')); print('added', len(q))\n")
    (tmp / "qhold.py").write_text("import sys\nprint('held', sys.argv[3:])\n")
    plan = tmp / "plan.json"; plan.write_text(json.dumps(PLAN))
    (tmp / "approvals.txt").write_text(hashlib.sha256(plan.read_bytes()).hexdigest() + "  owner, test\n")
    cfg = {"queue": str(tmp / "q.json"), "peer_snapshot": str(tmp / "peer.json"), "peer_snapshot_time": str(tmp / "snap.txt"), "budget_guard": str(tmp / "guard.py"),
           "qadd": str(tmp / "qadd.py"), "qhold": str(tmp / "qhold.py"), "approvals": str(tmp / "approvals.txt"), "log": str(tmp / "log" / "broker.jsonl"), "pause_file": str(tmp / "PAUSE"),
           "heartbeat": str(tmp / "hb.json"), "ceiling_h": 80, "prefix": "R10", "disk_path": str(tmp), "disk_reserve_gib": 0, "max_snapshot_age_s": 1200}
    (tmp / "cfg.json").write_text(json.dumps(cfg))
    return plan


def call(tmp, *args):
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "coordinator" / "broker.py"), *args], capture_output=True, text=True, env={**os.environ, "UPB_BROKER_CONFIG": str(tmp / "cfg.json")})
    return p.returncode, p.stdout + p.stderr


def queued(tmp):
    return [e["id"] for e in json.loads((tmp / "q.json").read_text())]


def test_command_line_releases_an_approved_plan_and_logs_every_call(tmp_path):
    plan = setup(tmp_path)
    assert call(tmp_path, "release", str(plan), "A", "B")[0] == 0 and queued(tmp_path) == ["OLD", "A", "B"]
    added = json.loads((tmp_path / "q.json").read_text())[1]
    assert "estimate_h" not in added and "approved by owner, test" in added["released"]["by"]
    assert call(tmp_path, "release", str(plan), "A")[0] == 4 and queued(tmp_path) == ["OLD", "A", "B"]          # already queued
    assert call(tmp_path, "status", str(tmp_path / "status.json"))[0] == 0
    st = json.loads((tmp_path / "status.json").read_text())
    assert st["this_queue"]["counts"] == {"PASS": 1, "PENDING": 2} and st["peer_queue"]["not_final"] == [{"id": "PEER1", "status": "RUNNING"}] and st["paused"] is False
    assert call(tmp_path, "hold", "test", "A")[0] == 0
    log = [json.loads(x) for x in (tmp_path / "log" / "broker.jsonl").read_text().splitlines()]
    assert [r["command"] for r in log] == ["release", "release", "hold"] and "refused" in log[1]


@pytest.mark.parametrize("case", ["unapproved", "edited_plan", "paused", "stale_peer", "budget", "peer_unreadable"])
def test_command_line_refusals_change_nothing(tmp_path, case):
    plan = setup(tmp_path, budget_status="FAILED" if case == "budget" else "COMPLETE", snapshot_age=99999 if case == "stale_peer" else 10)
    if case == "unapproved":
        (tmp_path / "approvals.txt").write_text("")
    elif case == "edited_plan":
        plan.write_text(json.dumps({**PLAN, "title": "changed after the approval"}))
    elif case == "paused":
        (tmp_path / "PAUSE").write_text("x")
    elif case == "peer_unreadable":
        (tmp_path / "peer.json").write_text("{not json")
    rc, out = call(tmp_path, "release", str(plan), "A")
    assert rc == 4 and "REFUSED" in out and queued(tmp_path) == ["OLD"]


LINUX = shutil.which("flock") is not None and subprocess.run(["df", "--output=avail", "/"], capture_output=True).returncode == 0


@pytest.mark.skipif(not LINUX, reason="the tick wrapper needs flock and GNU df (worker only)")
def test_tick_skips_refuses_and_pauses(tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True, capture_output=True)   # noqa: E731
    g("init", "-q"); (repo / "STATE.md").write_text("s\n"); (repo / "task.md").write_text("do\n"); g("add", "."); g("commit", "-qm", "x")
    agent = tmp_path / "agent.sh"
    q = tmp_path / "q.json"; q.write_text(json.dumps([{"id": "A", "status": "PENDING"}]))
    env = {**os.environ, "UPB_TICK_STATE": str(tmp_path / "state"), "UPB_TICK_AGENT": str(agent), "UPB_TICK_RESERVE_GIB": "0", "UPB_TICK_MAX_TURNS": "3", "UPB_TICK_QUEUES": str(q)}
    tick = lambda: subprocess.run(["bash", str(ROOT / "tools" / "coordinator" / "tick.sh"), "task.md"], cwd=repo, env=env, capture_output=True, text=True).returncode   # noqa: E731
    agent.write_text("#!/bin/bash\nexit 0\n")
    assert tick() == 0 and tick() == 3                              # a turn, then nothing changed
    q.write_text(json.dumps([{"id": "A", "status": "PASS"}]))
    assert tick() == 0                                              # a queue state changed: a turn
    (repo / "dirty.txt").write_text("x"); assert tick() == 4; (repo / "dirty.txt").unlink()
    q.write_text(json.dumps([{"id": "A", "status": "FAILED"}])); agent.write_text("#!/bin/bash\nexit 4\n")
    assert tick() == 4                                              # first failed turn (third turn of the day)
    assert tick() == 4                                              # daily cap reached: refused before the agent runs
    env["UPB_TICK_MAX_TURNS"] = "9"
    assert tick() == 5 and (tmp_path / "state" / "PAUSE").exists() and tick() == 4      # second failure: paused; later ticks refuse
    (tmp_path / "state" / "PAUSE").unlink(); agent.write_text("#!/bin/bash\nexit 5\n"); (tmp_path / "state" / "failures").write_text("0")
    assert tick() == 5 and "authentication" in (tmp_path / "state" / "PAUSE").read_text()


===== FILE: experiments/r9/next/eos_label_dump.py =====
#!/usr/bin/env python3
"""Content-end labels of a head-silenced EOS dump: the ITEMS.jsonl that eos_fit_adapter.py and eos_replay.py read.
CPU, worker only for the run (loads the phone recogniser); the decisions are pure functions tested off the worker.

Every dumped item ran to the frame cap, so its audio holds the whole text and then whatever the model produced
after it. Per item, two independent estimates of where the content ends:
  recogniser   the greedy phone sequence of the recogniser (20 ms frames) is aligned to the expected phones (edit
               distance, the pair members of the probe as one symbol, as the probe aligns them); the content end is
               the end of the hypothesis phone matched to the LAST expected phone. The item is rejected when that
               phone is not matched (deleted), or when the error rate of the alignment UP TO that point is too high
  energy       last 20 ms frame within 35 dB of the recording's peak
and eos_replay.label_item (the D1 rule) turns them into end_min / end_max / reject / non_speech_tail. Items are split
into fit / replay / confirm BY SPEAKER (eos_fit_adapter.split_of). Logits are not copied: the adapter reads them from
the dump. A rejected item stays in the file with its reason (it is in the denominators, never silently dropped).

usage: eos_label_dump.py DUMP_DIR[,DUMP_DIR...] OUT_ITEMS.jsonl [--max-phone-error 0.5]
  DUMP_DIR  one output directory of eos_dump.py (dump_index.jsonl, wav/, dump/*.npz), e.g. OUT/kab,OUT/preserve"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eos_fit_adapter as fa  # noqa: E402
import eos_replay as er  # noqa: E402

FRAME_S = 0.02                                               # recogniser frame


def collapse(best: list[int], blank: int) -> list[tuple[int, int, int]]:
    """Greedy CTC path -> [(symbol id, first frame, last frame)] (repeats merged, blanks dropped)."""
    out, prev = [], None
    for t, a in enumerate(best):
        a = int(a)
        if a != blank:
            if a == prev and out:
                out[-1] = (a, out[-1][1], t)
            else:
                out.append((a, t, t))
        prev = a
    return out


def align_last(ref: list, hyp: list) -> dict:
    """Edit-distance alignment of the expected symbols to the recognised ones. -> index in `hyp` of the symbol
    aligned (match or substitution) to the LAST reference symbol, or None when it is deleted; `matched_last` says
    whether it is an exact match; `errors_to_end` counts substitutions, deletions and insertions up to that point."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return {"hyp_index": None, "matched_last": False, "errors_to_end": None}
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for k in range(1, m + 1):
        d[0][k] = k
    for i in range(1, n + 1):
        for k in range(1, m + 1):
            d[i][k] = min(d[i - 1][k - 1] + (ref[i - 1] != hyp[k - 1]), d[i - 1][k] + 1, d[i][k - 1] + 1)
    # the last reference symbol may be aligned to ANY hypothesis position: what follows it in the hypothesis is the
    # tail (babble after the content), which must not count as error nor pull the alignment to the end of the audio.
    # Among the positions with the fewest errors, the EARLIEST exact match (the content end, not a later repetition).
    best = None
    for k in range(1, m + 1):
        cost = d[n - 1][k - 1] + (ref[n - 1] != hyp[k - 1])
        exact = ref[n - 1] == hyp[k - 1]
        key = (cost, not exact, k)
        if best is None or key < best[0]:
            best = (key, k - 1, exact, cost)
    deleted = d[n - 1][0] + 1 if m == 0 else min(d[n - 1][k] for k in range(m + 1)) + 1      # the last symbol deleted
    if best is None or deleted < best[3]:
        return {"hyp_index": None, "matched_last": False, "errors_to_end": deleted}
    return {"hyp_index": best[1], "matched_last": best[2], "errors_to_end": best[3]}


def energy_end(x, sr: int, db: float = 35.0, frame_s: float = FRAME_S):
    """End (s) of the last frame whose RMS is within `db` of the loudest frame; None for silence."""
    import math
    n = max(1, int(sr * frame_s))
    rms = []
    for i in range(0, len(x) - n + 1, n):
        seg = x[i:i + n]
        rms.append(math.sqrt(sum(float(v) * float(v) for v in seg) / n) if not hasattr(seg, "dot") else math.sqrt(float(seg.dot(seg)) / n))
    if not rms or max(rms) <= 0:
        return None
    floor = max(rms) * 10 ** (-db / 20)
    last = max(i for i, v in enumerate(rms) if v >= floor)
    return round((last + 1) * n / sr, 3)


def label(ref_ids, hyp, duration_s: float, e_end, max_phone_error: float = 0.5) -> dict:
    """One item's label from the expected symbol ids, the collapsed hypothesis [(id, first, last)] and the energy end."""
    if ref_ids is None:
        return {"end_min": None, "end_max": None, "reject": "unmapped_phone"}
    a = align_last(list(ref_ids), [h[0] for h in hyp])
    last_end = None if a["hyp_index"] is None else round((hyp[a["hyp_index"]][2] + 1) * FRAME_S, 3)
    err = None if a["errors_to_end"] is None else a["errors_to_end"] / max(1, len(ref_ids))
    lab = er.label_item(last_phone_end_s=last_end, last_phone_aligned=a["hyp_index"] is not None, phone_error_to_end=err, energy_end_s=e_end, duration_s=duration_s,
                        max_phone_error=max_phone_error)
    return {**lab, "last_phone_end_s": last_end, "last_phone_exact": a["matched_last"], "phone_error_to_end": None if err is None else round(err, 4), "energy_end_s": e_end}


def item(row: dict, lab: dict) -> dict:
    return {"id": fa.item_id(row), "split": fa.split_of(str(row.get("language")), str(row.get("speaker"))), "language": row.get("language"), "speaker": row.get("speaker"),
            "group": "head_silenced_dump", "censored_at": None, **lab}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    dumps, out_p = argv[0].split(","), argv[1]
    mpe = float(argv[argv.index("--max-phone-error") + 1]) if "--max-phone-error" in argv else 0.5
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    import glob
    from pathlib import Path
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    from stit.ctc_tail import expected_phones                     # STIT's segmentation of an IPA word, as the probe scorer uses it
    import soundfile as sf
    import torch
    from kab_probe import to_ids
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False); torch.set_num_threads(3)
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
    n = rejected = missing = 0
    reasons: dict[str, int] = {}
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        for d in dumps:
            for line in open(os.path.join(d, "dump_index.jsonl"), encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                wav = os.path.join(d, row["wav_file"])
                if not os.path.isfile(wav):
                    missing += 1
                    lab = {"end_min": None, "end_max": None, "reject": "audio_missing"}
                else:
                    x, sr = sf.read(wav, dtype="float32", always_2d=True)
                    x = x.mean(1)
                    e_end = energy_end(x, sr)
                    y = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
                    best = model(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0].argmax(-1).tolist()
                    ids, _, _ = to_ids([p for w in str(row["ipa"]).split() for p in expected_phones(w)], voc, neutral=True)       # the probe's own phone sequence
                    lab = label(ids, collapse(best, blank), len(x) / sr, e_end, mpe)
                it = item(row, lab)
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
                n += 1
                if it.get("reject"):
                    rejected += 1; reasons[it["reject"]] = reasons.get(it["reject"], 0) + 1
        f.flush(); os.fsync(f.fileno())
    bad = n == 0 or missing > 0
    os.replace(out_p + ".tmp", out_p + ".incomplete" if bad else out_p)
    print(json.dumps({"items": n, "labelled": n - rejected, "rejected": reasons, "audio_missing": missing, "out": out_p + (".incomplete" if bad else "")}, ensure_ascii=False))
    return 4 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


===== FILE: tests/test_eos_label_dump.py =====
"""Labels of a head-silenced EOS dump: the pure decisions (alignment to the last expected phone, energy end, the D1
rule, the split by speaker). The recogniser run itself is worker-only."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "r9" / "next"))
spec = importlib.util.spec_from_file_location("eos_label_dump", ROOT / "experiments" / "r9" / "next" / "eos_label_dump.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)


def hyp(seq, start=10, step=5):
    """[(id, first, last)] of a recognised sequence, one symbol every `step` frames."""
    return [(s, start + i * step, start + i * step + 2) for i, s in enumerate(seq)]


def test_the_greedy_path_is_collapsed_with_frame_spans():
    assert E.collapse([0, 0, 5, 5, 0, 5, 7, 7, 7, 0], 0) == [(5, 2, 3), (5, 5, 5), (7, 6, 8)]


def test_the_content_end_is_the_last_expected_phone_not_the_babble_after_it():
    ref = [1, 2, 3, 4]
    a = E.align_last(ref, [1, 2, 3, 4, 9, 9, 4, 9])                 # complete content, then a tail that repeats the last phone
    assert a == {"hyp_index": 3, "matched_last": True, "errors_to_end": 0}
    b = E.align_last(ref, [1, 2, 9, 4, 9, 9])                       # one substitution inside
    assert b["hyp_index"] == 3 and b["errors_to_end"] == 1
    c = E.align_last(ref, [1, 2, 3])                                # the last phone never comes: cut content
    assert c["hyp_index"] is None or not c["matched_last"]
    assert E.align_last([], [1])["hyp_index"] is None and E.align_last(ref, [])["hyp_index"] is None


def test_labels_follow_the_d1_rule():
    ref = [1, 2, 3, 4]
    good = E.label(ref, hyp(ref), 19.2, 0.62)                       # last phone ends at (25+2+1)*0.02 = 0.56 s, energy 0.62 s
    assert good["reject"] is None and good["end_min"] == 0.56 and good["end_max"] == 0.62 and good["non_speech_tail"] is False
    tail = E.label(ref, hyp(ref + [9, 9, 9]), 19.2, 18.9)           # complete content, then noise to the cap
    assert tail["reject"] is None and tail["non_speech_tail"] is True and tail["end_min"] == tail["end_max"] == 0.56
    assert E.label(ref, hyp([9, 8, 7, 6, 5]), 19.2, 1.0)["reject"] in ("phone_error", "last_phone_not_aligned")
    assert E.label(ref, hyp([1, 2, 3]), 19.2, 1.0)["reject"] in ("last_phone_not_aligned", "phone_error") or E.label(ref, hyp([1, 2, 3]), 19.2, 1.0)["last_phone_exact"] is False
    assert E.label(None, hyp(ref), 19.2, 1.0)["reject"] == "unmapped_phone"
    assert E.label(ref, hyp(ref), 19.2, None)["reject"] == "no_energy_end"


def test_energy_end_and_items():
    x = [0.0] * 1600 + [0.5, -0.5] * 800 + [0.0001] * 3200          # 0.1 s silence, 0.1 s tone, 0.2 s near-silence at 16 kHz
    assert E.energy_end(x, 16000) == 0.2 and E.energy_end([0.0] * 1000, 16000) is None
    row = {"condition": "c", "filename": "f", "seed": 11, "language": "kab", "speaker": "s1"}
    it = E.item(row, {"end_min": 1.0, "end_max": 1.2, "reject": None})
    assert it["id"] == "c|f|11" and it["split"] in ("fit", "replay", "confirm") and it["censored_at"] is None
    assert E.item({**row, "filename": "g"}, {"reject": "x"})["split"] == it["split"]          # same speaker, same split


===== FILE: experiments/r9/next/make_night5_entries.py =====
#!/usr/bin/env python3
"""Overnight chain of 2026-12-11/12 (owner GO in the evening: 80 GPU-hours in total, everything consumed included;
written after the day's results and the two evening reviews, before any result of these entries). NOT added to a
queue by this file; every entry is generated HELD. Acquisition stages go through the audit-ledger gate as every
stage of the campaign; parents are trained by the matched parents' own wrappers.

worker 2  XJF   matched flat arm of the joint holdout {zˤ, ðˤ} (the hybrid arm ran in the evening)
          REL1  relational shuffled parent (declared map, seed 1), then its seen and zˤ-held-out arms (stage RELS)
          REL2  the same with the second relational map (stage RELT): a parent-level reading needs two maps
worker 1  XZS   joint holdout {zˤ, sˤ}, hybrid AND flat arms, read on the zˤ and the sˤ panels: no sibilant emphatic
                is trained, so interpolation from the nearest emphatic is not available to either encoder
          P2H   second hybrid parent (another seed: parent-to-parent variance), then its seen and zˤ-held-out arms
          PEER  fetch and panel readout of worker 2's arms (fetches wait without GPU: last in the lane)
Reading rules: reviews/20261211_evening/NIGHT_PLAN.md (written before the results).
usage: make_night5_entries.py OUT_DIR -> night5_w1.json, night5_w2.json"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("day", HERE.parent / "night" / "make_day_entries.py")
day = importlib.util.module_from_spec(spec); spec.loader.exec_module(day)
n1, R9, QDIR, FINAL, FLAT, HYBRID, TWIN, S, NOZ = day.n1, day.R9, day.QDIR, day.FINAL, day.FLAT, day.HYBRID, day.TWIN, day.S, day.NOZ
n1.CEILING_H = 80                                            # owner authorisation 2026-12-11 evening (audit/budget_ceiling.json on the workers)
G = "/home/user/fable-upb-staging/gap_cycle_20261211"
MAPS = {"REL1": f"{G}/runs/PREP_FROM_W1/map_relational_free.json", "REL2": f"{G}/runs/PREP_FROM_W1/map_relational_bounded.json"}
NOZD = TWIN + " --exclude-donor-segments zˤ,ðˤ --twin-pairs q:k,ħ:h,tˤ:t,sˤ:s,rˤ:r"
NOZS = TWIN + " --exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r"
OWNER = "OWNER: prepared entry, release by hand in the order of NIGHT_PLAN.md"
H = "Night of 2026-12-11/12 (owner GO: 80 GPU-hours in total; NIGHT_PLAN.md, written before any result of this chain). "
PARENT_FAIL = ["STARTED", "FAILED", "STOPPED_EARLY", "TRAINER_CRASHED", "TRAINER_FAILED", "FAILED_MAP_NOT_USED", "FAILED_NO_TRAINER_RESULT", "FAILED_UNEXPECTED_STATUS",
               "FAILED_NO_CHECKPOINT", "FAILED_CHECKPOINT_READ", "FAILED_MAP_NOT_IN_CHECKPOINT"]


def hold(entries):
    return [{**e, "status": "HELD", "held_reason": e.get("held_reason") or OWNER} for e in entries]


def rel_parent(L, name, dep):
    run, o = f"W2-{name}", f"{G}/runs/PARENT/W2-{name}"
    return {"id": f"R10u-{name}-PARENT", "depends": [dep], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": PARENT_FAIL, "timeout_s": 14400,
            "result_file": f"{o}/train/PARENT_MAP.json", "preflight": f"set -e; test -s {MAPS[name]}; test -s {MAPS[name]}.report.json; test ! -e {o}; test -s {G}/experiments/r9/next/run_parent_map.sh",
            "command": day.guard(L, f"{name}-PARENT", 2.4) + f"bash {G}/experiments/r9/next/run_parent_map.sh {run} {MAPS[name]} 64000",
            "hypothesis": H + f"Relational shuffled parent {name}: every core deranged, modifiers and tones carried with the segment, trained as the matched parents were (recipe, pool, exposure, seed, schedule). Not a readout."}


def worker2():
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    L.entries = []
    g = L.stage("XJF", "R10u-RELP-CANARY", H + "Stage XJF: the flat arm of the joint holdout {zˤ, ðˤ}, matched to the hybrid arm R10-HYBRID-XJ (same options, same seed). "
                "Read on the zˤ panel on worker 1: hybrid − flat on recall − false alarm, paired.", [("R10-FLAT-XJ", FLAT, S[1] + NOZD, 1000)], 1.2)
    out, prev = list(L.entries), "R10n-XJF-R10-FLAT-XJ-EVAL-EMA"
    for name, stage in (("REL1", "RELS"), ("REL2", "RELT")):
        p = rel_parent(L, name, prev)
        ck = f"{G}/runs/PARENT/W2-{name}/train/checkpoint_008000.pt"
        L.entries = []
        L.stage(stage, p["id"], H + f"Stage {stage}: seen and zˤ-held-out arms on the relational parent {name} (the options of the hybrid arms, seed 1). Read on the zˤ panel on worker 1 "
                "against the hybrid and flat arms of seed 1; validity gates and decision rules in NIGHT_PLAN.md.",
                [(f"R10-{name}-A4K", ck, S[1] + TWIN, 1000), (f"R10-{name}-XZ", ck, S[1] + NOZ, 1000)], 2.4)
        for e in L.entries:
            if e["id"].endswith("-GATE"):
                e["allow_dependency_status"] = ["PASS"]              # no arm of a parent that did not finish
        out += [p] + L.entries
        prev = f"R10n-{stage}-R10-{name}-XZ-EVAL-EMA"
    return hold(out)


def worker1():
    L = n1.Lane("w1", f"{QDIR}/campaign_20261209_dgx1r9x.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx2r9z.json", "")
    L.entries = []
    arms = [("R10-HYBRID-XZS", HYBRID, S[1] + NOZS, 1000), ("R10-FLAT-XZS", FLAT, S[1] + NOZS, 1000)]
    L.stage("XZS", "R10r-XZ2-HYBRID-XJ", H + "Stage XZS, joint holdout {zˤ, sˤ}: both sibilant emphatics removed from the donor rows and from the margin, hybrid AND flat arms, seed 1. "
            "Read on the zˤ panel and on the sˤ panel (recall AND twin false alarm, parent-relative): hybrid keeps and flat falls = the hybrid advantage does not depend on the nearest "
            "emphatic; both fall = nearest-neighbour dependence; both keep = interpolation from the other emphatics is available to any encoder.", arms, 2.6,
            extra=[day.panel(L, kind, lab, day.ck(run), [f"R10n-XZS-{run}-TRAIN"]) for run, lab in (("R10-HYBRID-XZS", "HYBRID-XZS"), ("R10-FLAT-XZS", "FLAT-XZS")) for kind in ("XZ2", "SX2")])
    out = list(L.entries)
    p2 = f"{R9}/runs/W2-HYBRID-P2/train"
    parent = {"id": "R10u-P2H-PARENT", "depends": ["R10r-SX2-FLAT-XZS"], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED", "STOPPED"], "timeout_s": 21600,
              "result_file": f"{p2}/results.json",
              "preflight": f"set -e; test ! -e {p2}/results.json; test -s {R9}/runs/W1_SELECTION.json; test -s /home/user/fable-upb-staging/data/r9pool7/pool_audit.json; bash -c 'cd {R9}/v2 && sha256sum -c SOURCES.sha256 --quiet'",
              "command": day.guard(L, "P2H-PARENT", 2.4) + f"bash {R9}/v2/run_wave2_train.sh W2-HYBRID-P2 hybrid_v3 64000 --seed 20261212",
              "hypothesis": H + "Second hybrid parent: the matched parents' wrapper and recipe with another seed (20261212), for parent-to-parent variance of the held-out result. Not a readout."}
    L.entries = []
    ck = f"{p2}/checkpoint_008000.pt"
    L.stage("P2H", parent["id"], H + "Stage P2H: seen and zˤ-held-out arms on the second hybrid parent (acquisition seed 1). Read on the zˤ panel against the first parent's three acquisition seeds: "
            "inside their spread = the held-out result replicates across parents (two parents); a held-out arm at the flat level = the result depended on one parent.",
            [("R10-HYBP2-A4K", ck, S[1] + TWIN, 1000), ("R10-HYBP2-XZ", ck, S[1] + NOZ, 1000)], 2.9,
            extra=[day.panel(L, "XZ2", "HYBP2-PE", ck, ["R10n-P2H-GATE"], ema=True)] + [day.panel(L, "XZ2", f"HYBP2-{k}", day.ck(f"R10-HYBP2-{k}"), [f"R10n-P2H-R10-HYBP2-{k}-TRAIN"]) for k in ("A4K", "XZ")])
    for e in L.entries:
        if e["id"].endswith("-GATE"):
            e["allow_dependency_status"] = ["PASS"]
    out += [parent] + L.entries
    peer, prev = [], "R10r-XZ2-HYBP2-XZ"
    for run in ("R10-FLAT-XJ", "R10-REL1-A4K", "R10-REL1-XZ", "R10-REL2-A4K", "R10-REL2-XZ"):       # waits without GPU for worker 2's checkpoints: LAST in the lane (ledger OWN-26)
        fid = f"R10u-FETCH-{run}"
        peer.append({"id": fid, "depends": [prev], "allow_dependency_status": FINAL, "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": 30000,
                     "result_file": f"{R9}/runs/FROM-PEER/{run}/fetch.json", "command": f"bash {R9}/acq/fetch_peer_ckpt.sh {run} 1000 25200", "preflight": "set -e; true",
                     "hypothesis": H + "Box-to-box copy of a peer checkpoint, verified against its training index."})
        e = day.panel(L, "XZ2", run.replace("R10-", ""), day.fp(run), [fid])
        e["hypothesis"] = H + "Panel readout of a worker-2 arm on worker 1 (one evaluator, one scorer)."
        peer.append(e); prev = e["id"]
    return hold(out + peer)


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    for name, es in (("night5_w1.json", worker1()), ("night5_w2.json", worker2())):
        assert len({e["id"] for e in es}) == len(es)
        json.dump(es, open(out / name, "w"), ensure_ascii=False, indent=1)
        print(name, len(es), "entries (all HELD)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


===== FILE: tests/test_night5_entries.py =====
"""Overnight chain of 2026-12-11/12: nothing starts by itself, every GPU command is guarded, a failed optional
experiment does not stop the lane, and no arm is trained on a parent that did not finish (pure)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("night5", ROOT / "experiments" / "r9" / "next" / "make_night5_entries.py")
N = importlib.util.module_from_spec(spec); spec.loader.exec_module(N)
W1, W2 = N.worker1(), N.worker2()
ALL = W1 + W2
BY = {e["id"]: e for e in ALL}


def test_everything_is_held_and_unique_and_guarded():
    assert len(BY) == len(ALL) and all(e["status"] == "HELD" and e["held_reason"] for e in ALL)
    for e in ALL:
        if any(k in e["command"] for k in ("run_xz_eval.sh", "run_parent_map.sh", "run_wave2_train.sh")) or e["id"].endswith("-GATE"):
            # the ceiling on the command is a fallback: the guard reads the owner's authorisation file (80 h) when it is valid
            assert "budget_guard.py" in e["command"] and (" 80 " in e["command"] or " 60 " in e["command"]), e["id"]
        if "run_acq3_train.sh" in e["command"]:
            assert e["held_reason"].startswith("LEDGER") and "audit_ledger.py gate" in e["preflight"], e["id"]


def test_dependencies_exist_and_the_lane_goes_on_after_a_failure():
    known = set(BY) | {"R10u-RELP-CANARY", "R10r-XZ2-HYBRID-XJ"}
    for e in ALL:
        assert set(e["depends"]) <= known, e["id"]
    for lane in (W1, W2):                                           # each lane is one chain: the first entry of every block accepts any final state of the previous one
        starts = [e for e in lane if e["id"].endswith(("-PARENT",)) or e["id"] in ("R10n-XZS-GATE", "R10n-XJF-GATE") or e["id"].startswith("R10u-FETCH-")]
        assert starts and all("FAILED" in e["allow_dependency_status"] for e in starts)


def test_no_arm_is_trained_on_a_parent_that_did_not_finish_and_holdouts_are_as_declared():
    for g, p in (("R10n-RELS-GATE", "R10u-REL1-PARENT"), ("R10n-RELT-GATE", "R10u-REL2-PARENT"), ("R10n-P2H-GATE", "R10u-P2H-PARENT")):
        assert BY[g]["depends"] == [p] and BY[g]["allow_dependency_status"] == ["PASS"]
    assert "--exclude-donor-segments zˤ,sˤ" in BY["R10n-XZS-R10-HYBRID-XZS-TRAIN"]["command"] and "--exclude-donor-segments zˤ,sˤ" in BY["R10n-XZS-R10-FLAT-XZS-TRAIN"]["command"]
    assert "sˤ:s" not in BY["R10n-XZS-R10-FLAT-XZS-TRAIN"]["command"] and "zˤ:z" not in BY["R10n-XZS-R10-FLAT-XZS-TRAIN"]["command"]
    assert "--exclude-donor-segments zˤ,ðˤ" in BY["R10n-XJF-R10-FLAT-XJ-TRAIN"]["command"] and "W2-FLAT/train/checkpoint_008000.pt" in BY["R10n-XJF-R10-FLAT-XJ-TRAIN"]["command"]
    assert "--seed 20261212" in BY["R10u-P2H-PARENT"]["command"] and "W2-HYBRID-P2" in BY["R10u-P2H-PARENT"]["command"]
    assert "map_relational_free.json" in BY["R10u-REL1-PARENT"]["command"] and "map_relational_bounded.json" in BY["R10u-REL2-PARENT"]["command"]
    for k in ("REL1", "REL2"):
        assert f"/runs/PARENT/W2-{k}/train/checkpoint_008000.pt" in BY[f"R10n-{'RELS' if k == 'REL1' else 'RELT'}-R10-{k}-XZ-TRAIN"]["command"]


===== FILE: reviews/20261211_evening/NIGHT_PLAN.md =====
# Night of 2026-12-11/12: chain, reading rules and fallbacks (written before any result of this chain)

Owner GO (evening): 80 GPU-hours in total, everything consumed included. At 20:58 UTC: 45.5 used, 34.5 left; free disk
196 GB (worker 1), 402 GB (worker 2); reserve 100 GB. Entries: `experiments/r9/next/make_night5_entries.py` (all
generated HELD), plus the evening's intervention cells. Estimated by the guard about 22 h; real time about 16 h.
Rates are "judged marked at the expected position": modifier detection, not consonant identity. An interval
containing zero is not equivalence. One seed is one seed.

## Chain

| worker | order | what | est. GPU-h |
|---|---|---|---|
| 1 | running | necessity (6 cells), sufficiency (4), EOS dump of the flat arm, panel of the XJH arm | 2.2 |
| 1 | then | extended causal cells (7) and plain-z cells (3) | 1.5 |
| 1 | then | XZS: joint holdout {zˤ, sˤ}, hybrid and flat arms, zˤ and sˤ panels | 2.6 |
| 1 | then | P2H: second hybrid parent (seed 20261212), its seen and zˤ-held-out arms, three panels | 5.3 |
| 1 | last | fetch + panel of worker 2's arms (flat XJ, REL1 and REL2 seen / held-out) | 0.8 |
| 2 | running | XJH evaluations, relational canary (20 steps) | 0.5 |
| 2 | then | XJF: flat arm of the joint holdout {zˤ, ðˤ} | 1.2 |
| 2 | then | REL1 parent, stage RELS (seen, held-out) | 4.8 |
| 2 | then | REL2 parent (second map), stage RELT | 4.8 |

A failed or inconclusive block does not stop a lane: the first entry of each block accepts any final state of the
previous one. No arm is trained on a parent that did not finish. Not in the chain (needs a decision or a tool
first): a flat second parent, the fully shuffled parent, q experiments, EOS confirmation runs.

## Release conditions
- **REL1 parent**: the canary ended STOPPED_EARLY and its directory was read (`derangement.calls == 1`, map found in
  the step-20 checkpoint, every configuration field but the output, the map and the stop equal to the matched
  shuffled parent's); feature removal AND the norm-matched random vector on zˤ are read and do not refute (below).
- **XZS, P2H**: after the necessity table is read. If necessity is REFUTED (feature removal leaves the rate well
  above the false-alarm level), P2H still runs (it tests replication, whatever the mechanism); REL1 / REL2 do not.
- **Extended causal cells**: after necessity + sufficiency PASS as jobs (their reading does not gate them).

## Reading rules

**Necessity (zˤ panel, hybrid held-out arm).** Supported when all hold: feature removal brings the rate to the plain
twin's false-alarm level with no rise of unread tokens; the norm-matched random vector ADDED to the marked token
leaves the rate near the untouched arm's (so the drop is not fragility to a perturbation of that size). Lane off
against interaction off says which path carries it (reported, not pass / fail). Target output replaced against
neighbours' outputs replaced says whether context is co-necessary (if replacing the neighbours also collapses the
rate, it is). **Sufficiency (plain-z panel)**: supported when injection raises the rate on plain z well above the
untouched panel and above the random vector; with and without the interaction term says which path.
Neither licenses "composition" or identity.

**XJH / XJF, joint holdout {zˤ, ðˤ}.** Hybrid XJ against the three single-holdout seeds (0.71-0.81, false alarm
0.00-0.08): inside their spread = no evidence that zˤ needs ðˤ; clearly below (paired interval against seed 1
excluding zero) = it needs a voiced-obstruent emphatic neighbour. Flat XJ gives the matched control: the claim
"hybrid advantage without ðˤ" needs hybrid − flat on recall − false alarm, paired, excluding zero.

**XZS, joint holdout {zˤ, sˤ}** (zˤ panel 150 tokens; sˤ panel 57 tokens, low power). hybrid keeps and flat falls
on BOTH panels = the hybrid advantage does not depend on the nearest sibilant emphatic, and the flat arm's sˤ
result of the day was interpolation from zˤ. Both fall = nearest-neighbour dependence in both encoders. Both keep =
any encoder interpolates from the remaining emphatics (tˤ, ðˤ, rˤ): the day's zˤ flat failure then needs another
explanation. Mixed between the two panels = INCONCLUSIVE on the 57-token panel; read the zˤ panel alone.

**Relational parents (REL1, REL2).** Not compared with the campaign's shuffled arm (NDR-01). Validity gates first:
the parent does not separate zˤ from z; the SEEN arm acquires zˤ (recall − false alarm at least 0.5) and the
held-out arm acquires the other emphatics; coverage complete or bounds not crossing the decision. If a gate fails:
INCONCLUSIVE, not evidence about true cores.
- relational held-out ≈ hybrid (clearly above flat, paired; hybrid − relational small with an interval spanning
  zero): modifier-lane relations suffice for the held-out marked rate; true core features are not shown to be
  needed. Not an equivalence; says nothing about a parent with broken relations (the full map, not run tonight).
- relational held-out at the flat / parent level and below hybrid (paired interval excluding zero): true core
  geometry, or another property of the hybrid parent, contributes. Provisional until BOTH maps agree.
- between the two, or the two maps disagree: INCONCLUSIVE at parent level.
The relational map also stretches core distances (8.0 against 6.8 on the emphatics' bases): a drop cannot be
attributed to "phonetic truth" alone.

**Second hybrid parent (P2H).** Its held-out arm inside the first parent's three-seed spread, with the same low
false alarm and above the day's flat arms = the result holds on two parents (still two). At the flat level = the
result depended on one parent: every composition statement is withdrawn to "one parent". Its seen arm must acquire
first; otherwise INCONCLUSIVE.

## Fallbacks
- A relational parent fails its launcher checks → its stage is skipped; the other map still runs.
- Worker 2's queue keeper ends about 06:20 UTC, worker 1's about 08:30 UTC: entries not started by then stay
  PENDING (nothing is lost); they are restarted by `start_worker.sh` in a new session.
- Disk: each parent keeps five full states (about 25 GB) and each arm one (5 GB); worker 1 is the tight one
  (about 60 GB of new files tonight on 196 GB free). The parent wrapper refuses to start below need + 100 GB.


===== END OF INPUT. Files inlined above, in order: tools/storage/lifecycle.py; tests/test_storage_lifecycle.py; config/storage_policy.json; docs/storage.md; tools/coordinator/broker.py; tools/coordinator/tick.sh; tests/test_broker.py; experiments/r9/next/eos_label_dump.py; tests/test_eos_label_dump.py; experiments/r9/next/make_night5_entries.py; tests/test_night5_entries.py; reviews/20261211_evening/NIGHT_PLAN.md =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count (12).def label_item(*, last_phone_end_s, last_phone_aligned: bool, phone_error_to_end, energy_end_s, duration_s: float,
               max_phone_error: float = 0.5, max_energy_gap_s: float = 0.5, max_tail_gap_s: float = 0.5) -> dict:
    """Conservative content-end label from the audio (the D1 rule). -> {"end_min", "end_max", "reject", "non_speech_tail"}.
    end_min / end_max = the earlier / later of the recogniser's and the energy-based end, so the unlabelled band
    between "keep going" and "stop" covers their disagreement, WHEN they disagree by at most `max_tail_gap_s`.
    When the energy goes on for longer than that after the last aligned phone (the capped items: complete content,
    then babble or noise up to the cap), the energy is not the content end: the label is the recogniser's end alone
    and the item is flagged `non_speech_tail` (these are the items a refit must cure; with the energy end as end_max
    any stop in the tail would count as good and no frame would be labelled "stop")."""
    if last_phone_end_s is None or not last_phone_aligned:
        return {"end_min": None, "end_max": None, "reject": "last_phone_not_aligned"}
    if phone_error_to_end is None or phone_error_to_end >= max_phone_error:
        return {"end_min": None, "end_max": None, "reject": "phone_error"}
    if energy_end_s is None:
        return {"end_min": None, "end_max": None, "reject": "no_energy_end"}
    if energy_end_s < last_phone_end_s - max_energy_gap_s:
        return {"end_min": None, "end_max": None, "reject": "energy_ends_before_last_phone"}
    if last_phone_end_s > duration_s + 1.0 / FPS or energy_end_s > duration_s + 1.0 / FPS:
        return {"end_min": None, "end_max": None, "reject": "end_beyond_audio"}
    if energy_end_s > last_phone_end_s + max_tail_gap_s:
        return {"end_min": last_phone_end_s, "end_max": last_phone_end_s, "reject": None, "non_speech_tail": True}
    return {"end_min": min(last_phone_end_s, energy_end_s), "end_max": max(last_phone_end_s, energy_end_s), "reject": None, "non_speech_tail": False}



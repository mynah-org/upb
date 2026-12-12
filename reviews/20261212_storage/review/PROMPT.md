You are an independent reviewer of storage-lifecycle tooling for two research machines whose disks are full of model checkpoints. The owner wants hundreds of GiB removed TODAY from historical model families, without losing: published or final models, raw and EMA weights that were evaluated, parents needed by descendants, documented milestones, protected provenance archives, anything a pending job needs. Be adversarial and concrete; assume the first real run will be `prune-manifest ... --execute` over about 400 files (500 GiB) per machine.

THREE TOOLS, all below in full or in the relevant part:
(1) family_manifest.py — read-only: one KEEP / REMOVE decision per weight file of a family, from file names, hardlink counts, references found in text records, and an explicit milestone list.
(2) lifecycle.py `prune_manifest` — the destructive step for an owner-approved manifest (dry run unless --execute).
(3) make_snapshot.py — derives a snapshot (optimizer dropped) from a resumable checkpoint and proves tensor identity; removes nothing.

KNOWN HISTORY: the first manifest offered the training checkpoint of a PUBLISHED model as 'intermediate' (its run continued 500 steps after it); the milestone list was added for that. An earlier version treated every trainer log line 'saved X' as a reference, which kept everything; such lines are now ignored.

QUESTIONS, answer each:
A. family_manifest.py: can a file that should be kept end up REMOVE? Consider: a parent checkpoint that a child run copied or resumed from where the record uses a relative path, a symlink, `~`, a different mount prefix, or names only the run directory and step ('s4@7000'); the OWN_LINE filter dropping a line that is a real dependency (e.g. 'resumed from <ANOTHER run's file>'); the inventory threshold hiding a real dependency list (a queue file with 91 entries is treated as an inventory!); references living outside the reference roots; runs whose LAST checkpoint is not the one that matters; best_checkpoint handling; files below --min-mb; hardlink logic; directories that hold checkpoints of several runs.
B. prune_manifest: any path by which it removes a file it must not (race between check and unlink, symlinked directories, realpath vs manifest path, manifest edited, authorisation scope, anchors logic `_last_name` / `anchors`, a run whose last checkpoint is itself REMOVE-able or absent, mtime compared at 1-second resolution, live-queue check by substring, protected globs given with `~`), or by which it silently removes less/more than reported.
C. make_snapshot.py: any way the proof passes while a weight differs (digest construction, dtype handling, tensors sharing storage, non-tensor state, the float/complex branch in group_digest), or the source is modified.
D. The destructive tests: which dangerous behaviours are NOT covered.
E. Anything else that must be fixed BEFORE the first real removal, versus what can wait.
Give a numbered list of findings with severity (BLOCKER / MAJOR / MINOR), the exact code location, and a concrete failing scenario. Say explicitly whether you would allow a first --execute on group manifests after your BLOCKERs are fixed.

===== tools/storage/family_manifest.py =====
#!/usr/bin/env python3
"""Retention manifest of a historical model family, file by file (read-only; standard library; metadata and small
text files only — no weight, audio or dataset content is opened).

A RUN is a directory that holds at least one `checkpoint_<step>.pt`. Every weight file of a run gets one decision:

  KEEP    last           the checkpoint of the run's last step
          best           best_checkpoint / best_model
          export         model.safetensors and other exported inference weights
          hardlinked     the inode has another name (a frozen model, a milestone, a candidate): removing this name
                         would free nothing, and the other name shows that somebody selected it
          referenced     a record OUTSIDE the run names the file (a child's configuration, a copy or resume step of a
                         recipe, a queue entry, a script, a report, an evaluation): a parent or an evaluated checkpoint.
                         The records are listed. Not counted: a trainer's own "saved / resumed" lines, and listings
                         that name more than 60 weight files (audit inventories), which are reported apart.
          unknown        any weight file whose name no rule knows — never proposed
  REMOVE  optimizer_intermediate   optim_<step>.pt of a step that is not the last (useless without its checkpoint's
                                   continuation; the run has moved on)
          optimizer_last           optim_<last>.pt / optimizer_last.pt: needed ONLY to resume this run exactly
                                   (its own class: the owner decides per family whether continuation is plausible)
          intermediate             checkpoint_<step>.pt that is not last, best, hardlinked or referenced

References: every text file (configuration, script, log, report, manifest; at most 8 MB) under the reference roots is
searched for names of weight files. An absolute name is one file. A relative name is resolved against the record's
directory and — to stay on the safe side — against every weight file whose path ends with the same
`<directory>/<file name>` (three components when the directory is a generic `run`, `train`, …); a bare file name
never matches. A record inside the run itself is not a reference.

          milestone      named in the milestone file (published models and lineage boundaries of a training record)
usage: family_manifest.py OUT.json --family NAME=DIR [--family ...] --refs DIR [--refs ...] [--milestones FILE.json] [--min-mb 20]
The output is the input of an owner decision and of the prune step; this tool removes nothing."""
from __future__ import annotations

import json
import os
import re
import sys
import time

WEIGHT_EXT = (".pt", ".safetensors", ".ckpt", ".pth", ".bin")
TEXT_EXT = (".json", ".yaml", ".yml", ".sh", ".py", ".txt", ".log", ".md", ".jsonl", ".cfg", ".toml", ".tsv", ".csv", ".out")
SKIP_DIRS = {".git", "__pycache__", "node_modules", "site-packages", ".venv", "envs", "wav", "audio", "latents", "blobs", "snapshots"}
NAME = re.compile(r"[A-Za-z0-9_.~/+\-]*?(?:checkpoint_\d+|optim_\d+|optimizer_last|best_checkpoint|best_model|model|delta_[A-Za-z0-9_]+|inference_\d+|step_\d+)\.(?:pt|safetensors)")
CKPT = re.compile(r"checkpoint_(\d+)\.pt$")
OPTIM = re.compile(r"optim_(\d+)\.pt$")


def weights_under(root: str, min_bytes: int) -> list[dict]:
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not os.path.islink(os.path.join(d, x)))
        for f in sorted(files):
            if not f.endswith(WEIGHT_EXT):
                continue
            p = os.path.join(d, f)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if os.path.islink(p) or st.st_size < min_bytes:
                continue
            out.append({"path": p, "bytes": st.st_size, "allocated": st.st_blocks * 512, "inode": [st.st_dev, st.st_ino], "links": st.st_nlink, "mtime": int(st.st_mtime)})
    return out


OWN_LINE = re.compile(r"\bsaved\b|\bnew best\b|\bresumed from\b|no optimizer state|\bwrote\b|\bwriting\b")
INVENTORY_AT = 60


def references(roots: list[str], max_bytes: int = 8 << 20) -> tuple[dict, dict]:
    """({mention: [record, ...]}, {record: mentions} for the records left out as inventories).
    A mention is a path-like string with at least one directory, found on a line that is not a trainer's own message
    about a file it has just written or resumed ("saved …", "new best …", "resumed from …": these describe the run,
    they do not make another run depend on the file). A record that names more than INVENTORY_AT different weight
    files is a listing (an audit inventory, a manifest), not a dependency, and is reported apart."""
    found: dict[str, list[str]] = {}
    inventories: dict[str, int] = {}
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not os.path.islink(os.path.join(d, x))]
            for f in files:
                if not f.endswith(TEXT_EXT):
                    continue
                p = os.path.join(d, f)
                try:
                    if os.path.getsize(p) > max_bytes:
                        continue
                    text = open(p, encoding="utf-8", errors="ignore").read()
                except OSError:
                    continue
                mine = set()
                for line in text.splitlines():
                    if "." not in line or OWN_LINE.search(line):
                        continue
                    for m in NAME.findall(line):
                        m = os.path.normpath(os.path.expanduser(m))
                        if "/" in m:
                            mine.add(m)
                if len(mine) > INVENTORY_AT:
                    inventories[p] = len(mine); continue
                for m in mine:
                    found.setdefault(m, []).append(p)
                    if not os.path.isabs(m):
                        found.setdefault(os.path.normpath(os.path.join(d, m)), []).append(p)
    return found, inventories


GENERIC = {"run", "runs", "train", "ckpt", "ckpts", "checkpoints", "checkpoint", "out", "output", "model", "models"}


def tail_key(path: str):
    """Key for matching a RELATIVE mention by its end: two components, three when the directory name says nothing
    (every phoneme run lives in `<name>/run/`); None when even that is not available."""
    parts = path.split("/")
    if len(parts) >= 2 and parts[-2] not in GENERIC:
        return "/".join(parts[-2:])
    return "/".join(parts[-3:]) if len(parts) >= 3 else None


def decide(files: list[dict], refs: dict, milestones: list[str] | None = None) -> list[dict]:
    """Adds run, decision, reason, named_by to every weight file (pure, given the reference map).
    `milestones`: path endings (e.g. "recipe_africa/a6/run/checkpoint_00011000.pt") of checkpoints a training record
    documents — published models, lineage boundaries: always KEEP, whatever the other rules say."""
    milestones = [m.strip("/") for m in (milestones or []) if m.strip("/")]
    by_tail: dict[str, list[str]] = {}
    for m, recs in refs.items():
        if not os.path.isabs(m) and tail_key(m):               # an absolute mention names exactly one file
            by_tail.setdefault(tail_key(m), []).extend(recs)
    by_dir: dict[str, list[dict]] = {}
    for f in files:
        by_dir.setdefault(os.path.dirname(f["path"]), []).append(f)
    names_of_inode: dict[tuple, int] = {}
    for f in files:
        names_of_inode[tuple(f["inode"])] = names_of_inode.get(tuple(f["inode"]), 0) + 1
    for d, fs in by_dir.items():
        steps = [int(CKPT.search(f["path"]).group(1)) for f in fs if CKPT.search(f["path"])]
        last = max(steps) if steps else None
        for f in fs:
            n = os.path.basename(f["path"])
            recs = sorted({r for r in refs.get(f["path"], []) + refs.get(os.path.realpath(f["path"]), []) + by_tail.get(tail_key(f["path"]), []) if os.path.dirname(r) != d and not r.startswith(d + os.sep)})
            f["run"], f["run_last_step"], f["named_by"] = d, last, recs[:8]
            c, o = CKPT.search(n), OPTIM.search(n)
            if any(f["path"].endswith("/" + m) for m in milestones):
                f["decision"], f["reason"] = "KEEP", "milestone"
            elif last is None:
                f["decision"], f["reason"] = "KEEP", ("export" if n in ("model.safetensors", "best_model.safetensors") else "unknown")
            elif f["links"] > 1:
                f["decision"], f["reason"] = "KEEP", "hardlinked"
            elif recs:
                f["decision"], f["reason"] = "KEEP", "referenced"
            elif c:
                f["decision"], f["reason"] = ("KEEP", "last") if int(c.group(1)) == last else ("REMOVE", "intermediate")
            elif o or n == "optimizer_last.pt":
                f["decision"], f["reason"] = "REMOVE", ("optimizer_last" if (n == "optimizer_last.pt" or int(o.group(1)) == last) else "optimizer_intermediate")
            elif n.startswith("best"):
                f["decision"], f["reason"] = "KEEP", "best"
            elif n in ("model.safetensors",) or n.startswith(("inference_", "model")):
                f["decision"], f["reason"] = "KEEP", "export"
            else:
                f["decision"], f["reason"] = "KEEP", "unknown"
    return files


def summarise(files: list[dict]) -> dict:
    seen, total = set(), 0
    out = {"files": len(files), "allocated_gib": 0.0, "runs": len({f["run"] for f in files if f.get("run_last_step") is not None}), "by_decision": {}}
    for f in sorted(files, key=lambda x: x["decision"]):                 # KEEP first: an inode with a kept name is counted as kept
        k = f"{f['decision']}:{f['reason']}"
        e = out["by_decision"].setdefault(k, {"files": 0, "allocated_gib": 0.0}); e["files"] += 1
        if tuple(f["inode"]) in seen:
            continue                                                     # another name of an inode already counted: no further space
        seen.add(tuple(f["inode"])); total += f["allocated"]; e["allocated_gib"] += f["allocated"] / 2**30
    out["allocated_gib"] = round(total / 2**30, 1)
    for e in out["by_decision"].values():
        e["allocated_gib"] = round(e["allocated_gib"], 1)
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    out_p, fams, roots, min_mb, i, keep = argv[0], [], [], 20.0, 1, []
    while i < len(argv):
        if argv[i] == "--family":
            name, d = argv[i + 1].split("=", 1); fams.append((name, os.path.abspath(os.path.expanduser(d))))
        elif argv[i] == "--refs":
            roots.append(os.path.abspath(os.path.expanduser(argv[i + 1])))
        elif argv[i] == "--milestones":                     # JSON {"milestones": [{"path": ENDING, "why": TEXT}, ...]}
            keep = [m["path"] for m in json.load(open(argv[i + 1], encoding="utf-8"))["milestones"]]
        elif argv[i] == "--min-mb":
            min_mb = float(argv[i + 1])
        else:
            print(__doc__, file=sys.stderr); return 2
        i += 2
    if os.path.exists(out_p) or not fams or not roots:
        print("the output exists, or no family / reference root given", file=sys.stderr); return 2
    refs, inventories = references(roots)
    body = {"schema": "upb-family-manifest/2", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reference_roots": roots, "mentions": len(refs),
            "records_treated_as_inventories": inventories, "milestones": keep, "families": {}}
    for name, d in fams:
        files = decide(weights_under(d, int(min_mb * 2**20)), refs, keep)
        body["families"][name] = {"root": d, "summary": summarise(files), "files": files}
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1)
    os.replace(out_p + ".tmp", out_p)
    for name, fam in body["families"].items():
        s = fam["summary"]
        print(f"{name}: {s['allocated_gib']} GiB in {s['files']} weight files, {s['runs']} runs")
        for k, e in sorted(s["by_decision"].items(), key=lambda x: -x[1]["allocated_gib"]):
            print(f"    {k:32} {e['allocated_gib']:8.1f} GiB  {e['files']:5d} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

===== tools/storage/lifecycle.py (helpers used by the prune) =====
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



def match(path: str, globs: list[str]) -> bool:
    """Globs may start with `~/` (the home of whoever runs the tool): a policy file carries no machine path."""
    return any(fnmatch.fnmatchcase(path, os.path.expanduser(g)) for g in globs)



def open_files() -> set | None:
    """(device, inode) of every file some process has open, or None when that cannot be known (no /proc)."""
    if not os.path.isdir("/proc"):
        return None
    out = set()
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    st = os.stat(f"/proc/{pid}/fd/{fd}")
                    out.add((st.st_dev, st.st_ino))
            except OSError:
                continue
    return out



===== tools/storage/lifecycle.py (prune_manifest and its command) =====
GROUP_REASONS = ("intermediate", "optimizer_intermediate", "optimizer_last")


def live_text(queue_files: list[str]) -> str | None:
    """Every entry of the given queue files that is not final, as text; None when a queue cannot be read (fail closed)."""
    out = []
    for q in queue_files:
        try:
            for e in json.load(open(q, encoding="utf-8")):
                if isinstance(e, dict) and e.get("status") in LIVE_STATES:
                    out.append(json.dumps(e, ensure_ascii=False))
        except (OSError, ValueError):
            return None
    return "\n".join(out)


def prune_manifest(manifest_path: str, auth: dict, policy_protected: list[str], queue_files: list[str], execute: bool = False, is_open=open_files, hasher=sha256_file) -> dict:
    """Remove the files an owner approved from a family manifest (tools/storage/family_manifest.py). Dry run unless
    `execute`. The authorisation names the manifest by sha256, the families and the reasons it covers, and who gave it:
      {"manifest_sha256": "...", "mode": "delete", "authorised": "who, when", "families": [...], "reasons": [...]}
    A file is removed only if ALL hold at the moment of removal: the manifest says REMOVE with an authorised reason in
    an authorised family; it is a regular file with the manifest's size, inode and modification time and ONE name;
    it is under the family's root and under no protected path; no live queue entry names it; no process has it open;
    its run still holds the kept last checkpoint of the manifest (same inode), so a run never loses its end; the queues
    and the open files can be read. Its sha256 is computed before the removal and written in the report (tombstone).
    Anything else is skipped with its reason; nothing is ever moved, overwritten or truncated."""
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
    live = live_text(queue_files)
    done, skipped, freed, would = [], [], 0, 0
    for name in sorted(fams):
        fam = body["families"][name]
        root = os.path.realpath(fam["root"]) + os.sep
        anchors = {}
        for f in fam["files"]:
            if f["decision"] == "KEEP" and f["reason"] in ("last", "milestone", "hardlinked", "referenced") and f.get("run_last_step") is not None \
                    and os.path.basename(f["path"]) == _last_name(fam["files"], f["run"]):
                anchors[f["run"]] = f
        for f in fam["files"]:
            if f["decision"] != "REMOVE" or f["reason"] not in reasons:
                continue
            p, why = f["path"], None
            try:
                st = os.stat(p, follow_symlinks=False)
            except OSError:
                st = None
            a = anchors.get(f["run"])
            try:
                a_st = os.stat(a["path"], follow_symlinks=False) if a else None
            except OSError:
                a_st = None
            busy = is_open()
            if st is None:
                why = "no longer there"
            elif not stat.S_ISREG(st.st_mode):
                why = "not a regular file"
            elif st.st_size != f["bytes"] or [st.st_dev, st.st_ino] != list(f["inode"]) or int(st.st_mtime) != f["mtime"]:
                why = "changed since the manifest"
            elif st.st_nlink != 1:
                why = "has another name now"
            elif not os.path.realpath(p).startswith(root):
                why = "outside the family's root"
            elif match(p, policy_protected) or match(os.path.realpath(p), policy_protected):
                why = "protected path"
            elif live is None:
                why = "a queue file cannot be read"
            elif p in live or os.path.realpath(p) in live:
                why = "named by a live queue entry"
            elif a is None or a_st is None or [a_st.st_dev, a_st.st_ino] != list(a["inode"]) or a_st.st_size != a["bytes"]:
                why = "the run's kept last checkpoint is missing or changed"
            elif busy is None:
                why = "open files cannot be listed on this system"
            elif (st.st_dev, st.st_ino) in busy:
                why = "open by a process"
            if why:
                skipped.append({"path": p, "why": why}); continue
            would += f["allocated"]
            if not execute:
                done.append({"path": p, "allocated": f["allocated"], "family": name, "reason": f["reason"], "dry_run": True}); continue
            h = hasher(p)
            st2 = os.stat(p, follow_symlinks=False)
            if (st2.st_size, st2.st_ino, st2.st_mtime_ns) != (st.st_size, st.st_ino, st.st_mtime_ns):
                skipped.append({"path": p, "why": "changed while it was hashed"}); continue
            os.unlink(p)
            done.append({"path": p, "allocated": f["allocated"], "bytes": f["bytes"], "sha256": h, "family": name, "reason": f["reason"], "run_kept_checkpoint": a["path"]})
            freed += f["allocated"]
    return {"schema": "upb-storage-prune-manifest/1", "manifest": os.path.abspath(manifest_path), "manifest_sha256": digest, "authorised": auth["authorised"], "families": sorted(fams),
            "reasons": sorted(reasons), "executed": bool(execute), "removed" if execute else "would_remove": done, "skipped": skipped,
            "freed_bytes": freed, "would_free_bytes": would, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _last_name(files: list[dict], run: str) -> str | None:
    """File name of the run's last-step checkpoint in a family manifest (the file whose loss a prune must never cause)."""
    import re
    best = None
    for f in files:
        m = re.search(r"checkpoint_(\d+)\.pt$", f["path"])
        if f["run"] == run and m and int(m.group(1)) == f.get("run_last_step"):
            best = os.path.basename(f["path"])
    return best



    elif cmd == "prune-manifest":       # prune-manifest MANIFEST AUTHORISATION.json POLICY.json OUT.json QUEUE.json [...] [--execute]
        ex = "--execute" in a
        a = [x for x in a if x != "--execute"]
        if len(a) < 5 or os.path.exists(a[3]):
            raise SystemExit("usage: prune-manifest MANIFEST AUTHORISATION.json POLICY.json OUT.json QUEUE.json [QUEUE.json ...] [--execute]   (OUT must not exist; without --execute nothing is removed)")
        rep = prune_manifest(a[0], json.load(open(a[1])), json.load(open(a[2])).get("protected") or [], a[4:], execute=ex)
        write_json(a[3], rep)
        print(json.dumps({"executed": rep["executed"], "files": len(rep.get("removed") or rep.get("would_remove") or []), "skipped": len(rep["skipped"]), "freed_gib": round(rep["freed_bytes"] / 2 ** 30, 2), "would_free_gib": round(rep["would_free_bytes"] / 2 ** 30, 2)}))

===== tools/storage/make_snapshot.py =====
#!/usr/bin/env python3
"""Scientific snapshot of a resumable checkpoint: the same payload WITHOUT the optimizer state (half of the file),
with the proof that every weight is unchanged. Worker only (loads the checkpoint with torch on the CPU).

  make      SOURCE.pt OUT.pt      write the snapshot and its index (OUT.json); never touches SOURCE
  verify    SOURCE.pt SNAPSHOT.pt recompute the proof from the two files; exit 0 only if every tensor is equal
  check     SNAPSHOT.pt           the snapshot against its own index (file hash and per-group tensor digests), for
                                  the time when the source no longer exists

Kept, tensor for tensor: `model` (raw weights), `ema`, `cpe` (encoder) and every non-tensor field (schema, step,
configuration, sampler and RNG state). Dropped: `optimizer` only (set to None, named in `snapshot.dropped`).
A snapshot can be evaluated and can be the PARENT of a new run (both read model / ema / cpe); it cannot RESUME its
own run, by design. This tool removes nothing: deleting a source is a separate, authorised step of the lifecycle
tool, and only after `verify` passed and the snapshot's index is stored.
Refused: a source that is already a snapshot, a source without raw weights or encoder, an existing output, a source
whose sha256 differs from its index file when one is beside it, a source that changes while it is read.
exit: 0 ok · 2 usage · 3 refused · 4 proof failed"""
from __future__ import annotations

import hashlib
import json
import os
import sys

SCHEMA = "upb-snapshot-index/1"
GROUPS = ("model", "ema", "cpe")
DROPPED = ("optimizer",)


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def group_digest(state) -> dict:
    """{"tensors": n, "sha256": digest over (name, dtype, shape, bytes) in sorted name order}; None for a missing group."""
    if state is None:
        return None
    h, n = hashlib.sha256(), 0
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes() if t.dtype.is_floating_point or not t.dtype.is_complex else t.view_as_real().numpy().tobytes())
        n += 1
    return {"tensors": n, "sha256": h.hexdigest()}


def digests(ck: dict) -> dict:
    return {g: group_digest(ck.get(g)) for g in GROUPS}


def load(path: str) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def make(src: str, out: str) -> tuple[int, dict]:
    import torch
    if os.path.exists(out) or os.path.exists(out + ".tmp") or os.path.exists(os.path.splitext(out)[0] + ".json"):
        return 3, {"refused": "the output, its temporary file or its index exists"}
    before = os.stat(src)
    src_sha = sha256_file(src)
    idx = os.path.splitext(src)[0] + ".json"
    if os.path.exists(idx):
        recorded = (json.load(open(idx, encoding="utf-8")) or {}).get("full_sha256")
        if recorded and recorded != src_sha:
            return 3, {"refused": f"the source's sha256 differs from its index file ({idx})"}
    ck = load(src)
    if not isinstance(ck, dict) or ck.get("snapshot"):
        return 3, {"refused": "the source is not a checkpoint payload, or is already a snapshot"}
    if not ck.get("model") or not ck.get("cpe"):
        return 3, {"refused": "the source has no raw weights or no encoder"}
    d = digests(ck)
    snap = {k: v for k, v in ck.items() if k not in DROPPED}
    for k in DROPPED:
        snap[k] = None
    snap["snapshot"] = {"schema": SCHEMA, "of_sha256": src_sha, "dropped": list(DROPPED), "digests": d}
    torch.save(snap, out + ".tmp")
    after = os.stat(src)
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        os.remove(out + ".tmp")
        return 3, {"refused": "the source changed while it was read"}
    back = load(out + ".tmp")
    d2 = digests(back)
    other_ok = all(_same(ck.get(k), back.get(k)) for k in ck if k not in GROUPS + DROPPED)
    if d2 != d or not other_ok or any(back.get(k) is not None for k in DROPPED):
        os.remove(out + ".tmp")
        return 4, {"failed": "the written snapshot does not read back equal to the source", "groups": {g: d[g] == d2[g] for g in GROUPS}, "other_fields_equal": other_ok}
    os.replace(out + ".tmp", out)
    index = {"schema": SCHEMA, "snapshot": os.path.abspath(out), "snapshot_sha256": sha256_file(out), "snapshot_bytes": os.path.getsize(out), "source": os.path.abspath(src),
             "source_sha256": src_sha, "source_bytes": before.st_size, "step": ck.get("step"), "payload_schema": ck.get("schema"), "dropped": list(DROPPED), "digests": d,
             "has_ema": bool(ck.get("ema")), "resume": "refused by design: no optimizer state"}
    with open(os.path.splitext(out)[0] + ".json.tmp", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    os.replace(os.path.splitext(out)[0] + ".json.tmp", os.path.splitext(out)[0] + ".json")
    return 0, index


def _same(a, b) -> bool:
    import torch
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def verify(src: str, snap: str) -> tuple[int, dict]:
    a, b = load(src), load(snap)
    da, db = digests(a), digests(b)
    meta = b.get("snapshot") or {}
    other = all(_same(a.get(k), b.get(k)) for k in a if k not in GROUPS + DROPPED)
    ok = (da == db and other and meta.get("of_sha256") == sha256_file(src) and meta.get("digests") == da and all(b.get(k) is None for k in DROPPED)
          and set(b) == set(a) | {"snapshot"})
    return (0 if ok else 4), {"equal": ok, "groups": {g: da[g] == db[g] for g in GROUPS}, "other_fields_equal": other, "names_the_source": meta.get("of_sha256") == sha256_file(src)}


def check(snap: str) -> tuple[int, dict]:
    idx = os.path.splitext(snap)[0] + ".json"
    if not os.path.exists(idx):
        return 3, {"refused": "no index beside the snapshot"}
    index = json.load(open(idx, encoding="utf-8"))
    b = load(snap)
    ok = index.get("schema") == SCHEMA and sha256_file(snap) == index.get("snapshot_sha256") and digests(b) == index.get("digests") == (b.get("snapshot") or {}).get("digests")
    return (0 if ok else 4), {"intact": ok, "source_sha256": index.get("source_sha256")}


def main(argv: list[str]) -> int:
    cmds = {"make": (make, 2), "verify": (verify, 2), "check": (check, 1)}
    if not argv or argv[0] not in cmds or len(argv) != cmds[argv[0]][1] + 1:
        print(__doc__, file=sys.stderr); return 2
    rc, body = cmds[argv[0]][0](*argv[1:])
    print(json.dumps(body, indent=1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

===== config/storage_milestones.json =====
{
 "schema": "upb-storage-milestones/1",
 "note": "Checkpoints a training record documents: always kept by tools/storage/family_manifest.py. Source: the phoneme TTS training record, section 1.2 (verified lineage of the published models). Mixed21 / Mixed23 milestones are hardlinked into milestones/ and candidates_20261126/ and are kept as hardlinked.",
 "milestones": [
  {
   "path": "recipe_eu/s1/run/checkpoint_00002000.pt",
   "why": "EU14 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_eu/s2/run/checkpoint_00004000.pt",
   "why": "EU14 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_eu/s3/run/checkpoint_00005000.pt",
   "why": "EU14 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_eu/s4/run/checkpoint_00007000.pt",
   "why": "EU14 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_eu/s5/run/checkpoint_00008000.pt",
   "why": "EU14 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_eu/s6/run/checkpoint_00011000.pt",
   "why": "EU14 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_eu/s7/run/checkpoint_00012000.pt",
   "why": "EU14 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_eu/s8/run/checkpoint_00013500.pt",
   "why": "EU14 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_eu/s9/run/checkpoint_00015000.pt",
   "why": "EU14 lineage boundary (training record 1.2); PUBLISHED EU14"
  },
  {
   "path": "recipe_africa/a1/run/checkpoint_00005500.pt",
   "why": "AFR7 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_africa/a2/run/checkpoint_00006500.pt",
   "why": "AFR7 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_africa/a3/run/checkpoint_00008000.pt",
   "why": "AFR7 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_africa/a4/run/checkpoint_00008500.pt",
   "why": "AFR7 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_africa/a5/run/checkpoint_00010000.pt",
   "why": "AFR7 lineage boundary (training record 1.2)"
  },
  {
   "path": "recipe_africa/a6/run/checkpoint_00011000.pt",
   "why": "AFR7 lineage boundary (training record 1.2); PUBLISHED AFR7"
  },
  {
   "path": "recipe_eu/euB_054/run/checkpoint_00001000.pt",
   "why": "euB@1000: parent of the Mixed21 arm B2 (training record 1.2)"
  },
  {
   "path": "recipe_eu/s9/run/optim_00015000.pt",
   "why": "optimizer state of the PUBLISHED EU14 checkpoint: the one place where continuing a historical run is plausible"
  },
  {
   "path": "recipe_africa/a6/run/optim_00011000.pt",
   "why": "optimizer state of the PUBLISHED AFR7 checkpoint, same reason"
  }
 ]
}
===== config/storage_policy.json =====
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

===== tests/test_prune_manifest.py =====
"""Destructive step of the storage lifecycle on an isolated tree: an approved group is removed file by file, and every
condition that must stop a removal does (pure; nothing outside tmp_path is touched)."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "storage" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


L, M = load("lifecycle"), load("family_manifest")
PROT = ["*/protected/*"]
NOT_OPEN = lambda: set()   # noqa: E731


def setup(tmp_path, extra=None):
    fam = tmp_path / "fam"
    for run, steps in (("a", (500, 1000, 1500)), ("b", (1000, 2000))):
        for s in steps:
            for kind in ("checkpoint", "optim"):
                p = fam / run / "run" / f"{kind}_{s:08d}.pt"; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(f"{run}{kind}{s}".encode() * 50)
    (fam / "a" / "run" / "best_checkpoint.pt").write_bytes(b"best" * 50)
    if extra:
        extra(fam)
    man = tmp_path / "manifest.json"
    assert M.main([str(man), "--family", f"fam={fam}", "--refs", str(tmp_path / "records"), "--min-mb", "0"]) == 0
    q = tmp_path / "queue.json"; q.write_text("[]")
    auth = {"manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(), "mode": "delete", "authorised": "owner, test", "families": ["fam"], "reasons": ["intermediate", "optimizer_intermediate"]}
    return fam, man, q, auth


def names(fam):
    return sorted(str(p.relative_to(fam)) for p in fam.rglob("*.pt"))


def test_dry_run_removes_nothing_and_execute_removes_exactly_the_authorised_classes(tmp_path):
    (tmp_path / "records").mkdir()
    fam, man, q, auth = setup(tmp_path)
    before = names(fam)
    rep = L.prune_manifest(str(man), auth, PROT, [str(q)], execute=False, is_open=NOT_OPEN)
    assert names(fam) == before and not rep["executed"] and rep["freed_bytes"] == 0 and len(rep["would_remove"]) == 6 and rep["would_free_bytes"] > 0
    rep = L.prune_manifest(str(man), auth, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    left = names(fam)
    assert left == ["a/run/best_checkpoint.pt", "a/run/checkpoint_00001500.pt", "a/run/optim_00001500.pt", "b/run/checkpoint_00002000.pt", "b/run/optim_00002000.pt"]
    assert len(rep["removed"]) == 6 and all(len(r["sha256"]) == 64 and r["run_kept_checkpoint"].endswith(("checkpoint_00001500.pt", "checkpoint_00002000.pt")) for r in rep["removed"])
    again = L.prune_manifest(str(man), auth, PROT, [str(q)], execute=True, is_open=NOT_OPEN)          # a second run finds nothing left to remove
    assert not again["removed"] and {s["why"] for s in again["skipped"]} == {"no longer there"} and names(fam) == left


def test_the_optimizer_of_the_last_step_needs_its_own_authorisation(tmp_path):
    (tmp_path / "records").mkdir()
    fam, man, q, auth = setup(tmp_path)
    L.prune_manifest(str(man), {**auth, "reasons": ["optimizer_last"]}, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    assert "a/run/optim_00001500.pt" not in names(fam) and "a/run/optim_00000500.pt" in names(fam) and "a/run/checkpoint_00000500.pt" in names(fam)


@pytest.mark.parametrize("case", ["changed", "relinked", "protected", "live", "open", "anchor_gone", "anchor_replaced", "queue_unreadable", "open_unknown"])
def test_every_stop_condition_stops_the_removal(tmp_path, case):
    (tmp_path / "records").mkdir()
    fam, man, q, auth = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    prot, is_open, queues, why = PROT, NOT_OPEN, [str(q)], None
    if case == "changed":
        target.write_bytes(b"other content of another size"); why = "changed since the manifest"
    elif case == "relinked":
        os.link(target, tmp_path / "milestone.pt"); why = "has another name now"
    elif case == "protected":
        prot = [str(fam / "a") + "/*"]; why = "protected path"
    elif case == "live":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": f"eval {target}"}, {"id": "y", "status": "PASS", "command": "old"}])); why = "named by a live queue entry"
    elif case == "open":
        st = target.stat(); is_open = lambda: {(st.st_dev, st.st_ino)}; why = "open by a process"   # noqa: E731
    elif case == "anchor_gone":
        (fam / "a" / "run" / "checkpoint_00001500.pt").unlink(); why = "the run's kept last checkpoint is missing or changed"
    elif case == "anchor_replaced":
        a = fam / "a" / "run" / "checkpoint_00001500.pt"; a.unlink(); a.write_bytes(b"rewritten"); why = "the run's kept last checkpoint is missing or changed"
    elif case == "queue_unreadable":
        q.write_text("{not json"); why = "a queue file cannot be read"
    elif case == "open_unknown":
        is_open = lambda: None; why = "open files cannot be listed on this system"   # noqa: E731
    rep = L.prune_manifest(str(man), auth, prot, queues, execute=True, is_open=is_open)
    assert target.exists() or case == "changed"
    assert any(s["path"] == str(target) and s["why"] == why for s in rep["skipped"]), rep["skipped"][:3]
    if case in ("anchor_gone", "anchor_replaced", "protected"):                                # the whole run a is left alone, run b is still pruned
        assert (fam / "a" / "run" / "optim_00000500.pt").exists() and not (fam / "b" / "run" / "checkpoint_00001000.pt").exists()
    if case in ("queue_unreadable", "open_unknown"):
        assert not rep["removed"]


def test_authorisations_that_do_not_fit_are_refused_before_anything_is_touched(tmp_path):
    (tmp_path / "records").mkdir()
    fam, man, q, auth = setup(tmp_path)
    before = names(fam)
    for bad in ({**auth, "manifest_sha256": "0" * 64}, {**auth, "mode": "dry"}, {**auth, "authorised": " "}, {**auth, "families": ["other"]}, {**auth, "families": []},
                {**auth, "reasons": ["last"]}, {**auth, "reasons": []}):
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), bad, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), auth, [], [str(q)], execute=True, is_open=NOT_OPEN)
    man.write_text(man.read_text() + " ")                                                       # the manifest was edited after the approval
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), auth, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    assert names(fam) == before


def test_kept_files_are_never_removed_whatever_the_authorisation_says(tmp_path):
    """References, hardlinks, best and last stay even with every reason authorised."""
    (tmp_path / "records").mkdir()

    def extra(fam):
        (tmp_path / "records" / "child.sh").write_text(f"cp {fam}/a/run/checkpoint_00000500.pt somewhere\n")
        os.link(fam / "b" / "run" / "checkpoint_00001000.pt", tmp_path / "frozen.pt")
    fam, man, q, auth = setup(tmp_path, extra)
    L.prune_manifest(str(man), {**auth, "reasons": list(L.GROUP_REASONS)}, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    assert names(fam) == ["a/run/best_checkpoint.pt", "a/run/checkpoint_00000500.pt", "a/run/checkpoint_00001500.pt", "b/run/checkpoint_00001000.pt", "b/run/checkpoint_00002000.pt"]

===== tests/test_family_manifest.py =====
"""family_manifest.py: what a historical run keeps and what it offers for removal, on a synthetic tree (pure)."""
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("family_manifest", ROOT / "tools" / "storage" / "family_manifest.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def put(p: Path, n=3000):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x" * n)


def tree(tmp_path):
    fam = tmp_path / "fam"
    for s in (1000, 2000, 3000):
        put(fam / "s4" / f"checkpoint_{s:06d}.pt"); put(fam / "s4" / f"optim_{s:06d}.pt")
    put(fam / "s4" / "best_checkpoint.pt"); put(fam / "s4" / "model.safetensors"); put(fam / "s4" / "strange_weights.pt")
    for s in (500, 1000):
        put(fam / "s5" / f"checkpoint_{s:06d}.pt"); put(fam / "s5" / f"optim_{s:06d}.pt")
    (fam / "s5" / "config.yaml").write_text("init: ../s4/checkpoint_002000.pt\nnote: own file checkpoint_000500.pt\n")
    (fam / "s4" / "progress.log").write_text("saved s4/checkpoint_001000.pt\n")                 # the run's own record: not a reference
    os.makedirs(tmp_path / "frozen"); os.link(fam / "s5" / "checkpoint_000500.pt", tmp_path / "frozen" / "m.pt")
    put(fam / "exports" / "model.safetensors")
    return fam


def by_name(files):
    return {"/".join(f["path"].split("/")[-2:]): (f["decision"], f["reason"]) for f in files}


def test_decisions_per_file(tmp_path):
    fam = tree(tmp_path)
    d = by_name(M.decide(M.weights_under(str(fam), 1), M.references([str(tmp_path)])[0]))
    assert d["s4/checkpoint_003000.pt"] == ("KEEP", "last") and d["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    assert d["s4/checkpoint_002000.pt"] == ("KEEP", "referenced")                       # the parent of s5
    assert d["s4/optim_001000.pt"] == ("REMOVE", "optimizer_intermediate") and d["s4/optim_002000.pt"] == ("REMOVE", "optimizer_intermediate")
    assert d["s4/optim_003000.pt"] == ("REMOVE", "optimizer_last")
    assert d["s4/best_checkpoint.pt"] == ("KEEP", "best") and d["s4/model.safetensors"] == ("KEEP", "export") and d["s4/strange_weights.pt"] == ("KEEP", "unknown")
    assert d["s5/checkpoint_000500.pt"] == ("KEEP", "hardlinked") and d["s5/checkpoint_001000.pt"] == ("KEEP", "last")
    assert d["exports/model.safetensors"] == ("KEEP", "export")


def test_a_bare_file_name_is_not_a_reference_and_the_output_is_never_overwritten(tmp_path):
    fam = tree(tmp_path)
    (tmp_path / "note.md").write_text("we looked at checkpoint_001000.pt once\n")
    (tmp_path / "other.log").write_text(f"[INFO] saved {fam}/s4/checkpoint_001000.pt\n[INFO] resumed from {fam}/s4/checkpoint_001000.pt (step 1000)\n")     # a trainer's own lines
    (tmp_path / "inventory.json").write_text("\n".join(f"{fam}/s4/checkpoint_001000.pt and /x/r{i}/checkpoint_000001.pt" for i in range(70)))
    d = by_name(M.decide(M.weights_under(str(fam), 1), M.references([str(tmp_path)])[0]))
    assert d["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    out = tmp_path / "m.json"
    args = [str(out), "--family", f"fam={fam}", "--refs", str(tmp_path), "--min-mb", "0"]
    assert M.main(args) == 0 and M.main(args) == 2
    body = json.loads(out.read_text())
    s = body["families"]["fam"]["summary"]
    assert s["runs"] == 2 and s["by_decision"]["REMOVE:optimizer_intermediate"]["files"] == 3 and s["by_decision"]["KEEP:referenced"]["files"] == 1
    assert str(tmp_path / "inventory.json") in body["records_treated_as_inventories"]
    assert M.main([str(tmp_path / "x.json")]) == 2


def test_generic_run_directories_do_not_make_every_run_depend_on_every_log(tmp_path):
    """Phoneme runs all live in <name>/run/: a relative mention `run/checkpoint_…` in one run's recipe must not keep the others."""
    for name in ("a", "b"):
        for s in (500, 1000):
            put(tmp_path / "fam" / name / "run" / f"checkpoint_{s:08d}.pt")
    (tmp_path / "fam" / "b" / "recipe.sh").write_text("cp ../a/run/checkpoint_00000500.pt run/start.pt\npython eval.py run/checkpoint_00000500.pt\n")
    d = {"/".join(f["path"].split("/")[-3:]): (f["decision"], f["reason"]) for f in M.decide(M.weights_under(str(tmp_path / "fam"), 1), M.references([str(tmp_path)])[0])}
    assert d["a/run/checkpoint_00000500.pt"] == ("KEEP", "referenced")              # the parent that b copies
    assert d["b/run/checkpoint_00000500.pt"] == ("KEEP", "referenced")              # b's own recipe evaluates it (the recipe sits outside b/run)
    (tmp_path / "fam" / "b" / "recipe.sh").write_text("cp ../a/run/checkpoint_00000500.pt run/start.pt\n")
    d = {"/".join(f["path"].split("/")[-3:]): (f["decision"], f["reason"]) for f in M.decide(M.weights_under(str(tmp_path / "fam"), 1), M.references([str(tmp_path)])[0])}
    assert d["b/run/checkpoint_00000500.pt"] == ("REMOVE", "intermediate") and d["a/run/checkpoint_00000500.pt"] == ("KEEP", "referenced")


def test_a_documented_milestone_is_kept_even_when_it_looks_intermediate(tmp_path):
    """The published checkpoint of a run whose training went on after it (a6@11000, last step 11500) must not be offered."""
    fam = tmp_path / "recipe_africa"
    for s in (10500, 11000, 11500):
        put(fam / "a6" / "run" / f"checkpoint_{s:08d}.pt"); put(fam / "a6" / "run" / f"optim_{s:08d}.pt")
    d = by3 = {"/".join(f["path"].split("/")[-2:]): (f["decision"], f["reason"]) for f in M.decide(M.weights_under(str(fam), 1), {}, ["recipe_africa/a6/run/checkpoint_00011000.pt"])}
    assert d["run/checkpoint_00011000.pt"] == ("KEEP", "milestone") and d["run/checkpoint_00010500.pt"] == ("REMOVE", "intermediate") and d["run/checkpoint_00011500.pt"] == ("KEEP", "last")
    assert d["run/optim_00011000.pt"] == ("REMOVE", "optimizer_intermediate")
    ms = tmp_path / "ms.json"; ms.write_text(json.dumps({"milestones": [{"path": "recipe_africa/a6/run/checkpoint_00011000.pt", "why": "published"}]}))
    out = tmp_path / "o.json"
    assert M.main([str(out), "--family", f"f={fam}", "--refs", str(tmp_path), "--milestones", str(ms), "--min-mb", "0"]) == 0
    assert json.loads(out.read_text())["families"]["f"]["summary"]["by_decision"]["KEEP:milestone"]["files"] == 1

===== how the groups were computed from the manifests (ad-hoc script, run on each machine) =====
#!/usr/bin/env python3
"""Read-only: cleanup groups from the family manifests + the storage policy's protected globs + live queue entries."""
import collections, fnmatch, glob, json, os, re, sys
home = os.path.expanduser("~"); A = home + "/storage_audit_20261212"
pol = json.load(open(home + "/upb/config/storage_policy.json"))
prot = [g.replace("~", home) for g in pol["protected"]]
live = ""
for q in glob.glob(home + "/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/*.json"):
    try:
        for e in json.load(open(q)):
            if isinstance(e, dict) and e.get("status") in ("PENDING", "RUNNING", "HELD"):
                live += json.dumps(e)
    except Exception:
        pass
files = []
for f in (sorted(glob.glob(A + "/family_manifest_*.json"))[-1], sorted(glob.glob(A + "/r9_manifest_*.json"))[-1]):
    d = json.load(open(f))
    for n, fam in d["families"].items():
        for x in fam["files"]:
            files.append({**x, "family": n})
seen = set(); groups = collections.defaultdict(lambda: {"gib": 0.0, "files": 0, "runs": set(), "kept_gib": 0.0, "kept": collections.Counter(), "live": 0, "protected_gib": 0.0, "rows": []})
kept_inodes = {tuple(x["inode"]) for x in files if x["decision"] == "KEEP"}
for x in files:
    fam = x["family"]
    g = groups[fam]
    ino = tuple(x["inode"])
    if x["decision"] == "KEEP":
        if ino not in seen:
            seen.add(ino); g["kept_gib"] += x["allocated"] / 2**30; g["kept"][x["reason"]] += 1
        continue
    if ino in kept_inodes or ino in seen:
        continue
    seen.add(ino)
    p = any(fnmatch.fnmatch(x["path"], pat) for pat in prot)
    is_live = x["path"] in live
    cls = x["reason"] + ("|PROTECTED" if p else "") + ("|LIVE" if is_live else "")
    g["rows"].append((cls, round(x["allocated"] / 2**30, 3), x["path"].replace(home, "~"), x["run_last_step"]))
    if p: g["protected_gib"] += x["allocated"] / 2**30
    elif is_live: g["live"] += 1
    else:
        g["gib"] += x["allocated"] / 2**30; g["files"] += 1; g["runs"].add(x["run"])
out = {}
for fam, g in groups.items():
    by = collections.Counter()
    for cls, gib, path, last in g["rows"]:
        by[cls] += gib
    out[fam] = {"removable_gib": round(g["gib"], 1), "files": g["files"], "runs": len(g["runs"]), "by_class_gib": {k: round(v, 1) for k, v in by.items()}, "kept_gib": round(g["kept_gib"], 1), "kept": dict(g["kept"]), "live_excluded": g["live"], "protected_gib": round(g["protected_gib"], 1)}
    with open(A + "/group_" + fam + ".tsv", "w") as f:
        f.write("class\tallocated_gib\tpath\trun_last_step\n" + "".join("%s\t%s\t%s\t%s\n" % r for r in sorted(g["rows"], key=lambda r: r[2])))
json.dump(out, open(A + "/groups.json", "w"), indent=1)
tot = 0
for fam, o in sorted(out.items(), key=lambda x: -x[1]["removable_gib"]):
    if o["removable_gib"] + o["protected_gib"] < 2: continue
    tot += o["removable_gib"]
    print("%6.0f  %-40s files %4d runs %3d  %s | kept %.0f GiB %s | protected-not-proposed %.0f live %d" % (o["removable_gib"], fam, o["files"], o["runs"], o["by_class_gib"], o["kept_gib"], o["kept"], o["protected_gib"], o["live_excluded"]))
print("TOTAL removable (not protected, not live):", round(tot))

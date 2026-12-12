#!/usr/bin/env python3
"""Retention manifest of a historical model family, file by file (read-only; standard library; metadata and small
text files only — no weight, audio or dataset content is opened).

A RUN is a directory that holds at least one `checkpoint_<step>.pt` (exact name). Every weight file gets one decision:

  KEEP    milestone      named in the milestone file (published models and lineage boundaries of a training record)
          symlink_target a symbolic link (anywhere under the family or the reference roots) points to it or to a
                         directory above it
          hardlinked     the inode has another name (a frozen model, a milestone, a candidate)
          referenced     a record that is not the run's own names the file: a child's copy or resume step, a queue
                         entry, a script, a report, an evaluation — the records are listed
          last           the checkpoint of the run's highest step
          newest         the most recently written checkpoint of the run when that is not the highest step
          best / export  best_* and exported inference weights
          unknown        any weight file whose name no rule knows (also best_checkpoint_<step>.pt and the like), and
                         EVERY file of a run that holds an empty or short checkpoint (under 90 % of its largest)
  REMOVE  optimizer_intermediate   optim_<step>.pt of a step that is not the last
          optimizer_last           optim_<last>.pt / optimizer_last.pt: needed ONLY to resume this run exactly
          intermediate             checkpoint_<step>.pt that is none of the above

References: every text record of at most 64 MB under the reference roots is searched for names of weight files with
at least one directory. A name matches a file exactly (also through symbolic links), or by its END — two path
components, three when the directory is a generic `run`, `train`, … — so that another home, a mount prefix, a
`${VAR}/…` template or a relative path still match; a relative name is also resolved against the record's directory
and three levels above it. Not a reference: a record directly in the run's directory or its `logs/` (the run's own
progress), a line of a LOG file that says a file was just written ("saved …", "new best …"), and the listings of
storage audits (by file name). "resumed from X" IS a reference. Records that could not be read are printed and
stored in the manifest; so are milestones that matched no file.

Limits, stated: a dependency recorded only on another machine, in a file type that is not searched, or by run name
and step without a path ("s4@7000") is NOT seen — the milestone file and the reading of each family's manifest
against its training record are the defence there.

usage: family_manifest.py OUT.json --family NAME=DIR [--family ...] --refs DIR [--refs ...] [--milestones FILE.json] [--min-mb 20]
The output is the input of an owner decision and of the prune step; this tool removes nothing."""
from __future__ import annotations

import json
import os
import re
import sys
import time

WEIGHT_EXT = (".pt", ".safetensors", ".ckpt", ".pth", ".bin")
TEXT_EXT = (".json", ".yaml", ".yml", ".sh", ".py", ".txt", ".log", ".md", ".jsonl", ".cfg", ".toml", ".tsv", ".csv", ".out", ".ipynb", ".slurm")
SKIP_DIRS = {".git", "__pycache__", "node_modules", "site-packages", ".venv", "envs", "wav", "audio", "latents", "blobs"}
NAME = re.compile(r"[A-Za-z0-9_.~/+\-]*?(?:checkpoint_\d+|optim_\d+|optimizer_last|best_checkpoint|best_model|model|delta_[A-Za-z0-9_]+|inference_\d+|step_\d+)\.(?:pt|safetensors)")
CKPT = re.compile(r"checkpoint_(\d+)\.pt")                   # used with fullmatch on the FILE NAME: best_checkpoint_7000.pt is not one
OPTIM = re.compile(r"optim_(\d+)\.pt")
# the lab trainer's own message about a file it has just written ("… training.checkpointing] saved PATH", "… new best
# loss=… at step N: saved PATH"); honoured ONLY in log files. Nothing else is ignored: "resumed from X", "loaded X",
# "evaluated X; saved report" are references.
OWN_LINE = re.compile(r"training\.checkpointing\]\s+(?:saved|new best[^:]*:\s*saved)\s")
OWN_FILES = re.compile(r"progress\.jsonl|args\.yaml|config\.json|telemetry\.jsonl|checkpoint_\d+\.json|train[A-Za-z0-9_.\-]*\.log")
TRAIN_LOG = re.compile(r"train[A-Za-z0-9_.\-]*\.log")
# listings made by storage audits themselves: naming a file there is not a dependency. By NAME, never by size.
INVENTORY_NAME = re.compile(r"(audit_inventory.*|prune_manifest.*|family_manifest_.*|r9_manifest_.*|manifest_all_.*|raw_.*_(largest_files|run_inventory|du_depth\d).*"
                            r"|manifest_m\d.*|compare_m\d.*|du_d\d.*|dryrun_all|inventory_50mb)\.(json|jsonl|tsv|txt)")      # fullmatch on the file name
INVENTORY_DIR = re.compile(r"/storage_audit_\d+(/|$)")                # everything a storage audit wrote in its own directory
GENERIC = {"run", "runs", "train", "ckpt", "ckpts", "checkpoints", "checkpoint", "out", "output", "model", "models"}


def weights_under(root: str, min_bytes: int) -> tuple[list[dict], set]:
    """(weight files, real paths that a symbolic link under the root points to). A checkpoint-named file is listed
    whatever its size, so that a small last checkpoint still defines its run's last step."""
    out, targets = [], set()
    for d, dirs, files in os.walk(root):
        for x in dirs:
            if os.path.islink(os.path.join(d, x)):
                targets.add(os.path.realpath(os.path.join(d, x)))
        dirs[:] = sorted(x for x in dirs if not os.path.islink(os.path.join(d, x)))
        for f in sorted(files):
            p = os.path.join(d, f)
            if os.path.islink(p):
                targets.add(os.path.realpath(p)); continue
            if not f.endswith(WEIGHT_EXT):
                continue
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if st.st_size < min_bytes and not (CKPT.fullmatch(f) or OPTIM.fullmatch(f)):
                continue
            out.append({"path": p, "bytes": st.st_size, "allocated": st.st_blocks * 512, "inode": [st.st_dev, st.st_ino], "links": st.st_nlink, "mtime": int(st.st_mtime), "mtime_ns": st.st_mtime_ns})
    return out, targets


def _covered(rp: str, walked: list[str]) -> bool:
    """Is the real path inside a tree that was walked AND read (no skipped directory name on the way down)?"""
    for w in walked:
        if rp == w:
            return True
        if rp.startswith(w + os.sep) and not (set(rp[len(w) + 1:].split(os.sep)) & SKIP_DIRS):
            return True
    return False


def skipped_signature(d: str) -> str:
    """The state of the text records under a directory that is skipped by name, WITHOUT reading them: relative path,
    size and modification time (nanoseconds) of each, links not followed. A record added, removed or rewritten under
    an accepted skipped directory changes this value, and with it the identity an execution must match."""
    import hashlib
    rows, errors = [], []
    for sub, dirs, files in os.walk(d, onerror=lambda e: errors.append(getattr(e, "filename", None) or str(e))):
        dirs.sort()
        for f in sorted(files):
            if f.endswith(TEXT_EXT):
                try:
                    st = os.lstat(os.path.join(sub, f))
                    rows.append(f"{os.path.relpath(os.path.join(sub, f), d)}\t{st.st_size}\t{st.st_mtime_ns}")
                except OSError:
                    errors.append(os.path.join(sub, f))
    return hashlib.sha256("\n".join(rows + ["E " + e for e in sorted(errors)]).encode("utf-8", "surrogateescape")).hexdigest()


def references(roots: list[str], max_bytes: int | None = None) -> tuple[dict, dict]:
    """({mention: [record, ...]}, notes). A mention is a path-like string with at least one directory. Every text record
    counts, of ANY size (read line by line; `max_bytes` only for tests), EXCEPT: a line of a LOG file (.log / .out) that
    is a trainer's own message about a file it has just written ("saved …", "new best …"), and the listings of storage
    audits (by file name). A linked directory is walked at its real place, once, unless that place is read anyway.
    notes — EVERYTHING left out is named: "inventories", "too_large" (records that could not be read),
    "unreadable_directories", "skipped_directories" (data and package directories, by name: SKIP_DIRS),
    "linked_directories_not_walked" (links whose target is not a directory that can be walked), and "link_targets",
    the real paths of symbolic links found (a link to a checkpoint keeps it)."""
    found: dict[str, list[str]] = {}
    notes = {"inventories": [], "too_large": [], "link_targets": [], "linked_directories_not_walked": [], "skipped_directories": [], "unreadable_directories": [], "broken_links": [], "skipped_signatures": {}}
    targets = set()
    todo, walked, i = [os.path.abspath(r) for r in roots], [], 0
    while i < len(todo):
        root = todo[i]; i += 1
        rr = os.path.realpath(root)
        if _covered(rr, walked):
            continue
        if not os.path.isdir(rr):
            notes["linked_directories_not_walked"].append(root); continue
        walked.append(rr)
        for d, dirs, files in os.walk(root, onerror=lambda e: notes["unreadable_directories"].append(getattr(e, "filename", None) or str(e))):
            keep_dirs = []
            for x in dirs:
                px = os.path.join(d, x)
                if x in SKIP_DIRS:
                    notes["skipped_directories"].append(px)       # NOT read: named, and part of what an owner accepts
                    if os.path.islink(px):
                        notes["skipped_signatures"][px] = "link:" + os.path.realpath(px)
                    else:
                        notes["skipped_signatures"][px] = skipped_signature(px)
                    if os.path.islink(px):
                        targets.add(os.path.realpath(px))
                elif os.path.islink(px):
                    targets.add(os.path.realpath(px))
                    todo.append(os.path.realpath(px))             # its records are read at their real place
                else:
                    keep_dirs.append(x)
            dirs[:] = keep_dirs
            for f in files:
                p = os.path.join(d, f)
                if os.path.islink(p):
                    targets.add(os.path.realpath(p))               # and, if it is a text record, it is still read below (through the link)
                    if not os.path.isfile(p):
                        try:                                       # os.walk lists here every link it could not follow as a directory
                            os.stat(p)
                        except FileNotFoundError:
                            notes["broken_links"].append(p)        # points at nothing: there is nothing to read, and it is named
                        except OSError:
                            notes["linked_directories_not_walked"].append(p)      # a loop, or a target behind a directory that cannot be entered: a SCAN ERROR
                        continue
                if not f.endswith(TEXT_EXT) and not (os.path.islink(p) and os.path.realpath(p).endswith(TEXT_EXT)):      # a link named `current` to evaluation.json
                    continue
                if INVENTORY_NAME.fullmatch(f) or INVENTORY_DIR.search(d):
                    notes["inventories"].append(p); continue
                is_log = f.endswith((".log", ".out"))
                mine, bare = set(), set()
                try:
                    if max_bytes is not None and os.path.getsize(p) > max_bytes:
                        notes["too_large"].append(p); continue
                    with open(p, encoding="utf-8", errors="ignore") as fh:
                        for line in fh:                           # line by line: a record of any size is read
                            if (".pt" not in line and ".safetensors" not in line) or (is_log and OWN_LINE.search(line)):
                                continue
                            for m in NAME.findall(line):
                                if "/" in m:
                                    mine.add(os.path.normpath(os.path.expanduser(m)))
                                elif m:
                                    bare.add(m)
                except OSError:
                    notes["too_large"].append(p); continue
                for m in bare:                                   # a bare file name means a file beside the record, and nothing else
                    found.setdefault(os.path.join(d, m), []).append(p)
                for m in mine:
                    found.setdefault(m, []).append(p)
                    if os.path.isabs(m):
                        found.setdefault(os.path.realpath(m), []).append(p)
                    else:
                        up = d
                        for _ in range(4):                       # the record's directory and three levels above it (`cd run_dir && eval run/…`)
                            found.setdefault(os.path.normpath(os.path.join(up, m)), []).append(p)
                            up = os.path.dirname(up)
    notes["link_targets"] = sorted(targets)
    return found, notes


def scan_errors(notes: dict) -> list[str]:
    """What the scan SHOULD have read and could not: records and directories that cannot be read, links that cannot be
    followed. Never acceptable for an execution — unlike the data / package directories skipped by name."""
    return sorted(set(notes.get("too_large") or []) | set(notes.get("unreadable_directories") or []) | set(notes.get("linked_directories_not_walked") or []))


def omissions_sha256(notes: dict) -> str:
    """The identity of what the reference scan did NOT read by rule (data / package directories by name, links that
    point at nothing) and of its errors. Storage listings apart: those are left out by file name and change with every
    audit. An execution needs this exact value accepted in its authorisation, AND no scan error at all."""
    import hashlib
    body = {k: sorted(set(notes.get(k) or [])) for k in ("too_large", "unreadable_directories", "linked_directories_not_walked", "skipped_directories", "broken_links")}
    body["skipped_signatures"] = dict(notes.get("skipped_signatures") or {})        # the STATE of the text records under each skipped directory
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def tail_key(path: str):
    # (a bare name resolved beside its record is an exact path: decide() matches it exactly, and by ending only when
    # the ending has a directory — a bare name never matches another run)
    """Key for matching a mention by its END (any mention: a path written with another home, a mount prefix or a
    `${VAR}/…` template still ends the same): two components, three when the directory name says nothing (every
    phoneme run lives in `<name>/run/`); None when even that is not available."""
    parts = [x for x in path.split("/") if x]
    if len(parts) >= 2 and parts[-2] not in GENERIC:
        return "/".join(parts[-2:])
    return "/".join(parts[-3:]) if len(parts) >= 3 else None


def own_record(record: str, run_dir: str) -> bool:
    """A record that is the run's own bookkeeping: one of the trainer's known files directly in the run directory, or
    a trainer log in its `logs/`. An evaluation, a selection or a best / results file that sits there is NOT."""
    d, n = os.path.dirname(record), os.path.basename(record)
    return (d == run_dir and bool(OWN_FILES.fullmatch(n))) or (d == os.path.join(run_dir, "logs") and bool(TRAIN_LOG.fullmatch(n)))


def decide(files: list[dict], refs: dict, milestones: list[str] | None = None, link_targets: set | None = None) -> list[dict]:
    """Adds run, decision, reason, named_by to every weight file (pure, given the reference map).
    `milestones`: path endings (e.g. "recipe_africa/a6/run/checkpoint_00011000.pt") of checkpoints a training record
    documents — published models, lineage boundaries: always KEEP, whatever the other rules say.
    `link_targets`: real paths that symbolic links point to (a file, or a directory: everything under it)."""
    milestones = [m.strip("/") for m in (milestones or []) if m.strip("/")]
    link_targets = set(link_targets or ())
    by_tail: dict[str, list[str]] = {}
    for m, recs in refs.items():
        k = tail_key(m)
        if k:
            by_tail.setdefault(k, []).extend(recs)
    by_dir: dict[str, list[dict]] = {}
    for f in files:
        by_dir.setdefault(os.path.dirname(f["path"]), []).append(f)
    for d, fs in by_dir.items():
        cks = [f for f in fs if CKPT.fullmatch(os.path.basename(f["path"]))]
        # a checkpoint counts only if it is not a stub: a crash in the middle of a save leaves an empty or short file
        # with the highest step, and it must not make the last GOOD checkpoint look intermediate
        floor = 0.9 * max((f["bytes"] for f in cks), default=0)        # the checkpoints of one run have one size: a file under 90 % of the largest is not whole
        full = [f for f in cks if f["bytes"] > 0 and f["bytes"] >= floor]
        stubs = {f["path"] for f in cks} - {f["path"] for f in full}
        step_of = lambda f: int(CKPT.fullmatch(os.path.basename(f["path"])).group(1))   # noqa: E731
        last = max((step_of(f) for f in full), default=None)
        newest_f = max(full, key=lambda f: f["mtime_ns"]) if full else None             # a restarted, shorter run: its newest file is not the highest step
        newest, newest_step = (newest_f["path"], step_of(newest_f)) if newest_f else (None, None)
        for f in fs:
            n = os.path.basename(f["path"])
            real = os.path.realpath(f["path"])
            recs = sorted({r for r in refs.get(f["path"], []) + refs.get(real, []) + by_tail.get(tail_key(f["path"]) or "", []) if not own_record(r, d)})
            f["run"], f["run_last_step"], f["named_by"] = d, last, recs[:8]
            c, o = CKPT.fullmatch(n), OPTIM.fullmatch(n)
            linked = real in link_targets or any(real.startswith(t + os.sep) for t in link_targets)
            if any(f["path"].endswith("/" + m) for m in milestones):
                f["decision"], f["reason"] = "KEEP", "milestone"
            elif linked:
                f["decision"], f["reason"] = "KEEP", "symlink_target"
            elif last is None:
                f["decision"], f["reason"] = "KEEP", ("export" if n in ("model.safetensors", "best_model.safetensors") else "unknown")
            elif f["links"] > 1:
                f["decision"], f["reason"] = "KEEP", "hardlinked"
            elif recs:
                f["decision"], f["reason"] = "KEEP", "referenced"
            elif stubs:
                f["decision"], f["reason"] = "KEEP", "unknown"               # a run that holds an empty or short checkpoint (a crash in a save) is left WHOLE: what its end is cannot be told from sizes
            elif c:
                step = int(c.group(1))
                f["decision"], f["reason"] = ("KEEP", "last") if step == last else (("KEEP", "newest") if f["path"] == newest else ("REMOVE", "intermediate"))
            elif o or n == "optimizer_last.pt":
                f["decision"], f["reason"] = "REMOVE", ("optimizer_last" if (n == "optimizer_last.pt" or int(o.group(1)) in (last, newest_step)) else "optimizer_intermediate")
            elif n.startswith("best"):
                f["decision"], f["reason"] = "KEEP", "best"
            elif n == "model.safetensors" or n.startswith(("inference_", "model")):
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


def build(fams: list[tuple[str, str]], roots: list[str], keep: list[str], min_mb: float, milestones_file: str | None = None) -> dict:
    """The manifest body for the given families, reference roots, milestone endings and size floor."""
    import platform
    refs, notes = references(roots)
    targets = set(notes["link_targets"])
    scanned = {}
    for name, d in fams:
        scanned[name], t = weights_under(d, int(min_mb * 2**20))
        targets |= t
    body = {"schema": "upb-family-manifest/5", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(), "reference_roots": roots, "min_mb": min_mb, "mentions": len(refs),
            "records_left_out_as_storage_listings": notes["inventories"], "records_too_large_or_unreadable": notes["too_large"],
            "linked_directories_not_walked": notes["linked_directories_not_walked"], "unreadable_directories": notes["unreadable_directories"],
            "skipped_directories": sorted(set(notes["skipped_directories"])), "skipped_directory_signatures": notes["skipped_signatures"], "broken_links": sorted(set(notes["broken_links"])), "scan_errors": scan_errors(notes), "omissions_sha256": omissions_sha256(notes), "symlink_targets": len(targets), "milestones": keep, "milestones_file": milestones_file, "families": {}}
    matched = set()
    for name, d in fams:
        files = decide(scanned[name], refs, keep, targets)
        matched |= {m for m in keep for f in files if f["path"].endswith("/" + m.strip("/"))}
        body["families"][name] = {"root": d, "summary": summarise(files), "files": files}
    body["milestones_without_a_file"] = sorted(set(keep) - matched)
    return body


def current_decisions(manifest: dict, families: list[str]) -> dict:
    """{path: (decision, reason)} recomputed NOW from the manifest's own inputs (same families, reference roots,
    milestone endings, size floor) — for the removal step, which must not act on a dependency picture that a record,
    a link or a milestone written since has changed."""
    fams = [(n, manifest["families"][n]["root"]) for n in families]
    keep = list(manifest.get("milestones") or [])
    mf = manifest.get("milestones_file")
    if mf and os.path.exists(mf):                            # milestones added to the file since the manifest count too
        keep = sorted(set(keep) | {m["path"] for m in json.load(open(mf, encoding="utf-8"))["milestones"]})
    body = build(fams, list(manifest["reference_roots"]), keep, float(manifest.get("min_mb", 20.0)), mf)
    out = {f["path"]: (f["decision"], f["reason"]) for n in families for f in body["families"][n]["files"]}
    out["__scan_errors__"] = body["scan_errors"]
    out["__omissions_sha256__"] = body["omissions_sha256"]    # what the scan leaves out NOW: must be what was accepted
    return out


def named_now(manifest: dict, paths: list[dict]) -> list[str]:
    """Which of the given files (manifest entries: path, run) do the records, links and milestones name NOW — also
    files that no longer exist (the check after a removal run: a dependency written DURING it is at least seen)."""
    refs, notes = references(list(manifest["reference_roots"]))
    targets = set(notes["link_targets"])
    keep = list(manifest.get("milestones") or [])
    mf = manifest.get("milestones_file")
    if mf and os.path.exists(mf):
        keep = sorted(set(keep) | {m["path"] for m in json.load(open(mf, encoding="utf-8"))["milestones"]})
    by_tail: dict[str, list[str]] = {}
    for m, recs in refs.items():
        if tail_key(m):
            by_tail.setdefault(tail_key(m), []).extend(recs)
    out = []
    for f in paths:
        p, d = f["path"], f["run"]
        recs = [r for r in refs.get(p, []) + by_tail.get(tail_key(p) or "", []) if not own_record(r, d)]
        if recs or p in targets or any(p.startswith(t + os.sep) for t in targets) or any(p.endswith("/" + m.strip("/")) for m in keep):
            out.append(p)
    return sorted(out)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    out_p, fams, roots, min_mb, i, keep, mfile = argv[0], [], [], 20.0, 1, [], None
    while i < len(argv):
        if argv[i] == "--family":
            name, d = argv[i + 1].split("=", 1); fams.append((name, os.path.abspath(os.path.expanduser(d))))
        elif argv[i] == "--refs":
            roots.append(os.path.abspath(os.path.expanduser(argv[i + 1])))
        elif argv[i] == "--milestones":                     # JSON {"milestones": [{"path": ENDING, "why": TEXT}, ...]}
            mfile = os.path.abspath(os.path.expanduser(argv[i + 1]))
            keep = [m["path"] for m in json.load(open(mfile, encoding="utf-8"))["milestones"]]
        elif argv[i] == "--min-mb":
            min_mb = float(argv[i + 1])
        else:
            print(__doc__, file=sys.stderr); return 2
        i += 2
    if os.path.exists(out_p) or not fams or not roots:
        print("the output exists, or no family / reference root given", file=sys.stderr); return 2
    body = build(fams, roots, keep, min_mb, mfile)
    notes = {"inventories": body["records_left_out_as_storage_listings"], "too_large": body["records_too_large_or_unreadable"],
             "linked_directories_not_walked": body["linked_directories_not_walked"], "unreadable_directories": body["unreadable_directories"]}
    tmp = f"{out_p}.tmp.{os.getpid()}"
    with open(tmp, "x", encoding="utf-8") as f:              # never onto an existing file
        json.dump(body, f, indent=1)
    os.link(tmp, out_p); os.unlink(tmp)                      # a link refuses an existing name
    print(f"omissions {body['omissions_sha256']}: skipped data / package directories {len(body['skipped_directories'])}, links that point at nothing {len(body['broken_links'])}, SCAN ERRORS {len(body['scan_errors'])}")
    for x in body["skipped_directories"]:
        print("  skipped by name (not read):", x)
    for x in body["broken_links"]:
        print("  link that points at nothing:", x)
    print(f"records left out as storage listings: {len(notes['inventories'])}; unreadable: {len(notes['too_large'])}; milestones without a file here: {len(body['milestones_without_a_file'])}")
    for p in notes["too_large"]:
        print("  NOT READ:", p)
    for p in notes["inventories"]:
        print("  left out as a storage listing:", p)
    for p in notes["unreadable_directories"]:
        print("  UNREADABLE DIRECTORY (its records were not read):", p)
    for p in notes["linked_directories_not_walked"]:
        print("  LINKED DIRECTORY NOT WALKED (its records were not read):", p)
    for m in body["milestones_without_a_file"]:
        print("  milestone without a file here:", m)
    for name, fam in body["families"].items():
        s = fam["summary"]
        print(f"{name}: {s['allocated_gib']} GiB in {s['files']} weight files, {s['runs']} runs")
        for k, e in sorted(s["by_decision"].items(), key=lambda x: -x[1]["allocated_gib"]):
            print(f"    {k:32} {e['allocated_gib']:8.1f} GiB  {e['files']:5d} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

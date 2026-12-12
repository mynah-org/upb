You are an independent reviewer of destructive-operation safety, ROUND 9. Storage-lifecycle tooling for two single-user Linux research machines (one ext4 filesystem each, kernel 6.x, Python 3.10+). The tool permanently removes obsolete intermediate training checkpoints and optimizer files (4.7 GiB each, not reproducible) of training campaigns that ended weeks ago, from an owner-approved manifest. The owner requires BOTH independent reviewers to approve the implementation and its safety invariants before the first real removal.

Environment facts (verified on the machines): one unprivileged user; GPU jobs run ONLY through queue workers (`queue_worker.py`), which take a blocking exclusive flock on `<resolved queue path>.lock` around every queue read-modify-write, including the write that marks an entry RUNNING and every heartbeat; queue editors take the same lock; queue files are JSON lists of entries with a `status`.

Round 8 (below) ended: unconditional NO-GO, with a CONDITIONAL GO if (1) no queue worker or tool writes under the family or reference roots during the run, (2) workers are idle, (3) every reference root is complete with nothing relevant skipped, linked, oversized or unreadable, (4) the optimizer of a last step is separately authorised. The code below is the response: read the dispositions, then verify each claim IN THE CODE, not in the prose.

Your task:
A. For each round-8 point (late dependency; private-name race; reference discovery not fail-closed; temporary file truncation): CLOSED / NOT CLOSED, with the code lines that decide it.
B. Any NEW defect or regression introduced by this patch (e.g. lock handling, deadlock with a worker, lock never released, the walk of linked directories, the line-by-line prefilter `.pt` / `.safetensors` losing a reference that the previous code found, the omissions identity).
C. Verdict for a first real execution on a machine whose queue lane is EMPTY (no RUNNING entry), run by the owner's single session, for (i) reasons intermediate + optimizer_intermediate, (ii) those plus optimizer_last: GO / NO-GO. If NO-GO, the EXACT change that would make it GO. State separately anything that is a residual risk the owner must accept rather than a defect.
D. Be concrete and brief. Do not restate the code. Do not propose a different architecture.

=== ROUND 8 REVIEW (Codex) ===
A. Previous MAJOR findings

1. Late dependency after recomputation: **NOT CLOSED**. `decisions_now()` runs once before removal, while `named_now()` runs only after deletion (`PROMPT8.md:791-796`, `875-880`). A GPU queue worker can write a record, symlink, or milestone under a reference root after recomputation; queue locks protect queue JSON files, not those records. The post-run report detects the loss but cannot prevent it.

2. Replacement race: **NOT CLOSED as a general invariant**. The original-path replacement is handled by no-replace rename and inode comparison, but after the private inode is checked, another GPU worker or queue tool could remove/rename that private inode and create another file. The tool can then unlink the replacement before checking the held inode’s link count; the check is post-destruction (`PROMPT8.md:834-857`). This is closed only under an explicit condition that no process can mutate the family trees during the run.

B. Other concrete defects

- Reference discovery is not fail-closed. `references()` skips `blobs`, `.git`, `audio`, and other directories, and does not walk linked directories (`PROMPT8.md:161`, `220`). Oversized or unreadable records are merely reported (`PROMPT8.md:364-366`); pruning does not refuse them. For example, a pre-existing `refs/blobs/selection.yaml` naming an intermediate checkpoint is invisible, so that checkpoint can still be removed.

- Manifest creation truncates an existing `OUT.json.tmp` with `"w"` before replacing the output (`PROMPT8.md:428-435`). A prior evidence file at that path can be overwritten.

C. Verdict

Unconditionally: **NO-GO** for both:

1. `intermediate` + `optimizer_intermediate`
2. Those reasons plus `optimizer_last`

A conditional **GO** is acceptable only if all of these are guaranteed for the entire manifest, dry-run, execution, and post-run period:

- no GPU worker, queue tool, or other session writes, renames, links, or changes metadata anywhere under the family roots or reference roots;
- all queue workers are idle or have no job capable of touching those trees;
- every reference root is complete and has no relevant skipped, linked, oversized, or unreadable records;
- the owner separately authorizes removing non-milestone `optimizer_last` states.

To make this unconditional, the tool must fail closed on all omitted reference material, and all writers must share a lock covering the complete dependency scan and removal. The latter requires changing the other writer processes; operational quiescence does not.

D. Residual risks

Root-owned processes whose `/proc` descriptors cannot be inspected may evade the open-file check. A power loss after unlink but before successful directory synchronization can leave durable storage and journal state divergent. References encoded only on another machine, in unsupported formats, or solely through unresolved variables remain unseen.

Not verified: no worker-side tests, real manifests, queues, or first `--execute` were run.
=== DISPOSITIONS OF ROUND 8 ===
## Round 8 (Codex Luna max, on the code with no-replace renames): unconditional NO-GO, CONDITIONAL GO stated — the conditions are now enforced by the tool

Codex's conditions for a GO: no queue worker or tool writes under the family or reference roots during the run; the
workers are idle; every reference root is complete (nothing relevant skipped, linked, oversized or unreadable); the
owner separately authorises the optimizer of a run's last step.

| Luna point | checked | disposition |
|---|---|---|
| a queue job can write a record between the recomputation and a removal; another worker can touch the private name | correct | PATCHED: an execution takes the queue files' locks FIRST and holds them to the end (recomputation, every removal, the check after), and is refused if any entry is RUNNING. The workers mark an entry RUNNING under that lock (`queue_worker.py`, blocking lock on the resolved path — the tool now locks the resolved path too), so no queue job runs or starts during an execution. Tests: a busy lock refuses the run; the lock is held during every hash; a RUNNING entry refuses the run |
| reference discovery is not fail-closed: skipped directories, linked directories, oversized records | correct | PATCHED: records of ANY size are read (line by line); a linked directory is read at its real place (loops end); what is still left out — data / package directories by name, unreadable records and directories — is LISTED in the manifest and has an identity (`omissions_sha256`). An execution needs that exact value in the authorisation (`accepted_omissions_sha256`) and is refused if the scan leaves out anything else at execution time. Tests added |
| `OUT.json.tmp` could be truncated | correct | PATCHED: temporary files are created exclusively under a per-process name and put in place with a link (which refuses an existing name), in the manifest tool and in the lifecycle tool. Test |
| the optimizer of a last step needs its own authorisation | already so in the tool (`optimizer_last` is a reason of its own) | to be stated explicitly in the manifest shown to the owner |
| a process outside the queues (a manual command, another session) | correct | NOT ENFORCEABLE; stated in the tool's text. Operational rule for the first execution: no other session works on the machine during it |

Consequence for the schedule: a machine is pruned only while its lane is empty. Regression recorded: none found by
the tests (96 pass on the pure-Python side); the per-file "busy lock skips the file" behaviour is REPLACED by a
whole-run refusal (test rewritten, not weakened: the refusal removes nothing).
State of the owner's condition: NOT MET until both reviewers approve this code (round 9).

=== tools/storage/family_manifest.py (complete) ===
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
MAX_RECORD_BYTES = 64 << 20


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
    notes = {"inventories": [], "too_large": [], "link_targets": [], "linked_directories_not_walked": [], "skipped_directories": [], "unreadable_directories": []}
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


def omissions_sha256(notes: dict) -> str:
    """The identity of what the reference scan did NOT read (storage listings apart: those are left out by name and
    change with every audit). An execution needs this exact value accepted in its authorisation."""
    import hashlib
    body = {k: sorted(set(notes.get(k) or [])) for k in ("too_large", "unreadable_directories", "linked_directories_not_walked", "skipped_directories")}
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
            "skipped_directories": sorted(set(notes["skipped_directories"])), "omissions_sha256": omissions_sha256(notes), "symlink_targets": len(targets), "milestones": keep, "milestones_file": milestones_file, "families": {}}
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
    print(f"omissions {body['omissions_sha256']}: skipped data / package directories {len(body['skipped_directories'])}")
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

=== tools/storage/lifecycle.py (helpers, then the manifest prune) ===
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
        self.paths, self.wait_s, self.fds = [os.path.realpath(q) + ".lock" for q in sorted(queue_files)], wait_s, []    # the workers lock the resolved path

    def __enter__(self):
        import fcntl
        deadline = time.time() + self.wait_s
        for p in self.paths:
            fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
            self.fds.append(fd)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except OSError:
                    if time.time() > deadline:
                        self.__exit__(None, None, None)
                        raise TimeoutError(f"queue lock busy: {p}")
                    time.sleep(0.2)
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
        report["would_remove"] = [{"path": f["path"], "allocated": f["allocated"], "family": name, "reason": f["reason"], "run_kept_checkpoint": anchors[f["run"]]["path"]} for name, f, _, anchors in eligible]
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return report
    if not body.get("omissions_sha256") or auth.get("accepted_omissions_sha256") != body["omissions_sha256"]:
        raise SystemExit(f"the authorisation must accept what the reference scan did not read (accepted_omissions_sha256 = {body.get('omissions_sha256')}): "
                         "the unreadable records and directories, the links not walked and the skipped data / package directories listed in the manifest")
    locks = _QueueLocks(queue_files, 60.0)
    try:
        locks.__enter__()                                    # held to the end: nothing can be queued, released or STARTED during the execution
    except TimeoutError as exc:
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



=== tests added in this round (tests/test_prune_manifest.py, excerpt) ===
def test_the_queue_locks_are_held_for_the_whole_execution_and_a_busy_lock_refuses_it(tmp_path):
    import fcntl
    fam, man, q, auth, tmp = setup(tmp_path)
    _, signed = approve(man, auth, q)
    held = os.open(str(q) + ".lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(held, fcntl.LOCK_EX)
    orig = L._QueueLocks.__init__
    L._QueueLocks.__init__ = lambda self, qf, wait_s=30.0: orig(self, qf, 0.3)
    try:
        with pytest.raises(SystemExit, match="queue lock busy"):
            L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    finally:
        L._QueueLocks.__init__ = orig; os.close(held)
    assert len(names(fam)) == 11
    # and while an execution runs, nobody else gets the lock: a worker cannot start an entry in the middle
    seen = []

    def hasher(p):
        fd = os.open(str(q) + ".lock", os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); seen.append("free")
        except OSError:
            seen.append("held")
        finally:
            os.close(fd)
        return "0" * 64
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, hasher=hasher, journal=str(tmp / "j2.jsonl"))
    assert rep["removed"] and set(seen) == {"held"}
    fd = os.open(str(q) + ".lock", os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); os.close(fd)      # released at the end


def test_an_execution_needs_the_omissions_accepted_and_refuses_when_they_change(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    dry, signed = approve(man, auth, q)
    assert dry["omissions_sha256"] == json.loads(man.read_text())["omissions_sha256"]
    for bad in ({k: v for k, v in signed.items() if k != "accepted_omissions_sha256"}, {**signed, "accepted_omissions_sha256": "0" * 64}):
        with pytest.raises(SystemExit, match="did not read"):
            L.prune_manifest(str(man), bad, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    (tmp / "records" / "audio").mkdir()                                       # a directory the scan skips appears after the approval
    with pytest.raises(SystemExit, match="leaves out other"):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert len(names(fam)) == 11
    (tmp / "records" / "audio").rmdir()
    assert L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))["removed"]


def test_writing_a_report_never_overwrites_a_file(tmp_path):
    out = tmp_path / "o.json"; stale = tmp_path / "o.json.tmp"; stale.write_text("evidence")
    L.write_json(str(out), {"a": 1})
    assert stale.read_text() == "evidence" and json.loads(out.read_text()) == {"a": 1} and sorted(p.name for p in tmp_path.iterdir()) == ["o.json", "o.json.tmp"]
    with pytest.raises(SystemExit):
        L.write_json(str(out), {"a": 2})



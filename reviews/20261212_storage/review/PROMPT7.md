You are an independent reviewer of destructive-operation safety, FINAL ROUND. Storage-lifecycle tooling for two single-user Linux research machines full of model checkpoints (one ext4 filesystem each; the home directory is a real directory; GPU jobs run from JSON queue files, each a list of entries with a `status`, successful and final = "PASS"). The owner has approved IN PRINCIPLE the permanent removal of obsolete intermediate checkpoints and optimizer states of completed November campaigns, on condition that both independent reviewers approve the deletion implementation and its safety invariants. Published and final models, best checkpoints, milestones, parents needed by descendants, and protected archives must survive. Six earlier rounds found and closed blockers (dispositions below). In the previous round one reviewer gave GO (no blocker, no major) and the other NO-GO with two MAJOR findings: (1) a stale retention picture — a record, link or milestone written after the dry run; (2) a file replaced under the same name between the last check and the unlink. Both were then changed: decisions are recomputed at execution from the manifest's own inputs and any difference refuses the whole run; each file is removed under the queue files' locks by an atomic rename to a private name, a comparison of the renamed inode with the hashed one, and the unlink (renamed back otherwise). Nothing has been removed yet. The current campaign tree is out of scope: protected as a whole in the policy.

Procedure: `family_manifest.py` makes one manifest per machine (historical families only) -> `lifecycle.py prune-manifest` WITHOUT --execute writes the dry-run report (file list, count, bytes, sha256 of the eligible set) -> it is read against each family's training record and shown to the owner -> the authorisation names manifest sha256, families, reasons, count, bytes and set sha256 -> `prune-manifest --execute` on the same machine within 24 hours, while no queue entry works in those trees.

TASKS: (0) Say for each of the two MAJOR findings of the previous round whether it is CLOSED in this code. (A) State the SAFETY INVARIANTS this code enforces at removal time, and for each say whether the code and tests below actually enforce it. (B) Any concrete, realistic defect in THIS code by which a file that must survive is removed, or a removal goes unrecorded. Severity BLOCKER / MAJOR / MINOR, location, scenario. Do not list hypothetical environments that contradict the stated setting. (C) Verdict, explicitly: GO or NO-GO for (i) reasons `intermediate` + `optimizer_intermediate`, and (ii) additionally `optimizer_last`, on the HISTORICAL families. If NO-GO, the exact changes required. (D) Residual risks for the owner in at most six sentences. Be concise.

===== DISPOSITIONS of rounds 1-6 =====
# Independent reviews of the storage tooling (Neon high, Codex Luna max; 2026-12-12) — dispositions

Both reviewed the first version of `family_manifest.py`, `lifecycle.py prune_manifest` and `make_snapshot.py` (prompt
and answers beside this file). Both verdicts: NO-GO for a first `--execute` on that code. Nothing had been removed.
Every finding was checked against the code; the table groups the two reviews' overlapping points.

| finding (Neon # / Luna #) | checked | disposition |
|---|---|---|
| unanchored checkpoint names; best_/ema_ prefixed files and shared directories read as intermediates (N1 / L4) | correct | PATCHED: exact file names; prefixed names are unknown = kept; the newest checkpoint of a directory is kept besides the highest step; a small last checkpoint still defines the last step. Tests |
| symbolic links to checkpoints invisible (N2 / L5) | correct | PATCHED: targets of every link under the family and reference roots are kept (a link to a directory keeps all of it). Tests |
| the own-line filter dropped real dependencies; "resumed from" of another run (N3 / L1) | correct | PATCHED: only "saved / new best" lines of LOG files are ignored; "resumed from" is a reference; other file types are never filtered. Tests |
| the 60-mention threshold hid queue files and ledgers; files over 8 MB skipped silently (N4 / L3) | correct (queue files with 91 entries were excluded) | PATCHED: storage listings are excluded by NAME only; limit 64 MB; every record not read is printed and stored. Tests |
| references missed: other home or mount prefix, `${VAR}` templates, relative to a working directory, records under the run (N5 / L2) | correct | PATCHED: every mention is also matched by its ending (2 or 3 components) and resolved against the record's directory and three levels above; records under the run count, except its own progress files and logs. Run-and-step notation without a path and records on another machine remain UNSEEN: stated in the tool, covered by the milestone file and the reading against the training record |
| unmatched milestones silent (N6) | correct | PATCHED: reported in the manifest and on the terminal |
| reference scope: file types, other machines (N7) | correct, inherent | ACCEPTED LIMIT, stated in the tool's text; `.ipynb` and `.slurm` added |
| protected globs through a symlinked or different home; root (N9) | correct | PATCHED: globs matched with the home as written and resolved; refusal as root. Test |
| live-queue check: path forms, dict-shaped queue fails open, stale (N10 / L9) | correct | PATCHED: queues read again before every file; fail closed on anything but a list of entries or no queue; matched as written, resolved, with `~`, by ending and by RUN DIRECTORY. Tests. Not solved: coordination with the worker's lock (a job queued in the instant between the last read and the unlink) — the run-directory match and the open-file check narrow it; stated |
| a crash loses the tombstones (N11 / L11) | correct | PATCHED: journal synced BEFORE each unlink; per-file errors recorded and the run goes on; freed bytes from the file at removal. Tests |
| no re-check after the hash; open-file listing dropped descriptors (N12 / L7, L9) | correct | PATCHED: every condition checked again after the hash; no symbolic link in the path; unlink through the held directory descriptor after comparing it; listing fixed. Tests for seven things happening during the hash |
| anchor logic, 1-second times (N13, N14 / L8, L10) | correct | PATCHED: nanosecond times for file and anchor; anchor by exact name |
| authorisation scope (N14 / L6) | correct | PATCHED: bound to the dry run's file count and bytes, the manifest's host, a manifest age of at most 24 h; executing refuses a different set. Not adopted: a signed list of paths (the manifest hash plus the exact count and bytes of the eligible set serve) |
| the ad-hoc group script as approval input (N15 / L12) | correct | REPLACED: approval numbers come from `prune-manifest` without `--execute` (the same code path that removes) |
| snapshot: dtypes, non-tensor entries, tied weights, NaN, arrays, sources without optimizer, hashing and races (N17-N20 / L13, L14) | correct except the dtype branch (Luna: sound for dense tensors; Neon: fails on bfloat16 — verified: `numpy()` does fail on bfloat16) | PATCHED: raw bytes of any dtype, length-prefixed fields, storage sharing recorded, strict containers, bit-equal NaN and arrays, refusal without optimizer, source re-hashed after reading, cache-neutral hashing. Tests. `check` proves self-consistency only: stated |
| tests (N21 / L15) | correct (one assertion was vacuous) | PATCHED: 30 destructive tests, 7 manifest tests, 6 snapshot tests; they pass on a Linux worker |

Still required before the first real removal: a second look by a reviewer at the corrected code (re-review requested),
and the owner's approval of the dry-run output per machine.

## Second round (Neon high, on the corrected code): still NO-GO; ten findings, dispositions

| # | finding | checked | disposition |
|---|---|---|---|
| 1 | an empty or short highest-step file left by a crash became `last` and made the last good checkpoint removable (introduced by round 1's size rule) | correct | PATCHED: a checkpoint under half the run's median size, or empty, is a stub — kept as unknown, never the run's end or its anchor. Test |
| 2 | live match missed a run directory without a trailing slash and two-component names | correct | PATCHED: run directory matched with a boundary; ending of two or three components as in the manifest. Tests |
| 3 | every file in the run directory and every "saved" line of any log were dropped | correct | PATCHED: only the trainer's known bookkeeping files are the run's own; only the trainer's checkpointing message is ignored. Tests (evaluation file in the run directory, "saved report" in an evaluation log) |
| 4 | count + bytes do not identify a set | correct | PATCHED: the dry run reports the sha256 of the eligible set; the authorisation must carry it. Test with two equal-sized runs swapping |
| 5 | the active campaign tree is prunable through the policy's gap | correct in substance | PATCHED differently: a family whose tree is named by any queue entry that has not PASSED is left whole (`tree_in_use`); the current campaign is pruned only when its lanes are empty. Test |
| 6 | optimizer of a restarted run's newest checkpoint read as intermediate | correct | PATCHED. Test |
| 7 | text records reached through a symbolic link not read | correct | PATCHED. Test |
| 8 | live statuses as an allow-list | correct | PATCHED: everything that has not PASSED is live (failed and blocked entries can be retried). Tests |
| 9 | listing names over-matched; paths not printed | correct | PATCHED: exact names of this audit's files; paths printed |
| 10 | journal error after the unlink misreported; pre-pass re-read everything per file | correct | PATCHED: the removal is recorded before the journal line; a journal that cannot be written stops the run; pre-pass reads queues and open files once |

Reviewer's operational advice adopted: execute only when the queue runner is idle for the tree concerned; never on
an active campaign tree (now enforced by `tree_in_use`).

## Third round (Neon high): NO-GO with an exact list of five changes — all applied

| change asked | disposition |
|---|---|
| stub rule from the LARGEST checkpoint of the run (a 60 % partial write, one good file beside two stubs) | PATCHED: a checkpoint under 90 % of the run's largest is not whole — kept as unknown, never the end. Tests |
| `best.json` / `results.json` and non-trainer files under `logs/` are references | PATCHED: the run's own records are only the trainer's bookkeeping files and its `train*.log`. Tests |
| policy and tree matching: protect the current campaign tree; match a tree and a run directory through `$STAGE`, `$HOME`, a working directory, without a trailing slash, `runs/<name>` | PATCHED: `upb_native_r9` and `gap_cycle_*` are protected as a whole in the policy while the campaign runs; boundary matching of the root, its resolved and `~` forms and its last two components; run directories by their identifying end. Tests |
| a journal that cannot be written: stop, do not hit the end line, always return the report; no re-reading per file in the pre-pass | PATCHED: nothing is removed without its tombstone; the run stops and the report says what went. Test with a failing sync |
| listing names: no generic names; print everything; name linked directories that were not walked | PATCHED: listings are this audit's own file names or anything under a `storage_audit_<date>` directory; all printed; linked directories recorded and printed. Tests |

## Fourth round (Neon high): four of the five round-3 changes CLOSED; NO-GO on two points of the live-queue matching — applied

| change asked | disposition |
|---|---|
| a run directory is identified by its last two components (`a6/run`, `runs/W2-x`), three only when both are generic | PATCHED. Tests (`$AFR/a6/run`, `a6/run` relative, a similar name does not match) |
| a tree one level under a shell variable or a working directory (`$STAGE/weekend`, `weekend/r2/run`, `/…/weekend`) is in use | PATCHED: variable form always; the tree's own name as a path piece when the name is not generic. Tests, including names that must NOT match |
| the command line hides a journal failure | PATCHED: printed, exit code 5 |
| a bare file name in a record beside the checkpoints (`best.json`: "checkpoint_…pt") | PATCHED: a bare name means the file beside the record, and only that. Test |

## Codex Luna max on the round-2 code (arrived after rounds 3 and 4): NO-GO; its points against the current code

| Luna point | state in the current code |
|---|---|
| 1 stub rule; 2 run-directory tail; 5 tree root without slash or after a variable; 9 generic listing names; 10 journal | already changed in rounds 3 and 4 (above) |
| 3 a child's `config.json` / `args.yaml` naming a parent is discarded | NOT A DEFECT: a record is "own" only for files of ITS OWN run directory; a child's configuration naming a parent in another directory counts (test `test_decisions_per_file`: `s5/config.yaml` keeps `s4/checkpoint_002000.pt`) |
| 6 the optimizer beside a stub | PATCHED: a run that holds an incomplete checkpoint is left WHOLE (every file kept). Tests |
| 7 a link without a text extension to a text record | PATCHED. Test |
| 11 an ancestor replaced by a link after the check | CHECKED, closed by round 1's design: the directory is opened first, then compared and `realpath(p) == normpath(p)` re-checked; a swap before the open is seen by that check, a swap after it cannot redirect an unlink through the held descriptor |
| 12 unreadable directories in the reference walk ignored | PATCHED: recorded and printed. Test |
| 13 open files of other users' processes cannot be listed | ACCEPTED LIMIT on single-user machines (root-owned processes cannot be inspected without privileges); stated to the owner |
| 14 allocated blocks not in the set hash | ACCEPTED (minor): freed bytes are measured at removal |
| journal: a failure after the unlink let the run continue | PATCHED: ANY journal failure ends the run. Tests at four failure points |

## Fifth round (Neon high): GO for a first execution on the historical families, reasons `intermediate` and `optimizer_intermediate`
All four round-4 changes CLOSED; two MINOR findings (a bare name can over-KEEP a same-named run elsewhere — conservative;
the command line's journal-failure exit code has no test). Residual risks stated by the reviewer are carried to the
owner. The review saw the code BEFORE the last four changes made for Codex's points (a run with an incomplete
checkpoint kept whole, linked records, unreadable directories, any journal failure fatal): a final round by both
reviewers on the current code follows.

## Final round on the same code: Neon high GO (no blocker, no major; four minor); Codex Luna max NO-GO (two majors) — both majors closed

| Luna major | checked | disposition |
|---|---|---|
| the retention picture can be stale: a record, a link or a milestone written after the dry run keeps a file that the approved set still holds | correct | PATCHED: at execution the decisions are RECOMPUTED from the manifest's own inputs (families, reference roots, the milestone file as it is now); if any file of the approved set is no longer removable the WHOLE run is refused before anything is touched. Tests: a late record, link, milestone and hardlink |
| between the last check and the unlink another process can put a different file under the name | correct | PATCHED: the file is renamed atomically to a private name inside its held directory, the renamed inode is compared with the one that was hashed, and only then unlinked; otherwise it is renamed back. The final checks and the removal of each file run under the queue files' own locks; a busy lock skips the file. The directory is synced after the unlink. Tests: a replacement at the last instant is restored; a held queue lock removes nothing |

Neon's four minor points (all conservative or about an untested exit code) are recorded as accepted for the first
execution. A last round by both reviewers on this code follows.

===== tools/storage/family_manifest.py =====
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


def references(roots: list[str], max_bytes: int = MAX_RECORD_BYTES) -> tuple[dict, dict]:
    """({mention: [record, ...]}, notes). A mention is a path-like string with at least one directory. Every text record
    counts, of any size up to `max_bytes`, EXCEPT: a line of a LOG file (.log / .out) that is a trainer's own message
    about a file it has just written ("saved …", "new best …"), and the listings of storage audits (by file name).
    notes: {"inventories": [...], "too_large": [...], "link_targets": [...]} — everything left out is named, and the
    real paths of symbolic links found under the roots (a link to a checkpoint keeps it)."""
    found: dict[str, list[str]] = {}
    notes = {"inventories": [], "too_large": [], "link_targets": [], "linked_directories_not_walked": []}
    targets = set()
    notes["unreadable_directories"] = []
    for root in roots:
        for d, dirs, files in os.walk(root, onerror=lambda e: notes["unreadable_directories"].append(getattr(e, "filename", None) or str(e))):
            for x in dirs:
                if os.path.islink(os.path.join(d, x)):
                    targets.add(os.path.realpath(os.path.join(d, x)))
                    notes["linked_directories_not_walked"].append(os.path.join(d, x))     # its records are NOT read: named, so that the omission is visible
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not os.path.islink(os.path.join(d, x))]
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
                try:
                    if os.path.getsize(p) > max_bytes:
                        notes["too_large"].append(p); continue
                    text = open(p, encoding="utf-8", errors="ignore").read()
                except OSError:
                    notes["too_large"].append(p); continue
                is_log = f.endswith((".log", ".out"))
                mine, bare = set(), set()
                for line in text.splitlines():
                    if "." not in line or (is_log and OWN_LINE.search(line)):
                        continue
                    for m in NAME.findall(line):
                        if "/" in m:
                            mine.add(os.path.normpath(os.path.expanduser(m)))
                        elif m:
                            bare.add(m)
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
    body = {"schema": "upb-family-manifest/4", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(), "reference_roots": roots, "min_mb": min_mb, "mentions": len(refs),
            "records_left_out_as_storage_listings": notes["inventories"], "records_too_large_or_unreadable": notes["too_large"],
            "linked_directories_not_walked": notes["linked_directories_not_walked"], "unreadable_directories": notes["unreadable_directories"], "symlink_targets": len(targets), "milestones": keep, "milestones_file": milestones_file, "families": {}}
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
    return {f["path"]: (f["decision"], f["reason"]) for n in families for f in body["families"][n]["files"]}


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
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1)
    os.replace(out_p + ".tmp", out_p)
    print(f"records left out as storage listings: {len(notes['inventories'])}; too large or unreadable: {len(notes['too_large'])}; milestones without a file here: {len(body['milestones_without_a_file'])}")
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

===== tools/storage/lifecycle.py (helpers) =====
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



===== tools/storage/lifecycle.py (prune_manifest and its command) =====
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


class _QueueLocks:
    """The queue files' own locks (`<queue>.lock`, the convention of the queue tools and of the workers), held together
    for the final check and the removal of ONE file: no entry can be added, released or change state in between."""

    def __init__(self, queue_files: list[str], wait_s: float = 30.0):
        self.paths, self.wait_s, self.fds = [q + ".lock" for q in sorted(queue_files)], wait_s, []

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


def _state(path: str):
    st = os.stat(path, follow_symlinks=False)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_nlink), st


def prune_manifest(manifest_path: str, auth: dict, policy_protected: list[str], queue_files: list[str], execute: bool = False, is_open=open_files, hasher=sha256_file,
                   journal: str | None = None, max_age_h: float = 24.0, decisions_now=_decisions_now) -> dict:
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
    removed under the queue files' own locks, by an atomic rename to a private name, a check that the renamed file is
    the inode that was hashed, and then the unlink. It is hashed, everything is checked AGAIN, the hash is written to the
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
              "families": sorted(fams), "reasons": sorted(reasons), "executed": bool(execute), "would_remove_files": would_files, "would_free_bytes": would_bytes, "would_remove_set_sha256": set_sha, "skipped": skipped,
              "removed": [], "freed_bytes": 0, "journal": journal}
    if not execute:
        report["would_remove"] = [{"path": f["path"], "allocated": f["allocated"], "family": name, "reason": f["reason"], "run_kept_checkpoint": anchors[f["run"]]["path"]} for name, f, _, anchors in eligible]
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return report
    if auth.get("expected_files") != would_files or auth.get("expected_bytes") != would_bytes or auth.get("expected_set_sha256") != set_sha:
        raise SystemExit(f"the removable set is {would_files} files / {would_bytes} bytes / set {set_sha[:12]}, the authorisation expects {auth.get('expected_files')} / {auth.get('expected_bytes')} / "
                         f"{str(auth.get('expected_set_sha256'))[:12]}: run the dry run again and have THAT approved")
    # the dependency picture is recomputed NOW from the manifest's own inputs: a record, a link or a milestone written
    # since the dry run may keep a file that was removable then. Any difference refuses the whole run.
    now = decisions_now(body, sorted(fams))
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
                with _QueueLocks(queue_files):                   # from the final checks to the removal no queue entry can appear or change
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
                        if os.path.lexists(os.path.join(os.path.dirname(p), private)):
                            skipped.append({"path": p, "why": "a private name of an earlier, interrupted removal is in the way"}); log({"event": "skipped", "path": p, "why": "private name in the way"}); continue
                        log({"event": "removing", **rec, "private_name": private})    # the tombstone is on disk BEFORE anything is touched
                        os.rename(base, private, src_dir_fd=dfd, dst_dir_fd=dfd)
                        got = os.stat(private, dir_fd=dfd, follow_symlinks=False)
                        if (got.st_dev, got.st_ino, got.st_size, got.st_mtime_ns, got.st_nlink) != before:
                            os.rename(private, base, src_dir_fd=dfd, dst_dir_fd=dfd)   # not the file that was hashed: put it back under its name
                            skipped.append({"path": p, "why": "another file was under this name at the last instant: restored"}); log({"event": "restored", "path": p}); continue
                        rec["allocated"] = got.st_blocks * 512
                        os.unlink(private, dir_fd=dfd)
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
        log({"event": "end", "removed": len(report["removed"]), "freed_bytes": report["freed_bytes"], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    except JournalError as exc:                              # stop at once; the report still says what was removed
        report["journal_failed"] = str(exc)
    finally:
        try:
            jf.close()
        except OSError:
            pass
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return report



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

===== tests/test_prune_manifest.py =====
"""Destructive step of the storage lifecycle on an isolated tree: an approved group is removed file by file, and every
condition that must stop a removal does — before the hash, and again after it (pure; nothing outside tmp_path is
touched). The cases follow the independent review of 2026-12-12."""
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


def setup(tmp_path, extra=None, reasons=("intermediate", "optimizer_intermediate")):
    tmp_path = Path(os.path.realpath(tmp_path))
    (tmp_path / "records").mkdir(exist_ok=True)
    fam = tmp_path / "fam"
    for run, steps in (("a", (500, 1000, 1500)), ("b", (1000, 2000))):
        for s in steps:
            for kind in ("checkpoint", "optim"):
                p = fam / run / "run" / f"{kind}_{s:08d}.pt"; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(f"{run}{kind}{s}".encode() * 50)
    (fam / "a" / "run" / "best_checkpoint.pt").write_bytes(b"best" * 50)
    if extra:
        extra(fam, tmp_path)
    man = tmp_path / "manifest.json"
    assert M.main([str(man), "--family", f"fam={fam}", "--refs", str(tmp_path / "records"), "--min-mb", "0"]) == 0
    q = tmp_path / "queue.json"; q.write_text("[]")
    auth = {"manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(), "mode": "delete", "authorised": "owner, test", "families": ["fam"], "reasons": list(reasons)}
    return fam, man, q, auth, tmp_path


def approve(man, auth, q, prot=PROT, is_open=NOT_OPEN):
    """The dry run, and the authorisation completed with what it reported (what an owner would sign)."""
    dry = L.prune_manifest(str(man), auth, prot, [str(q)], execute=False, is_open=is_open)
    return dry, {**auth, "expected_files": dry["would_remove_files"], "expected_bytes": dry["would_free_bytes"], "expected_set_sha256": dry["would_remove_set_sha256"]}


def names(fam):
    return sorted(str(p.relative_to(fam)) for p in fam.rglob("*.pt"))


def test_dry_run_removes_nothing_and_execute_removes_exactly_what_the_dry_run_showed(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    before = names(fam)
    dry, signed = approve(man, auth, q)
    assert names(fam) == before and not dry["executed"] and dry["freed_bytes"] == 0 and dry["would_remove_files"] == 6 and len(dry["would_remove"]) == 6
    j = tmp / "journal.jsonl"
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(j))
    left = names(fam)
    assert left == ["a/run/best_checkpoint.pt", "a/run/checkpoint_00001500.pt", "a/run/optim_00001500.pt", "b/run/checkpoint_00002000.pt", "b/run/optim_00002000.pt"]
    assert len(rep["removed"]) == 6 and all(len(r["sha256"]) == 64 and r["run_kept_checkpoint"].endswith(("checkpoint_00001500.pt", "checkpoint_00002000.pt")) for r in rep["removed"])
    events = [json.loads(x) for x in j.read_text().splitlines()]
    assert [e["event"] for e in events] == ["start"] + ["removing", "removed"] * 6 + ["end"] and all(len(e["sha256"]) == 64 for e in events if e["event"] == "removing")
    with pytest.raises(SystemExit):                                           # the same signature no longer fits: nothing is left of that set
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j2.jsonl"))
    assert names(fam) == left


def test_the_optimizer_of_the_last_step_needs_its_own_authorisation(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path, reasons=("optimizer_last",))
    _, signed = approve(man, auth, q)
    L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert "a/run/optim_00001500.pt" not in names(fam) and "a/run/optim_00000500.pt" in names(fam) and "a/run/checkpoint_00000500.pt" in names(fam)


CASES = ["live_run_dir_no_slash", "live_two_components", "live_failed_entry", "live_unknown_status", "same_size_rewrite", "other_size", "relinked", "protected", "protected_home", "live", "live_tilde", "live_run_dir", "live_running", "open", "anchor_gone", "anchor_replaced",
         "queue_unreadable", "queue_is_a_dict", "open_unknown", "symlink_instead", "symlinked_parent"]


@pytest.mark.parametrize("case", CASES)
def test_every_stop_condition_stops_the_removal(tmp_path, case, monkeypatch):
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    content = target.read_bytes()
    prot, is_open, why = PROT, NOT_OPEN, None
    if case == "same_size_rewrite":
        target.write_bytes(bytes(len(content))); why = "changed since the manifest"                        # same size, same inode: only the time tells
    elif case == "other_size":
        target.write_bytes(b"short"); why = "changed since the manifest"
    elif case == "relinked":
        os.link(target, tmp / "milestone.pt"); why = "has another name now"
    elif case == "protected":
        prot = [str(fam / "a") + "/*"]; why = "protected path"
    elif case == "protected_home":
        monkeypatch.setenv("HOME", str(tmp)); prot = ["~/fam/a/*"]; why = "protected path"
    elif case == "live":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": f"eval {target}"}, {"id": "y", "status": "PASS", "command": "old"}])); why = "the family's tree is in use by queue entries that have not passed"
    elif case == "live_tilde":
        monkeypatch.setenv("HOME", str(tmp)); q.write_text(json.dumps([{"id": "x", "status": "HELD", "command": "eval ~/fam/a/run/checkpoint_00000500.pt"}])); why = "the family's tree is in use by queue entries that have not passed"
    elif case == "live_run_dir":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": "train --run-dir a/run/ --step 500"}])); why = "named by a live queue entry (the file or its run)"
    elif case == "live_run_dir_no_slash":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": "python eval.py --run-dir a/run --step 500"}])); why = "named by a live queue entry (the file or its run)"
    elif case == "live_two_components":
        q.write_text(json.dumps([{"id": "x", "status": "PENDING", "cwd": "x/a/run"}])); why = "named by a live queue entry (the file or its run)"
    elif case == "live_failed_entry":
        q.write_text(json.dumps([{"id": "x", "status": "FAILED", "command": f"eval {target}"}])); why = "the family's tree is in use by queue entries that have not passed"       # a failed entry can be retried
    elif case == "live_unknown_status":
        q.write_text(json.dumps([{"id": "x", "status": "queued", "command": f"eval {target}"}])); why = "the family's tree is in use by queue entries that have not passed"
    elif case == "live_running":
        q.write_text(json.dumps([{"id": "x", "status": "RUNNING", "command": f"eval {fam}/a/run/checkpoint_00001500.pt"}])); why = "the family's tree is in use by queue entries that have not passed"
    elif case == "open":
        st = target.stat(); is_open = lambda: {(st.st_dev, st.st_ino)}; why = "open by a process"   # noqa: E731
    elif case == "anchor_gone":
        (fam / "a" / "run" / "checkpoint_00001500.pt").unlink(); why = "the run's kept last checkpoint is missing or changed"
    elif case == "anchor_replaced":
        a = fam / "a" / "run" / "checkpoint_00001500.pt"; a.unlink(); a.write_bytes(b"rewritten"); why = "the run's kept last checkpoint is missing or changed"
    elif case == "queue_unreadable":
        q.write_text("{not json"); why = "a queue file cannot be read, or is not a list of entries"
    elif case == "queue_is_a_dict":
        q.write_text(json.dumps({"schema": "x", "entries": [{"id": "x", "status": "PENDING", "command": f"eval {target}"}]})); why = "a queue file cannot be read, or is not a list of entries"
    elif case == "open_unknown":
        is_open = lambda: None; why = "open files cannot be listed on this system"   # noqa: E731
    elif case == "symlink_instead":
        target.unlink(); os.symlink(fam / "a" / "run" / "checkpoint_00001500.pt", target); why = "not a regular file"
    elif case == "symlinked_parent":
        os.rename(fam / "a", tmp / "elsewhere"); os.symlink(tmp / "elsewhere", fam / "a"); why = "a symbolic link in its path"
    dry, signed = approve(man, auth, q, prot, is_open)
    assert any(s["path"] == str(target) and s["why"] == why for s in dry["skipped"]), dry["skipped"][:3]
    if case in ("same_size_rewrite", "other_size"):
        # a rewritten checkpoint changes what its run's end is (it is now the newest, or a stub): the recomputed
        # decisions differ from the approved ones and the WHOLE run is refused — a new manifest is needed
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), signed, prot, [str(q)], execute=True, is_open=is_open, journal=str(tmp / "j.jsonl"))
        assert target.read_bytes() != content and len(names(fam)) == 11
        return
    rep = L.prune_manifest(str(man), signed, prot, [str(q)], execute=True, is_open=is_open, journal=str(tmp / "j.jsonl"))
    assert os.path.lexists(target) and str(target) not in [r["path"] for r in rep["removed"]]
    if case in ("same_size_rewrite", "other_size"):
        assert target.read_bytes() != content                                 # the rewritten file is what stayed
    if case in ("anchor_gone", "anchor_replaced", "protected", "live_run_dir", "live_run_dir_no_slash", "live_two_components"):   # the whole run a is left alone, run b is still pruned
        assert (fam / "a" / "run" / "optim_00000500.pt").exists() and not (fam / "b" / "run" / "checkpoint_00001000.pt").exists()
    if case in ("queue_unreadable", "queue_is_a_dict", "open_unknown", "live", "live_tilde", "live_failed_entry", "live_unknown_status", "live_running"):
        assert not rep["removed"]                                             # fail closed, or the whole tree is in use


@pytest.mark.parametrize("during", ["modified", "opened", "hardlinked", "anchor_removed", "anchor_touched", "queued", "vanished"])
def test_whatever_happens_while_a_file_is_hashed_is_seen_before_it_is_removed(tmp_path, during):
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)
    opened = set()

    def hasher(p):
        if p == str(target):
            if during == "modified":
                target.write_bytes(bytes(target.stat().st_size))
            elif during == "opened":
                st = target.stat(); opened.add((st.st_dev, st.st_ino))
            elif during == "hardlinked":
                os.link(target, tmp / "frozen.pt")
            elif during == "anchor_removed":
                (fam / "a" / "run" / "checkpoint_00001500.pt").unlink()
            elif during == "anchor_touched":
                os.utime(fam / "a" / "run" / "checkpoint_00001500.pt", ns=(1, 1))
            elif during == "queued":
                q.write_text(json.dumps([{"id": "n", "status": "PENDING", "command": f"eval {target}"}]))
            elif during == "vanished":
                target.unlink()
        return "0" * 64
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=lambda: set(opened), hasher=hasher, journal=str(tmp / "j.jsonl"))
    assert str(target) not in [r["path"] for r in rep["removed"]] and any(s["path"] == str(target) for s in rep["skipped"])
    assert target.exists() or during == "vanished"
    if during != "queued":                                                    # a new live entry in the tree stops the rest of the tree too
        assert not (fam / "b" / "run" / "checkpoint_00001000.pt").exists()    # otherwise the other files of the approved set went on


def test_a_campaign_tree_that_queue_entries_still_work_in_is_left_whole(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    q.write_text(json.dumps([{"id": "x", "status": "PENDING", "command": f"train --out {fam}/c/run"}, {"id": "y", "status": "PASS", "command": "old"}]))
    dry, signed = approve(man, auth, q)
    assert dry["would_remove_files"] == 0 and {s["why"] for s in dry["skipped"]} == {"the family's tree is in use by queue entries that have not passed"}
    q.write_text(json.dumps([{"id": "x", "status": "PASS", "command": f"train --out {fam}/c/run"}]))
    assert approve(man, auth, q)[0]["would_remove_files"] == 6                 # once everything has passed the tree is prunable


def test_a_different_set_of_the_same_count_and_size_is_not_the_approved_set(tmp_path):
    """Review round 2: run a is busy at the dry run and free at the execution, run b the other way round — equal sizes."""
    def extra(fam, tmp):
        for run in ("p", "r"):
            for s in (100, 200):
                x = fam / run / "run" / f"checkpoint_{s:08d}.pt"; x.parent.mkdir(parents=True, exist_ok=True); x.write_bytes(b"z" * 777)
    fam, man, q, auth, tmp = setup(tmp_path, extra, reasons=("intermediate",))
    busy = lambda run: json.dumps([{"id": "x", "status": "RUNNING", "command": f"eval --run-dir {run}/run"}] + [{"id": n, "status": "RUNNING", "command": f"x {n}/run"} for n in ("a", "b")])   # noqa: E731
    q.write_text(busy("p"))
    dry, signed = approve(man, auth, q)
    assert [os.path.relpath(r["path"], fam) for r in dry["would_remove"]] == ["r/run/checkpoint_00000100.pt"]
    q.write_text(busy("r"))
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert (fam / "p" / "run" / "checkpoint_00000100.pt").exists() and (fam / "r" / "run" / "checkpoint_00000100.pt").exists()


@pytest.mark.parametrize("entry", ["cd $STAGE/TREE && python train.py", '{"cwd": "$HOME/x/TREE"}', "bash $STAGE/TREE/v3/run.sh R10-X", "python eval.py ROOT/c/run/checkpoint_1.pt", "eval ROOT"])
def test_a_tree_named_through_a_variable_a_working_directory_or_without_a_slash_is_in_use(tmp_path, entry):
    fam, man, q, auth, tmp = setup(tmp_path)
    tree = "/".join(str(fam).split("/")[-2:])
    q.write_text(json.dumps([{"id": "x", "status": "HELD", "command": entry.replace("TREE", tree).replace("ROOT", str(fam))}]))
    dry, _ = approve(man, auth, q)
    assert dry["would_remove_files"] == 0 and {s["why"] for s in dry["skipped"]} == {"the family's tree is in use by queue entries that have not passed"}
    q.write_text(json.dumps([{"id": "x", "status": "HELD", "command": f"bash $STAGE/{tree}_old/run.sh; ls {fam}2"}]))          # a longer name is another tree
    assert approve(man, auth, q)[0]["would_remove_files"] == 6


@pytest.mark.parametrize("name,entry,hit", [("weekend", "python eval.py --run-dir $STAGE/weekend/r2/run", True), ("weekend", '{"cwd": "/somewhere", "command": "python eval.py weekend/r2/run"}', True),
                                             ("weekend", "ls /data/weekend", True), ("weekend", "python x.py ${STAGE}/weekend", True), ("checkpoints", "cp $STAGE/checkpoints/a.pt /tmp", True),
                                             ("weekend", "bash $STAGE/weekend_old/run.sh; echo weekend2; echo the weekend run", False), ("checkpoints", "python train.py --out other/checkpoints/x", False)])
def test_a_tree_one_level_under_a_variable_is_recognised_by_its_name(name, entry, hit):
    assert L.tree_in_use(f"/home/u/stage/{name}", entry) is hit


def test_a_run_named_by_two_components_is_live(tmp_path):
    """Review round 4: `$AFR/a6/run` names the run .../recipe_africa/a6/run."""
    p = "/home/u/lab/phon/recipe_africa/a6/run/checkpoint_00001000.pt"
    assert L.named_live(p, 'python eval.py --run-dir $AFR/a6/run') and L.named_live(p, '{"run_dir": "a6/run"}') and L.named_live(p, "x $R/a6/run/checkpoint_00001000.pt")
    assert not L.named_live(p, "python eval.py --run-dir $AFR/a60/run") and not L.named_live(p, "x $AFR/b6/run")
    assert L.named_live("/home/u/stage/r9/runs/W2-foo/checkpoint_000500.pt", "bash go.sh $STAGE/runs/W2-foo") and not L.named_live("/home/u/stage/r9/runs/W2-foo/checkpoint_000500.pt", "bash go.sh $STAGE/runs/W2-foo2")


# sync calls: 1 start; then per file: tombstone, directory, "removed" line. 2 = the first tombstone, 4 = the first "removed" line, 5 = the second tombstone, 6 = the second directory sync
@pytest.mark.parametrize("fail_at,removed", [(1, 0), (2, 0), (4, 1), (5, 1), (6, 2)])
def test_a_journal_that_cannot_be_written_stops_the_run_and_the_report_still_says_what_went(tmp_path, monkeypatch, fail_at, removed):
    fam, man, q, auth, tmp = setup(tmp_path)
    _, signed = approve(man, auth, q)
    real_fsync, n = os.fsync, {"calls": 0}

    def fsync(fd):
        n["calls"] += 1
        if n["calls"] >= fail_at:
            raise OSError(28, "No space left on device")
        return real_fsync(fd)
    monkeypatch.setattr(L.os, "fsync", fsync)
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    monkeypatch.undo()
    assert rep["journal_failed"] and len(rep["removed"]) == removed and len(names(fam)) == 11 - removed   # nothing is removed without its tombstone, and the run stopped at once
    assert all(not os.path.exists(r["path"]) for r in rep["removed"])


@pytest.mark.parametrize("late", ["record", "symlink", "milestone", "hardlink_elsewhere"])
def test_a_dependency_that_appears_after_the_dry_run_refuses_the_whole_execution(tmp_path, late):
    """Final review: the approved set is checked against the records, links and milestones AS THEY ARE at execution."""
    ms = None

    def extra(fam, tmp):
        nonlocal ms
        ms = tmp / "milestones.json"; ms.write_text(json.dumps({"milestones": []}))
    fam, man, q, auth, tmp = setup(tmp_path, extra)
    body = json.loads(man.read_text()); body["milestones_file"] = str(ms); man.write_text(json.dumps(body))
    auth = {**auth, "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest()}
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)
    if late == "record":
        (tmp / "records" / "child.yaml").write_text(f"init: {target}\n")
    elif late == "symlink":
        os.symlink(target, tmp / "records" / "selected.pt")
    elif late == "milestone":
        ms.write_text(json.dumps({"milestones": [{"path": "a/run/checkpoint_00000500.pt", "why": "found in the training record"}]}))
    elif late == "hardlink_elsewhere":
        os.link(target, tmp / "frozen.pt")
    before = names(fam)
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert names(fam) == before and not os.path.exists(tmp / "j.jsonl")


def test_a_file_put_under_the_name_at_the_last_instant_is_restored_not_removed(tmp_path, monkeypatch):
    """Final review: between the last check and the removal another process replaces the file under the same name."""
    fam, man, q, auth, tmp = setup(tmp_path)
    target = fam / "a" / "run" / "checkpoint_00000500.pt"
    _, signed = approve(man, auth, q)
    real_rename, done = os.rename, {"n": 0}

    def rename(src, dst, *a, **k):
        if str(src) == target.name and not done["n"]:           # just before OUR rename: the name now holds another file (a published model, say)
            done["n"] = 1
            target.unlink(); target.write_bytes(b"a new, precious file under the old name")
        return real_rename(src, dst, *a, **k)
    monkeypatch.setattr(L.os, "rename", rename)
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    monkeypatch.undo()
    assert target.read_bytes() == b"a new, precious file under the old name"
    assert str(target) not in [r["path"] for r in rep["removed"]] and any(s["path"] == str(target) and "restored" in s["why"] for s in rep["skipped"])
    assert not list(fam.rglob("*.removing")) and len(rep["removed"]) == 5


def test_the_queue_locks_are_held_for_each_removal_and_a_busy_lock_skips_the_file(tmp_path):
    import fcntl
    fam, man, q, auth, tmp = setup(tmp_path)
    _, signed = approve(man, auth, q)
    held = os.open(str(q) + ".lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(held, fcntl.LOCK_EX)
    orig = L._QueueLocks.__init__
    L._QueueLocks.__init__ = lambda self, qf, wait_s=30.0: orig(self, qf, 0.3)
    try:
        rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    finally:
        L._QueueLocks.__init__ = orig; os.close(held)
    assert not rep["removed"] and len(names(fam)) == 11 and all("queue lock busy" in s["why"] for s in rep["skipped"])


def test_an_error_on_one_file_is_recorded_and_the_journal_keeps_what_was_removed_before_it(tmp_path):
    fam, man, q, auth, tmp = setup(tmp_path)
    _, signed = approve(man, auth, q)
    calls = []

    def hasher(p):
        calls.append(p)
        if len(calls) == 3:
            raise PermissionError("no read access")
        return "1" * 64
    j = tmp / "j.jsonl"
    rep = L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, hasher=hasher, journal=str(j))
    events = [json.loads(x) for x in j.read_text().splitlines()]
    assert len(rep["removed"]) == 5 and sum(e["event"] == "error" for e in events) == 1 and sum(e["event"] == "removed" for e in events) == 5 and events[-1]["event"] == "end"
    assert os.path.exists(calls[2]) and any(s["why"].startswith("error: PermissionError") for s in rep["skipped"])


def test_authorisations_that_do_not_fit_are_refused_before_anything_is_touched(tmp_path, monkeypatch):
    fam, man, q, auth, tmp = setup(tmp_path)
    before = names(fam)
    _, signed = approve(man, auth, q)
    j = str(tmp / "j.jsonl")
    for bad in ({**signed, "manifest_sha256": "0" * 64}, {**signed, "mode": "dry"}, {**signed, "authorised": " "}, {**signed, "families": ["other"]}, {**signed, "families": []},
                {**signed, "reasons": ["last"]}, {**signed, "reasons": []}, {**signed, "expected_files": signed["expected_files"] + 1}, {**signed, "expected_bytes": 1},
                {k: v for k, v in signed.items() if k != "expected_files"}, {**signed, "expected_set_sha256": "0" * 64}, {k: v for k, v in signed.items() if k != "expected_set_sha256"}):
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), bad, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    for kwargs in ({"policy_protected": [], "queue_files": [str(q)]}, {"policy_protected": PROT, "queue_files": []}):
        with pytest.raises(SystemExit):
            L.prune_manifest(str(man), signed, kwargs["policy_protected"], kwargs["queue_files"], execute=True, is_open=NOT_OPEN, journal=j)
    with pytest.raises(SystemExit):                                           # executing without a journal
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN)
    monkeypatch.setattr(L.os, "geteuid", lambda: 0, raising=False)
    with pytest.raises(SystemExit):                                           # as root
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    monkeypatch.undo()
    other = json.loads(man.read_text()); other["host"] = "another-machine"; (tmp / "other.json").write_text(json.dumps(other))
    with pytest.raises(SystemExit):                                           # a manifest made on another machine
        L.prune_manifest(str(tmp / "other.json"), {**signed, "manifest_sha256": hashlib.sha256((tmp / "other.json").read_bytes()).hexdigest()}, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    old = json.loads(man.read_text()); old["generated_at"] = "2026-01-01T00:00:00Z"; (tmp / "old.json").write_text(json.dumps(old))
    with pytest.raises(SystemExit):                                           # a manifest made long ago: records written since are not in it
        L.prune_manifest(str(tmp / "old.json"), {**signed, "manifest_sha256": hashlib.sha256((tmp / "old.json").read_bytes()).hexdigest()}, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    man.write_text(man.read_text() + " ")                                     # the manifest was edited after the approval
    with pytest.raises(SystemExit):
        L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=j)
    assert names(fam) == before and not os.path.exists(j)


def test_kept_files_are_never_removed_whatever_the_authorisation_says(tmp_path):
    """References, hardlinks, symbolic-link targets, best and last stay even with every reason authorised."""
    def extra(fam, tmp):
        (tmp / "records" / "child.sh").write_text(f"cp {fam}/a/run/checkpoint_00000500.pt somewhere\n")
        os.link(fam / "b" / "run" / "checkpoint_00001000.pt", tmp / "frozen.pt")
        os.symlink(fam / "a" / "run" / "checkpoint_00001000.pt", fam / "a" / "run" / "selected.pt")
    fam, man, q, auth, tmp = setup(tmp_path, extra, reasons=L.GROUP_REASONS)
    _, signed = approve(man, auth, q)
    L.prune_manifest(str(man), signed, PROT, [str(q)], execute=True, is_open=NOT_OPEN, journal=str(tmp / "j.jsonl"))
    assert names(fam) == ["a/run/best_checkpoint.pt", "a/run/checkpoint_00000500.pt", "a/run/checkpoint_00001000.pt", "a/run/checkpoint_00001500.pt", "a/run/selected.pt",
                          "b/run/checkpoint_00001000.pt", "b/run/checkpoint_00002000.pt"]


def test_the_real_open_file_listing_sees_a_file_this_process_holds_open(tmp_path):
    if not os.path.isdir("/proc"):
        pytest.skip("no /proc on this system (the prune refuses to remove anything there)")
    p = tmp_path / "held.pt"; p.write_bytes(b"x")
    with open(p, "rb"):
        st = p.stat()
        assert (st.st_dev, st.st_ino) in L.open_files()


def test_command_line_dry_run_then_execute(tmp_path):
    if not os.path.isdir("/proc"):
        pytest.skip("no /proc on this system: the command line uses the real open-file listing and refuses everything")
    fam, man, q, auth, tmp = setup(tmp_path)
    pol = tmp / "policy.json"; pol.write_text(json.dumps({"protected": PROT}))
    a = tmp / "auth.json"; a.write_text(json.dumps(auth))
    assert L.main(["prune-manifest", str(man), str(a), str(pol), str(tmp / "dry.json"), str(q)]) == 0
    dry = json.loads((tmp / "dry.json").read_text())
    assert not dry["executed"] and len(names(fam)) == 11 and not os.path.exists(str(tmp / "dry.json") + ".journal.jsonl")
    a.write_text(json.dumps({**auth, "expected_files": dry["would_remove_files"], "expected_bytes": dry["would_free_bytes"], "expected_set_sha256": dry["would_remove_set_sha256"]}))
    with pytest.raises(SystemExit):
        L.main(["prune-manifest", str(man), str(a), str(pol), str(tmp / "dry.json"), str(q), "--execute"])       # the output exists
    assert L.main(["prune-manifest", str(man), str(a), str(pol), str(tmp / "run.json"), str(q), "--execute"]) == 0
    assert len(names(fam)) == 5 and os.path.exists(str(tmp / "run.json") + ".journal.jsonl") and json.loads((tmp / "run.json").read_text())["executed"]

===== tests/test_family_manifest.py =====
"""family_manifest.py: what a historical run keeps and what it offers for removal, on synthetic trees (pure).
Each case of the independent review of 2026-12-12 that could turn a file to keep into a file to remove has a test."""
import importlib.util
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("family_manifest", ROOT / "tools" / "storage" / "family_manifest.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def put(p: Path, n=3000):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x" * n)


def decide(fam, refs_root, milestones=None, comps=2):
    files, t1 = M.weights_under(str(fam), 1)
    refs, notes = M.references([str(refs_root)])
    out = M.decide(files, refs, milestones, set(notes["link_targets"]) | t1)
    return {"/".join(f["path"].split("/")[-comps:]): (f["decision"], f["reason"]) for f in out}


def tree(tmp_path):
    fam = tmp_path / "fam"
    for s in (1000, 2000, 3000):
        put(fam / "s4" / f"checkpoint_{s:06d}.pt"); put(fam / "s4" / f"optim_{s:06d}.pt")
    put(fam / "s4" / "best_checkpoint.pt"); put(fam / "s4" / "model.safetensors"); put(fam / "s4" / "strange_weights.pt")
    for s in (500, 1000):
        put(fam / "s5" / f"checkpoint_{s:06d}.pt"); put(fam / "s5" / f"optim_{s:06d}.pt")
    (fam / "s5" / "config.yaml").write_text("init: ../s4/checkpoint_002000.pt\nnote: own file checkpoint_000500.pt\n")
    (fam / "s4" / "train.log").write_text(f"[20-11 15:12:58 INFO training.checkpointing] saved {fam}/s4/checkpoint_001000.pt\n")   # the run's own log: not a reference
    os.makedirs(tmp_path / "frozen"); os.link(fam / "s5" / "checkpoint_000500.pt", tmp_path / "frozen" / "m.pt")
    put(fam / "exports" / "model.safetensors")
    return fam


def test_decisions_per_file(tmp_path):
    d = decide(tree(tmp_path), tmp_path)
    assert d["s4/checkpoint_003000.pt"] == ("KEEP", "last") and d["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    assert d["s4/checkpoint_002000.pt"] == ("KEEP", "referenced")                       # the parent of s5
    assert d["s4/optim_001000.pt"] == ("REMOVE", "optimizer_intermediate") and d["s4/optim_002000.pt"] == ("REMOVE", "optimizer_intermediate")
    assert d["s4/optim_003000.pt"] == ("REMOVE", "optimizer_last")
    assert d["s4/best_checkpoint.pt"] == ("KEEP", "best") and d["s4/model.safetensors"] == ("KEEP", "export") and d["s4/strange_weights.pt"] == ("KEEP", "unknown")
    assert d["s5/checkpoint_000500.pt"] == ("KEEP", "hardlinked") and d["s5/checkpoint_001000.pt"] == ("KEEP", "last")
    assert d["exports/model.safetensors"] == ("KEEP", "export")


def test_what_is_not_a_reference_and_what_is(tmp_path):
    fam = tree(tmp_path)
    (tmp_path / "note.md").write_text("we looked at checkpoint_001000.pt once\n")                                   # a bare name
    (tmp_path / "other.log").write_text(f"[20-11 15:12:53 INFO training.checkpointing] saved {fam}/s4/checkpoint_001000.pt\n"
                                        f"[20-11 15:12:53 INFO training.checkpointing] new best loss=0.37 at step 500: saved {fam}/s4/checkpoint_001000.pt\n")
    (tmp_path / "audit_inventory_m1.json").write_text(f"{fam}/s4/checkpoint_001000.pt\n")                          # a storage listing, by name
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("REMOVE", "intermediate")
    (tmp_path / "child.log").write_text(f"[INFO] resumed from {fam}/s4/checkpoint_001000.pt (step 1000)\n")        # a child states its parent in its log
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (tmp_path / "child.log").unlink()
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"note": "saved raw+ema eval", "ckpt": f"{fam}/s4/checkpoint_001000.pt"}) + "\n")   # "saved" outside a log file
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (tmp_path / "ledger.jsonl").unlink()
    (tmp_path / "eval.log").write_text(f"evaluated {fam}/s4/checkpoint_001000.pt; saved report to out.json\n")      # "saved" in a log line that is not the trainer's
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (tmp_path / "eval.log").unlink()
    (fam / "s4" / "eval_1000.json").write_text(json.dumps({"checkpoint": f"{fam}/s4/checkpoint_001000.pt"}))        # an evaluation file put in the run directory
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (fam / "s4" / "eval_1000.json").unlink()
    (tmp_path / "elsewhere").mkdir(); (tmp_path / "elsewhere" / "eval.json").write_text(json.dumps({"checkpoint": f"{fam}/s4/checkpoint_001000.pt"}))
    (tmp_path / "records2").mkdir(); os.symlink(tmp_path / "elsewhere" / "eval.json", tmp_path / "records2" / "current_eval.json")   # a record reached through a link
    files, t1 = M.weights_under(str(fam), 1); refs, notes = M.references([str(tmp_path / "records2")])
    assert {os.path.basename(f["path"]): f["reason"] for f in M.decide(files, refs, None, t1) if "s4" in f["path"]}["checkpoint_001000.pt"] == "referenced"
    (tmp_path / "elsewhere" / "eval.json").unlink()
    (tmp_path / "model_inventory.md").write_text(f"selected: {fam}/s4/checkpoint_001000.pt\n")                      # not a storage listing despite its name
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")
    (tmp_path / "model_inventory.md").unlink()
    (tmp_path / "queue.json").write_text(json.dumps([{"id": i, "command": f"eval /other/r{i}/train/checkpoint_000001.pt"} for i in range(90)] + [{"id": "x", "command": f"eval {fam}/s4/checkpoint_001000.pt"}]))
    assert decide(fam, tmp_path)["s4/checkpoint_001000.pt"] == ("KEEP", "referenced")                               # a long queue file is not an inventory


def test_names_written_with_another_prefix_a_template_or_relative_to_a_working_directory_still_match(tmp_path):
    fam = tmp_path / "fam"
    for run in ("s4", "s6"):
        for s in (7000, 8000):
            put(fam / run / "run" / f"checkpoint_{s:08d}.pt")
    for text in ("cp /home/someone_else/lab/fam/s4/run/checkpoint_00007000.pt x.pt\n", 'load("${ROOT}/s4/run/checkpoint_00007000.pt")\n', "python eval.py s4/run/checkpoint_00007000.pt\n"):
        (tmp_path / "rec.sh").write_text(text)
        d = decide(fam, tmp_path, comps=3)
        assert d["s4/run/checkpoint_00007000.pt"] == ("KEEP", "referenced"), text
        assert d["s6/run/checkpoint_00007000.pt"] == ("REMOVE", "intermediate"), text          # the other run with the same file name is not kept by it
    (tmp_path / "rec.sh").unlink()
    (fam / "s4" / "eval.sh").write_text("python eval.py run/checkpoint_00007000.pt\n")           # run from the run's parent directory
    d = decide(fam, tmp_path, comps=3)
    assert d["s4/run/checkpoint_00007000.pt"] == ("KEEP", "referenced") and d["s6/run/checkpoint_00007000.pt"] == ("REMOVE", "intermediate")
    (fam / "s4" / "eval.sh").unlink()
    (fam / "s4" / "run" / "eval_7000").mkdir(); (fam / "s4" / "run" / "eval_7000" / "metrics.json").write_text(json.dumps({"checkpoint": "../checkpoint_00007000.pt"}))
    assert decide(fam, tmp_path, comps=3)["s4/run/checkpoint_00007000.pt"] == ("KEEP", "referenced")   # an evaluation stored under the run is a reference
    (fam / "s4" / "run" / "logs").mkdir(); (fam / "s6" / "run" / "logs").mkdir()
    (fam / "s6" / "run" / "logs" / "train.log").write_text(f"saved {fam}/s6/run/checkpoint_00007000.pt\n")
    (fam / "s6" / "run" / "progress.jsonl").write_text(json.dumps({"checkpoint": f"{fam}/s6/run/checkpoint_00007000.pt"}) + "\n")
    assert decide(fam, tmp_path, comps=3)["s6/run/checkpoint_00007000.pt"] == ("REMOVE", "intermediate")   # the run's own progress and logs are not


def test_prefixed_names_symbolic_links_and_restarted_runs_are_kept(tmp_path):
    fam = tmp_path / "fam"
    for s in (5000, 7000, 15000):
        put(fam / "a" / "run" / f"checkpoint_{s:08d}.pt")
    put(fam / "a" / "run" / "best_checkpoint_00007000.pt"); put(fam / "a" / "run" / "ema_checkpoint_00005000.pt"); put(fam / "a" / "run" / "optim_extra_00005000.pt")
    os.symlink(fam / "a" / "run" / "checkpoint_00007000.pt", fam / "a" / "run" / "best_checkpoint.pt")
    d = decide(fam, tmp_path)
    assert d["run/best_checkpoint_00007000.pt"][0] == "KEEP" and d["run/ema_checkpoint_00005000.pt"] == ("KEEP", "unknown") and d["run/optim_extra_00005000.pt"] == ("KEEP", "unknown")
    assert d["run/checkpoint_00007000.pt"] == ("KEEP", "symlink_target") and d["run/checkpoint_00005000.pt"] == ("REMOVE", "intermediate")
    (tmp_path / "milestones").mkdir(); os.symlink(fam / "a" / "run", tmp_path / "milestones" / "a_run")            # a link to the directory keeps all of it
    assert decide(fam, tmp_path)["run/checkpoint_00005000.pt"] == ("KEEP", "symlink_target")
    fam2 = tmp_path / "fam2"
    put(fam2 / "r" / "checkpoint_00005000.pt"); put(fam2 / "r" / "checkpoint_00001000.pt"); put(fam2 / "r" / "checkpoint_00002000.pt")
    now = time.time(); os.utime(fam2 / "r" / "checkpoint_00005000.pt", (now - 500, now - 500)); os.utime(fam2 / "r" / "checkpoint_00001000.pt", (now - 100, now - 100))
    d = decide(fam2, fam2)
    assert d["r/checkpoint_00005000.pt"] == ("KEEP", "last") and d["r/checkpoint_00002000.pt"] == ("KEEP", "newest") and d["r/checkpoint_00001000.pt"] == ("REMOVE", "intermediate")


def test_a_partly_written_checkpoint_and_several_stubs_do_not_define_the_end(tmp_path):
    """Review round 3: a 60 % partial write, and one good checkpoint beside two tiny stubs."""
    fam = tmp_path / "fam"
    put(fam / "r" / "checkpoint_00001000.pt", 1_000_000); put(fam / "r" / "checkpoint_00002000.pt", 1_000_000); put(fam / "r" / "optim_00002000.pt", 1_000_000)
    put(fam / "r" / "checkpoint_00003000.pt", 600_000)
    put(fam / "q" / "checkpoint_00000500.pt", 500_000); put(fam / "q" / "checkpoint_00001000.pt", 0); put(fam / "q" / "checkpoint_00001500.pt", 4096)
    files, _ = M.weights_under(str(fam), 1)
    d = {"/".join(f["path"].split("/")[-2:]): (f["decision"], f["reason"]) for f in M.decide(files, {})}
    assert all(v == ("KEEP", "unknown") for v in d.values()), d                # a run with an incomplete checkpoint is left whole, optimizers included


def test_records_in_the_run_directory_that_are_not_the_trainers_bookkeeping_are_references(tmp_path):
    """Review round 3: best.json, results.json and an evaluation log under logs/ name checkpoints that must stay."""
    for name, text in (("best.json", '{"best": "checkpoint_00001000.pt"}'), ("best.json", '{"best": "FAM/a/run/checkpoint_00001000.pt"}'), ("results.json", '{"evaluated": "FAM/a/run/checkpoint_00001000.pt"}'), ("logs/eval_1000.log", "evaluated FAM/a/run/checkpoint_00001000.pt"),
                       ("logs/eval.json", '{"ckpt": "FAM/a/run/checkpoint_00001000.pt"}')):
        fam = tmp_path / (name.replace("/", "_") + str(len(text))) / "fam"
        for s in (1000, 2000, 3000):
            put(fam / "a" / "run" / f"checkpoint_{s:08d}.pt")
        rec = fam / "a" / "run" / name; rec.parent.mkdir(exist_ok=True); rec.write_text(text.replace("FAM", str(fam)))
        (fam / "a" / "run" / "logs").mkdir(exist_ok=True)
        (fam / "a" / "run" / "logs" / "train_1.log").write_text(f"[x INFO training.checkpointing] saved {fam}/a/run/checkpoint_00002000.pt\nstep 2000 loss 1 {fam}/a/run/checkpoint_00002000.pt\n")
        (fam / "a" / "run" / "progress.jsonl").write_text(json.dumps({"ckpt": f"{fam}/a/run/checkpoint_00002000.pt"}))
        d = decide(fam, fam)
        assert d["run/checkpoint_00001000.pt"] == ("KEEP", "referenced"), name
        assert d["run/checkpoint_00002000.pt"] == ("REMOVE", "intermediate"), name            # the trainer's own log and progress file keep nothing


def test_a_linked_directory_of_records_is_named_as_not_walked_and_ordinary_names_are_not_listings(tmp_path):
    fam = tree(tmp_path)
    (tmp_path / "reports").mkdir(); (tmp_path / "recs").mkdir(); os.symlink(tmp_path / "reports", tmp_path / "recs" / "eval_reports")
    for n in ("weights.json", "refs.json", "groups.json", "group_afr.tsv", "classified.json"):
        (tmp_path / "recs" / n).write_text(f"{fam}/s4/checkpoint_001000.pt\n")
        refs, notes = M.references([str(tmp_path / "recs")])
        assert not notes["inventories"] and any(k.endswith("s4/checkpoint_001000.pt") for k in refs), n
        (tmp_path / "recs" / n).unlink()
    assert notes["linked_directories_not_walked"] == [str(tmp_path / "recs" / "eval_reports")]
    (tmp_path / "reports" / "evaluation.json").write_text(f"{fam}/s4/checkpoint_001000.pt\n"); os.symlink(tmp_path / "reports" / "evaluation.json", tmp_path / "recs" / "current")
    assert any(k.endswith("s4/checkpoint_001000.pt") for k in M.references([str(tmp_path / "recs")])[0])          # a link without an extension to a text record is read
    locked = tmp_path / "recs" / "locked"; locked.mkdir(); (locked / "x.json").write_text("y"); os.chmod(locked, 0)
    try:
        if os.geteuid() != 0:
            assert M.references([str(tmp_path / "recs")])[1]["unreadable_directories"] == [str(locked)]
    finally:
        os.chmod(locked, 0o700)
    (tmp_path / "storage_audit_20261212").mkdir(); (tmp_path / "storage_audit_20261212" / "weights.json").write_text(f"{fam}/s4/checkpoint_001000.pt\n")
    refs, notes = M.references([str(tmp_path / "storage_audit_20261212")])
    assert len(notes["inventories"]) == 1 and not refs


def test_a_stub_left_by_a_crash_does_not_make_the_last_good_checkpoint_removable(tmp_path):
    """Review round 2: an empty or short highest-step file is not the run's end."""
    fam = tmp_path / "fam"
    put(fam / "r" / "checkpoint_00001000.pt", 500_000); put(fam / "r" / "checkpoint_00002000.pt", 500_000); put(fam / "r" / "optim_00002000.pt", 500_000)
    put(fam / "r" / "checkpoint_00003000.pt", 0); put(fam / "q" / "checkpoint_00000500.pt", 400_000); put(fam / "q" / "checkpoint_00001000.pt", 4_000)
    files, _ = M.weights_under(str(fam), 100_000)
    d = {"/".join(f["path"].split("/")[-2:]): (f["decision"], f["reason"]) for f in M.decide(files, {})}
    assert all(v == ("KEEP", "unknown") for v in d.values()), d


def test_the_optimizer_of_a_restarted_runs_newest_checkpoint_is_not_an_intermediate_one(tmp_path):
    fam = tmp_path / "fam"
    for s in (5000, 2000, 1000):
        put(fam / "r" / f"checkpoint_{s:08d}.pt"); put(fam / "r" / f"optim_{s:08d}.pt")
    now = time.time()
    for s, age in ((5000, 500), (1000, 100), (2000, 0)):
        os.utime(fam / "r" / f"checkpoint_{s:08d}.pt", (now - age, now - age))
    d = decide(fam, fam)
    assert d["r/optim_00002000.pt"] == ("REMOVE", "optimizer_last") and d["r/optim_00005000.pt"] == ("REMOVE", "optimizer_last") and d["r/optim_00001000.pt"] == ("REMOVE", "optimizer_intermediate")


def test_a_documented_milestone_is_kept_and_an_unmatched_one_is_reported(tmp_path):
    """The published checkpoint of a run whose training went on after it (a6@11000, last step 11500) must not be offered."""
    fam = tmp_path / "recipe_africa"
    for s in (10500, 11000, 11500):
        put(fam / "a6" / "run" / f"checkpoint_{s:08d}.pt"); put(fam / "a6" / "run" / f"optim_{s:08d}.pt")
    d = decide(fam, tmp_path / "none", ["recipe_africa/a6/run/checkpoint_00011000.pt"])
    assert d["run/checkpoint_00011000.pt"] == ("KEEP", "milestone") and d["run/checkpoint_00010500.pt"] == ("REMOVE", "intermediate") and d["run/checkpoint_00011500.pt"] == ("KEEP", "last")
    assert d["run/optim_00011000.pt"] == ("REMOVE", "optimizer_intermediate")
    ms = tmp_path / "ms.json"
    ms.write_text(json.dumps({"milestones": [{"path": "recipe_africa/a6/run/checkpoint_00011000.pt", "why": "published"}, {"path": "recipe_eu/s9/run/checkpoint_00015000.pt", "why": "elsewhere"}]}))
    out = tmp_path / "o.json"; (tmp_path / "recs").mkdir()
    args = [str(out), "--family", f"f={fam}", "--refs", str(tmp_path / "recs"), "--milestones", str(ms), "--min-mb", "0"]
    assert M.main(args) == 0 and M.main(args) == 2                                           # the output is never overwritten
    body = json.loads(out.read_text())
    assert body["families"]["f"]["summary"]["by_decision"]["KEEP:milestone"]["files"] == 1 and body["milestones_without_a_file"] == ["recipe_eu/s9/run/checkpoint_00015000.pt"]
    assert body["schema"] == "upb-family-manifest/4" and body["milestones_file"] == str(ms) and body["host"] and all("mtime_ns" in f for f in body["families"]["f"]["files"])
    assert M.main([str(tmp_path / "x.json")]) == 2


def test_records_that_were_not_read_are_named(tmp_path):
    tree(tmp_path)
    (tmp_path / "prune_manifest_w1.json").write_text("x")
    refs, notes = M.references([str(tmp_path)], max_bytes=10)
    assert any(p.endswith("prune_manifest_w1.json") for p in notes["inventories"]) and any(p.endswith("config.yaml") for p in notes["too_large"])

===== config/storage_policy.json =====
{
 "schema": "upb-storage-policy/1",
 "note": "First match wins after `protected`. A file no rule names is UNKNOWN and is never proposed. Age is not a criterion. REBUILDABLE is only for caches a tool refills by itself; failed attempts, smoke evidence and anything inside an evacuation or moved-aside tree are never rebuildable. The current campaign tree (upb_native_r9, gap_cycle_*) is protected as a whole while the campaign runs: pruning it is a separate, explicit change of this file when its lanes are empty.",
 "thresholds_gib": {
  "preferred_after_cleanup": 1500,
  "healthy": 1000,
  "warning": 750,
  "restrict_storage_heavy_jobs": 350,
  "critical": 150,
  "emergency_reserve": 100
 },
 "protected": [
  "~/upb-remote-evacuation-20261129/*",
  "*/moved_aside/*",
  "*/_moved_aside/*",
  "*moved_aside*",
  "~/mynah-s2s-ml-archive/*",
  "~/fable-upb-staging/regression/upb_native_r9/runs/W2-*",
  "~/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/W2-*",
  "~/fable-upb-staging/gap_cycle_*/runs/PARENT/*",
  "~/fable-upb-staging/regression/upb_native/english24l/*",
  "~/frankenstein-lab/afrique*",
  "~/fable-upb-staging/data/*",
  "~/fable-upb-staging/run/*",
  "~/disk/ft-audio/*",
  "~/fable-upb-staging/preserved_tmp_evidence_*",
  "~/fable-upb-staging/gap_cycle_*.failed_*",
  "~/fable-upb-staging/gap_cycle_*.superseded_*",
  "~/fable-upb-staging/regression/upb_native_r9/*",
  "~/fable-upb-staging/gap_cycle_*"
 ],
 "rules": [
  {
   "class": "REBUILDABLE",
   "glob": [
    "~/.cache/pip/*",
    "~/.cache/uv/*",
    "*/__pycache__/*",
    "*/.ruff_cache/*",
    "*/.pytest_cache/*"
   ],
   "reason": "tool cache, refilled on use"
  },
  {
   "class": "RECENT",
   "glob": [
    "~/fable-upb-staging/regression/upb_native_r9/*",
    "~/fable-upb-staging/gap_cycle_*"
   ],
   "reason": "current UPB campaign (R9 / R10): last, best and cited checkpoints, evidence"
  },
  {
   "class": "HISTORICAL",
   "glob": [
    "~/frankenstein-lab/phon/*",
    "~/disk/mix/*",
    "~/fable-upb-staging/regression/*",
    "~/fable-upb-staging/weekend/*",
    "~/fable-upb-staging/checkpoints/*"
   ],
   "reason": "finished campaigns (phoneme TTS mixed / EU / AFR models, UPB before R9): owner decision per family"
  }
 ],
 "thresholds_note": "Owner, 2026-12-12. Free space available to the user per machine. Admission of a job compares the FORECAST free space at the job's peak (current free minus the bytes of everything released and not finished minus the job's own peak) with these lines, not the current free space."
}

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
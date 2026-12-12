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

## Concluding round on the code with those two changes: Neon high GO (both majors CLOSED; five minor, all fail-closed); Codex Luna max NO-GO (both "not closed")

| Luna point | checked | disposition |
|---|---|---|
| the ordinary rename can overwrite a file created at the private name, and the restore can overwrite a file that took the original name | correct | PATCHED: both moves use the kernel's NO-REPLACE rename (`renameat2 RENAME_NOREPLACE`); an existing private name moves nothing; a restore that finds the name taken leaves the file under its private name and records it. Tests |
| the private inode can be replaced between its check and the unlink | correct in principle; POSIX has no compare-and-unlink | NARROWED and made VISIBLE: the inode is opened and compared, unlinked, and its link count checked to be zero; if it is not, the run stops and reports that a wrong file went. The private name contains the process id and the file's hash and exists for microseconds |
| a dependency written AFTER the recomputation and before a later unlink | correct | NOT ENFORCEABLE on these machines (it would need every process that can write a record to honour a lock). What is done: the recomputation runs immediately before the removal loop; queue changes are excluded by the queue locks around every file; hardlinks, open files and edits are re-checked per file; and after the run the records, links and milestones are read again and any REMOVED file they now name is reported with its hash (`named_during_the_run`). Test |

State of the owner's condition ("both independent reviewers must approve"): NOT MET while Codex's verdict stands.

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

## Round 9 (both reviewers on the quiet-machine code): Neon high NO-GO, Codex Luna max NO-GO — same three changes; applied; the framework is PARKED by the owner's decision

| point (both reviewers) | checked | disposition |
|---|---|---|
| links that cannot be followed (dangling, looping, behind an unreadable directory) vanish from the scan | correct | PATCHED: a dangling link is named (`broken_links`: nothing to read); any other is a scan error. Test |
| scan errors could be waived by the accepted omissions hash; skipped directories not shown | correct | PATCHED: `scan_errors` (unreadable records and directories, links not followed) refuse an execution unconditionally, in the manifest and in the recomputation; the skipped directories are printed and are in the dry-run report. Tests |
| (Codex) the omissions identity covers paths, not state: a record written under an accepted skipped directory stays unseen | correct | PATCHED: each skipped directory carries the state of its text records (path, size, modification time, not read) and that state is part of the identity. Test |
| queue lock aliases, lock order, leak on a partial acquisition, retry of permanent errors | correct | PATCHED. Tests |

Status: PATCHED, NOT VERIFIED — no reviewer has seen this code (100 tests pass on the pure-Python side). On
2026-12-12 the owner separated the immediate cleanup from this framework: the framework is finished later, with all
findings kept, and is NOT used for a removal until both reviewers approve it. The cleanup of that day used the
narrow manual procedure in `../manual/` (an explicit list of individual files; no known defect of the framework is
bypassed, because the framework is not used).

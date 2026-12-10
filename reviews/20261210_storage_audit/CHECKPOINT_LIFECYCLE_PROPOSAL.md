# Checkpoint lifecycle — proposal (2026-12-10, for the owner's decision; nothing here is implemented or deleted)

Basis: `STORAGE_AUDIT.md` (read-only audit of both machines, 2026-12-10 20:38–21:08 UTC) and the acquisition trainer's
save code (`upbn/acquire3.py`, checkpoint payload). Numbers marked ESTIMATE are not measured.

## 1. What fills the disks

- `.pt` files: 1597 GiB (machine 1) and 1726 GiB (machine 2); more than 90 % of each home was written in November
  and December. The current campaign tree grew to 733 / 877 GiB in two days.
- One acquisition checkpoint is 4.68 GiB and holds, in ONE file: raw weights, EMA weights, the encoder, the optimizer
  state and the sampler state. ESTIMATE: four parts of about 1.17 GiB (raw, EMA, two optimizer moments); to be
  measured once (step 1 of section 6).
- Until tonight every arm wrote three of them (steps 0, 500, 1000 = 13 GiB), every smoke case 2–9 of them at step
  ≤ 6. Evaluations read only the final weights. So about two thirds of an arm's bytes were recovery points of a
  15-minute run, and half of the remaining file is optimizer state that no evaluation reads.
- The same parent exists three times (W2-FLAT step 8000: two copies on machine 1, one on machine 2, equal by full
  hash); a 338 GiB mirror of the peer's old run tree sits in the protected archive.

The cause is one artifact type doing two jobs. A file that can resume training exactly is kept wherever a file that
can only be evaluated would do.

## 2. Two artifact types

| | Resume checkpoint | Scientific snapshot |
|---|---|---|
| Purpose | continue training bit-identically | evaluate, generate, serve as a PARENT of a new run |
| Content | raw + EMA + encoder + optimizer + sampler / RNG state | raw AND EMA weights + encoder + encoder configuration |
| Size | 4.68 GiB | about 2.3 GiB with both weight sets (ESTIMATE); about 1.2 GiB EMA only |
| Lifetime | short: while the run can still be continued | long: as long as the result is cited |
| Identity | sha256 in its index file | sha256 of the file AND of each weight set, recorded in the index |

Both keep the existing index file (step, sha256, parent path + sha256 + step + weights + mode + arm) and the run's
configuration, telemetry, results, logs and source hashes. A snapshot is derived from a resume checkpoint by a
tool that verifies the source hash, writes the snapshot, and proves equality (tensor-for-tensor) before it records the
derivation; the resume checkpoint's index stays as a tombstone with its sha256 when the payload is later removed.

Raw and EMA are both kept in every scientific snapshot: a child run may fork from either (`--parent-weights`), and
the readouts compare them.

## 3. Retention rules

| Artifact | Keep | Until |
|---|---|---|
| Snapshot of a FINAL step of a scientific arm | always | owner decision |
| Snapshot of a registered MILESTONE (a parent of any run, an incumbent, a step cited in a report or listening pack) | always | owner decision |
| Resume checkpoint, run in progress | rolling: the last ONE (two for runs longer than 2 h), replaced atomically after the new one is verified | the run ends |
| Resume checkpoint, final step of a run that may be CONTINUED (parents, long arms) | one, "frozen" | 14 days after the run's last write, then owner review; never automatic for a registered parent |
| Resume checkpoint, final step of a short arm (≤ 1 h of training) | converted to a snapshot when its evaluation PASSED its readout check | conversion |
| Intermediate checkpoints of a short arm | not written (already the case since tonight: final only, no step 0) | – |
| Smoke / CPU validation payloads | removed by the test itself after a PASSED verdict (already the case for stage smokes); kept after a failure | 7 days after a failure, then manifest + removal |
| Optimizer state alone (phoneme TTS `optim_*.pt`) | only beside the last checkpoint of a run that may be resumed | 14 days idle |
| Evidence: configs, telemetry, results, logs, indexes, manifests, verdicts, source hashes | always | never removed |

Exact resume stays possible exactly where it has a use: a run in progress (power cut, queue recovery: validated
tonight end to end) and frozen parents. It stops being stored for every finished 15-minute arm, which is cheaper to
rerun bit-identically from its parent than to keep (the reruns are verified bit-identical: ledger LO-10, NA-D07).

Nothing above applies to the protected archives, `moved_aside*`, datasets, listening packs or the unique ASR backups.

## 4. Duplicates

- One canonical copy per machine of every parent and dataset, addressed by sha256 (`store/<sha256>.pt`), and
  hardlinks (same filesystem) from run directories. The phoneme TTS trees already do this between `run/` and
  `milestones/` (348 GiB saved). `PEER-W2-FLAT` beside `W2-FLAT` would be one inode instead of two.
- Across machines: a small registry file per machine (sha256, size, canonical path, which machine holds it). A parent
  needed by both machines is held by both ON PURPOSE (each must run without the other); anything else is held once.
- The peer synchronisation copies evidence and results, never checkpoints, unless an entry asks for one by hash.
- Same name and size is not identity (audit: one such pair differs by hash): only a full hash removes a copy.

## 5. Storage-aware scheduling

- Every queue entry declares `expected_bytes` (training: number of checkpoints × size; evaluation: measured sizes).
- A `disk_guard` beside the budget guard in every stage gate: free space − reserve (100 GiB) − bytes of everything
  already released and not finished ≥ bytes of the stage. It refuses the stage, it never deletes.
- Tonight this was a manual calculation made after the fact (ledger OWN-38): the hours were budgeted, the bytes not.
- A weekly read-only report per machine (the audit's commands, low priority): bytes by family and age, growth per
  day, top offenders, candidates per class; thresholds: warning under 400 GiB free, no new stage under 200 GiB.
- Removal is always: manifest first (path, bytes, sha256, reason, references checked), refusal if anything still to
  run or any evidence names the file, then removal, then the manifest marked applied (as done on both machines today).

## 6. Steps, in order, each with its check (none started)

1. Measure one checkpoint's parts (keys and bytes) on a worker CPU, low priority, under the memory guard. Replaces
   the ESTIMATE of section 1.
2. `make_snapshot.py`: resume checkpoint → snapshot, with the equality proof and index update; pure reading of the
   source. Check: evaluation of the snapshot equals the evaluation of the full checkpoint record for record
   (existing `payload_compare` and readout check), and a child run forked from the snapshot is bit-identical to one
   forked from the full checkpoint (CPU, 6 steps, as the revision-equivalence runs).
3. Loader acceptance of snapshots as parents in the evaluation and in the trainer's parent path: a trainer change,
   so a new pinned revision beside the current ones, with independent review and its own evidence. Resume from a
   snapshot is refused by design (no optimizer state).
4. Rolling resume checkpoint in the trainer (same new revision): write new, verify, then remove the previous one.
   Check: the power-cut scenarios of tonight (cut mid-run, twice, before any checkpoint, corrupted file) repeated.
5. `disk_guard` in the stage gates and `expected_bytes` in the entry generators. Check: an isolated queue where the
   guard refuses a stage that does not fit and lets the next one through.
6. Canonical store and registry; hardlink the verified duplicates (no deletion needed for same-filesystem copies).
7. Only then, per family and with a manifest for the owner's GO: convert finished arms of the current campaign to
   snapshots, thin the idle phoneme TTS arms to last + best + frozen (audit ESTIMATE: 365 / 520 GiB).

## 7. Expected effect (ESTIMATE until step 1)

| Per finished short arm | GiB |
|---|---|
| Until tonight (steps 0, 500, 1000) | 13 – 14 |
| Since tonight (final only) | 4.7 |
| Snapshot, raw + EMA | about 2.3 |

A night of 60 arms: about 800 GiB before, 280 GiB now, about 140 GiB with snapshots. Converting the current
campaign's finished arms (547 + 419 GiB, class 3 of the audit) would return roughly half of that, by owner decision.

## 8. Decisions asked of the owner

1. Snapshot content: raw + EMA (proposed) or EMA only.
2. Whether finished short arms lose their exact-resume file after a passed evaluation (proposed: yes, they are
   reproducible from the parent), and the 14-day rule for frozen resume checkpoints.
3. The root-reserved 5 % of each filesystem (191 GiB per machine; 1 % would return about 153 GiB without deleting).
4. The 338 GiB mirror and the smoke payloads inside the protected archive: untouched unless decided otherwise.

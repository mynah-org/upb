# Storage: ranked approval table (2026-12-12, 05:40 UTC; nothing deleted, nothing changed on either machine)

Basis: a metadata-only walk of every weight file of at least 50 MB under the home directories (allocated blocks, each
inode once; `~/storage_audit_20261212/weights.json`, `levers.json` on each machine), the composition of a checkpoint
measured without loading it (`tools/storage/ckpt_parts.py`), and the audits of 2026-12-10 and 2026-12-11
(`reviews/20261210_storage_audit/`, `STORAGE_PROPOSAL.md`). Free at the time: machine 1 **148 GiB**, machine 2
**308 GiB**.

Measured: one acquisition checkpoint of the corrected trainer is 4.68 GiB = optimizer state 2.33 + raw weights 1.18 +
EMA weights 1.17 + encoder 0.003. **Half of every such file is optimizer state that no evaluation reads.**

## Can 750 GiB to 1 TiB be freed per machine without losing a unique scientific artifact?
- **750 GiB: yes on both machines, from the current campaign alone** (operations 1, 2 and 3 below), keeping the
  final raw and EMA weights of every run, every parent in full, and every piece of evidence.
- **1 TiB: yes, with one more decision per machine**: on machine 1 the mirror of machine 2's old run tree (operation
  4, inside the protected archive), on machine 2 the phoneme-TTS families (operations 6 and 7, not reproducible).
- Historical Mixed / phoneme-TTS campaigns are NOT needed for the 750 GiB target; their safely removable part is the
  optimizer files of non-final checkpoints (47 / 101 GiB).

## Ranked operations
GiB are allocated space, machine 1 / machine 2. "Free after" is cumulative in this order.

| # | operation | recovered | free after | affected experiments | checkpoints retained | raw / EMA retained | reproducibility | restore and its verification | risk |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Filesystem root reserve 5 % → 1 % (`tune2fs -m 1`) | 153 / 153 | 301 / 461 | none | all | all | — | `tune2fs -m 5` | none: nothing is deleted; needs sudo, no unmount |
| 2 | Intermediate checkpoints (steps 0 / 250 / 500, smoke steps) of FINISHED short arms of R9 / R10 (runs of at most 1,000 steps, 9-11 December, written before the final-only rule) | 251 / 181 | 552 / 642 | about 100 / 79 acquisition arms (`ACQ-*`, `R10-*`, stage smokes) | the FINAL checkpoint of every arm, every parent, every checkpoint that any record names as a parent or as an evaluated file | both, in the final file | bit-identical rerun from the parent, verified on CPU (ledger LO-10, NA-D07); a GPU-only difference is not excluded (OWN-14) | rerun of the arm (about 15 GPU-min) and comparison with the sha256 kept in the checkpoint's index file (tombstone) | low. Loses recovery points of 15-minute runs that already finished |
| 3 | Optimizer state of the FINAL checkpoint of finished short arms: convert to a snapshot (raw + EMA + encoder + configuration), then remove the resumable file | about 184 / 142 | 736 / 784 | the same arms, plus tonight's (final-only) arms once read | one snapshot per arm; parents and unfinished runs keep the full resumable file | both, tensor for tensor | evaluation and forking unchanged; exact RESUME of a finished arm is lost (rerun from the parent instead) | before removal: every tensor of the snapshot equals the source (hash per tensor), the snapshot's evaluation equals the recorded one record for record; the source's sha256 stays in the index | medium: needs the snapshot tool and the loader to accept snapshots — a trainer / evaluator revision with independent review. NOT available today |
| 4 | Machine 1's mirror of machine 2's pre-R9 run tree (`…/worker-runtime/shared`, 286 files) | 284 / 0 | 1,020 / 784 | none on machine 1: no record names the mirror | the original tree on machine 2 (284 GiB) | as in the original | the mirror is a copy, not a result | copy back from machine 2 and compare sha256 | INSIDE THE PROTECTED EVACUATION ARCHIVE: needs an explicit exception to the standing rule. After it, one copy is left. A full sha256 of all 286 pairs first (4 were hashed so far) |
| 5 | Smoke payloads of 9 December (steps of at most 6) in the evacuation tree and its returned copies | 215 / 86 | 1,235 / 870 | 28 / 13 smoke runs of the R9 validation | their verdicts, logs, configurations, hashes | none (a smoke's weights are not a result) | rerun of the smoke | rerun and comparison with the recorded verdict | INSIDE THE PROTECTED ARCHIVE (machine 1: all; machine 2: 63 of 86): explicit exception needed |
| 6 | Phoneme-TTS families (historical Mixed campaigns): optimizer files that do not belong to a run's LAST checkpoint | 47 / 101 | 1,282 / 971 | `v3_060`, `recipe_eu` / `recipe_africa`, `langemb_exp`, pilots, `g2p_microtrain` | every checkpoint, best, frozen, milestone and exported model | all | none lost: an optimizer file is only useful to resume from ITS checkpoint, and these runs ended weeks ago | none (not reproducible); the list is fixed by a manifest with sha256 | low scientifically; irreversible |
| 7 | Phoneme-TTS families: intermediate checkpoints that are neither last, best, frozen nor a hardlinked milestone | 185 / 171 | 1,467 / 1,142 | the same families | last + best + frozen + milestones + exported models | of the retained ones | NOT reproducible bit for bit | none | medium: these are unique training trajectories; the training record (`docs/phoneme-tts-training.md`) must first be checked for every step it cites |
| 8 | Intermediate checkpoints of R9 / R10 PARENTS and long runs (steps 0-7000 of the 8,000-step parents, `W3R-*`, `W1-DROP`) | 175 / 166 (88 / 83 if only their optimizer state is removed) | — | 7 / 4 parents, 4 / 6 long runs | final checkpoints in full | final: both; intermediates: both if converted to snapshots | rerun of a parent: 1.5-3.5 GPU-hours each | as operation 3 | NOT PROPOSED now: unique trajectory points (dose and learning-curve questions); listed so that the number is known |
| 9 | Pre-R9 campaign trees inside the evacuation archive (`dgx1`, `dgx2`: deltas and inference weights) | 172 / 284 | — | the campaign of 30 November-6 December | — | — | not reproducible | — | NOT PROPOSED: unique historical artifacts, protected |

Not estimated: FLAC for historical WAV trees (audio is 427 / 456 GiB), model caches of other projects, exact
duplicates across the disk (the hash scan must run at a boundary with no model load pending: ledger HW-09).

## What each approval starts
- **1**: one command per machine, then `df`. Nothing else.
- **2**: a manifest per machine (path, allocated bytes, sha256 from the index file, run, final checkpoint kept, the
  records that name the file); every file that any configuration, receipt, queue entry or listening pack names as a
  parent or evaluated checkpoint is EXCLUDED by the dependency check; the manifest is shown before anything is
  removed; removal by the lifecycle tool, which refuses if a named file changed since the manifest.
- **3**: implementation first (snapshot tool, loader acceptance, tests of destructive operations in isolated
  directories, independent review); no byte is removed before that passes.
- **4, 5**: an explicit statement that the named subtrees are exempt from the archive protection.
- **6, 7**: a manifest per family checked against the training record.

## Recommendation
1 now (no deletion). 2 on machine 1 today — it alone takes machine 1 from 148 to about 550 GiB and removes the
bottleneck for the next campaign. 3 as the permanent rule once its tooling is reviewed. 4 if 1 TiB on machine 1 is
wanted. 6 on machine 2 if 1 TiB is wanted there. 7, 8, 9 not recommended.

## Trial of operation 3 on one real checkpoint (machine 2, isolated directory, source untouched; 05:37 UTC)
`tools/storage/make_snapshot.py` on the final checkpoint of a finished arm of last night (`R10-REL1-XZ`, step 1000):
5.02 GB → **2.52 GB** (50.2 %), 16 s on the CPU at idle priority, 8.7 GB peak memory. Proof: 279 raw, 302 EMA and 36
encoder tensors equal by digest, every other field equal, the snapshot names the source's sha256 (which equals the
sha256 in the arm's index file). The snapshot holds no optimizer state (measured from its archive). Its tests (4, on
a synthetic checkpoint: kept tensor for tensor, seven kinds of wrong snapshot detected, refusals write nothing) pass
on a worker. NOT done yet, and required before any source is removed: the evaluator and the trainer's parent path
must accept a snapshot's identity (their contract compares the file hash with the index), an evaluation of the
snapshot must equal the recorded one record for record, and the change needs its independent review.

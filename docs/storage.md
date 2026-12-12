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
(The owner's working target since 2026-12-12 is higher than the policy file's guard thresholds: keep at least
1 TiB free, 1.5 TiB preferred, so that a family of arms never meets the guard. `STATE.md` reports against that
target; the launchers refuse by the thresholds below.)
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

## Historical model families: the retention manifest (`tools/storage/family_manifest.py`)
One decision per weight file of a finished family, written to a manifest that the owner approves group by group.
- KEEP: the last checkpoint of each run, best, exported models, every inode with a second name (frozen models,
  milestones, candidates), every file that a record OUTSIDE its run names (a child's copy or resume step, a script, an
  evaluation), every documented milestone (`config/storage_milestones.json`: published checkpoints and lineage
  boundaries of a training record), and every weight file whose name no rule knows.
- Offered for removal, in separate classes: optimizer files of intermediate steps, the optimizer file of the last
  step (resume only), intermediate checkpoints.
- Never offered by this tool: anything under a protected glob of the policy, anything a live queue entry names.
- A manifest is CHECKED AGAINST THE FAMILY'S TRAINING RECORD before it is shown: the first draft of 2026-12-12 offered
  the training checkpoint of a published model (its run continued 500 steps past it). Reproducing inference and
  evaluation needs the weights that were evaluated or published, not every step; exact training resumption needs
  the optimizer state and is kept only where continuing is plausible.

## Verifying a copy (another machine, an external disk)
A copy is verified when EVERY file of the source is present with the same size and the same sha256 — not by names,
sizes or a sample.
1. On the machine that holds the source: `lifecycle.py manifest SOURCE_DIR source.manifest.json` (reads without
   filling the page cache; run at idle priority: `nice -n 19 ionice -c3`).
2. Where the copy is mounted (the external disk on a workstation): the same command on the copy's directory. The tool
   is standard-library Python; no data leaves the disk.
3. `lifecycle.py compare source.manifest.json copy.manifest.json report.json`: exit 0 and `status COMPLETE` only if no
   file is missing or different; the report lists both.
4. The two manifests and the report are kept with the provenance records. Only then does the copy count as one of the
   independent verified copies. Protected provenance evidence keeps at least TWO verified copies; a source is never
   removed on the strength of an unverified copy, and never when it would leave fewer than two.
Measured on 2026-12-12: the copy on machine 1 of machine 2's pre-R9 run tree is NOT a verified copy — 188,682 of
188,695 files are equal (330 GiB), 13 generated audio files of equal size differ in content, and machine 1 holds 9
temporary files that machine 2 does not.

## Default for new experiments (to be implemented in the next trainer revision; not active yet)
- During a run: ONE rolling resumable checkpoint (raw + EMA + optimizer), replaced after the new one is verified.
- At the end of a run: a snapshot (raw + EMA + encoder, `tools/storage/make_snapshot.py`) of the final step and of
  each declared milestone; the resumable file is kept only for parents and for runs declared as to be continued.
- A snapshot NEVER takes over the identity of its source: the index records the source's sha256, the snapshot's
  sha256, the per-group tensor digests and the relation ("derived from, optimizer dropped, verified equal").
- At completion every artifact of the run gets a retention class with a period; unknown artifacts stay protected.
- Removal runs as a dry run that writes a manifest; classes the owner has approved once are then pruned without a
  daily question; everything else waits for a decision.

## Executing an approved family manifest (rules added 2026-12-12, after the eighth review round)
- Only on a quiet machine: `prune-manifest … --execute` takes the queue locks, holds them to the end and refuses if
  any entry is RUNNING. Prune a machine when its lane is empty; do not work on it from another session meanwhile.
- The authorisation carries, besides the manifest's sha256 and the dry run's `expected_*` values,
  `accepted_omissions_sha256`: the manifest's `omissions_sha256`, the identity of everything the reference scan did
  not read (`skipped_directories`, unreadable records and directories, links that could not be walked). Read those
  lists before accepting them.
- `optimizer_last` is a reason of its own: it is removed only when the authorisation names it.

## Artifact classes (owner's direction of 2026-12-12)
Retention follows three classes, defined in `GENEALOGY_AND_RELEASE_ROADMAP.md`: STABLE_RELEASE (inference weights;
one local copy once the published revision is verified by hash), RESEARCH_ANCHOR (full resumable checkpoint, until
superseded), EXPERIMENTAL (final checkpoint during its campaign; after the campaign's consolidation an evaluation
snapshot only where a named comparison needs it, otherwise evidence only). Legacy generations (EU14, AFR7, Mixed21 /
Mixed23, earlier pilots) are not resumed: their final checkpoints are not kept by default. Evidence is kept for every
class. Cleanups are done with the manual allowlist procedure of `reviews/20261212_storage/manual/` (individual
files, per-file checks, hashes in a removal manifest, idle machine) until the automated lifecycle tool is approved.

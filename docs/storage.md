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

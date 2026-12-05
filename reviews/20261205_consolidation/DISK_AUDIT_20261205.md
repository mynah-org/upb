# DGX disk audit — 2026-12-05

Read-only audit. No files, checkpoints, datasets, caches, worktrees or historical evidence were deleted.

| host | filesystem | used | free | use |
|---|---:|---:|---:|---:|
| DGX1 `spark-950f` | 3.7 TB | 3.0 TB | 589 GB | 84% |
| DGX2 `edgexpert-944a` | 3.7 TB | 3.3 TB | 216 GB | 94% |

## Candidates for a separately approved cleanup

### DGX2

- `/home/gabriele/frankenstein-lab/trash-f2c042`, `trash-f2c043`, `trash-f2c044`, `trash-f2c046`, `trash-f2c048`, `trash-f2c051`, `trash-f2c052`, `trash-f2c053`, `trash-f2c054`, `trash-f2c056`, plus `moved_aside`: `422100955136` bytes in total. These are already named as trash/moved-aside, but their contents are historical experiment material; delete only after a reference/retention decision.
- `/home/gabriele/tyger-lab/cache/hf`: `198842449920` bytes; `/home/gabriele/tyger-lab` totals `235404697600` bytes. This is the strongest cache candidate, but it contains model caches for the Tyger/Pocket work and must be checked against active jobs before pruning.
- `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime`: `282142744576` bytes and DGX2 completed run directories: about `279667269632` bytes. These are evidence-bearing artifacts, not safe to remove wholesale; prune only by verified queue status and retention policy.
- `/home/gabriele/mynah-s2s`: `373476302848` bytes, including `hf-cache` `130168442880` and `hf-v3` `93702606848`. The caches contain overlapping large model families; deduplicate only after checking active environment paths and HF locks.
- `/home/gabriele/fable-upb-staging`: `199635865600` bytes, including `regression/g2p_microtrain` `68276899840`. The G2P source and overnight artifacts are still referenced by the final compatibility evidence and remain retained.

### DGX1

- `/home/gabriele/frankenstein-lab`: `1078006865920` bytes; `phon` is `835742826496` bytes. There are many dated `code-*` snapshots and checkpoints, but no top-level `trash-*` set was found. Do not remove by age alone.
- `/home/gabriele/mynah-s2s`: `498252156928` bytes, including `hf-cache` `363769655296` bytes. This is the main cache-deduplication target.
- `/home/gabriele/upb-remote-evacuation-20261129`: `466021097472` bytes, including worker runtime and peer artifacts. Treat as evidence until queue/artifact retention is reconciled.
- Pocket-specific material is comparatively small outside the shared caches: `mynah-s2s-ml-m4/pocket-20261116` is about 1.93 GB, `upb-pocket-tts` about 4.3 MB, and `tyger-lab` about 7 MB.

## Current conclusion

The first safe recovery should be a manifest-aware cache deduplication pass and an explicit review of DGX2's already-marked trash set. It is not safe to delete all old checkpoints, all worker runs, or all Pocket/HF caches as a single operation. The final source archives and the STIT source stage must remain until the final release baseline is approved.

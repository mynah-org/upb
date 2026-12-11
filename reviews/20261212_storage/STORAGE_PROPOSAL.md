# Storage: inventory of 2026-12-11/12, classification and the approval list (nothing was deleted)

Method: `tools/storage/lifecycle.py` (`docs/storage.md`) on both machines at idle priority: every file of at least
50 MB under the home directory (allocated blocks, each inode once), references from the queue files, classification
by `config/storage_policy.json`. Builds on the audit of 2026-12-10 (`reviews/20261210_storage_audit/`), whose
per-run inventory and hashed duplicates still hold. Free space at 22:00 UTC: machine 1 195 GiB, machine 2 402 GiB —
both under the 350 GiB warning line of the policy, machine 1 near the 150 GiB critical line.

## Allocated GiB by retention class (files >= 50 MB)

| class | machine 1 | machine 2 | of which `.pt` (m1 / m2) |
|---|---|---|---|
| ACTIVE (named by an unfinished queue entry) | 66 | 293 | 64 / 293 |
| RECENT (current campaign) | 741 | 312 | 741 / 312 |
| HISTORICAL (finished campaigns) | 689 | 876 | 521 / 650 |
| PROTECTED (evacuation archive, parents, moved-aside, datasets, failed attempts) | 906 | 657 | 440 / 275 |
| UNKNOWN (no rule: model caches, other projects) | 342 | 386 | 23 / 48 |
| REBUILDABLE | 0.2 | 0.2 | — |

**What the tool may remove without a decision is 0.2 GiB per machine.** There is no cache to clean that matters:
the disks are full of checkpoints, and every lever below is a scientific or ownership decision.

## Largest families

| machine | family | GiB | class |
|---|---|---|---|
| 1 | `fable-upb-staging/regression/upb_native_r9` (R9 / R10 runs) | 727 + 92 protected parents + 64 active | RECENT |
| 1 | `upb-remote-evacuation-20261129/worker-runtime/shared` (mirror of machine 2's old run tree) | 291 | PROTECTED |
| 1 | `…/worker-runtime/dgx1r9t` (smoke payloads of 9 Dec) | 215 | PROTECTED |
| 1 | `…/worker-runtime/dgx1` (campaign before R9) | 172 | PROTECTED |
| 1 | `frankenstein-lab/phon/v3_060`, `recipe_eu`, `langemb_exp`, pilots | 249, 165, 44, about 115 | HISTORICAL |
| 1 | model caches (`mynah-s2s/hf-v3`, `hf-cache`, `.cache`) | about 170 | UNKNOWN |
| 2 | `fable-upb-staging/regression/upb_native_r9` | 312 + 102 protected + 293 active | RECENT |
| 2 | `…/worker-runtime/dgx2` (campaign before R9), `dgx2r9t` (smokes) | 283, 63 | PROTECTED |
| 2 | `frankenstein-lab/phon/v3_060`, `recipe_africa`, `langemb_exp`, `pilot_xhsn` | 211, 148, 142, 100 | HISTORICAL |
| 2 | `fable-upb-staging/regression/g2p_microtrain` | 110 | HISTORICAL |
| 2 | model caches | about 150 | UNKNOWN |

## Approval list (each line needs the owner's GO; the tool proposes none of them by itself)

| # | what | estimate | what stays | reversible |
|---|---|---|---|---|
| 1 | Finished short arms of R9 / R10 (acquisition runs of 1,000 steps that have their readouts): replace the full resumable state by nothing but its index (sha256 tombstone), keeping configuration, telemetry, results, evidence. They are reproducible bit for bit from their parent (ledger LO-10) | up to about 500 GiB on machine 1, 200 on machine 2 (to be listed run by run with hashes before any removal) | parents, every arm cited in a report or a listening pack, the three seeds of the held-out result, all evidence | by rerun (about 15 GPU-min per arm) |
| 2 | Phoneme TTS families: keep last + best + frozen milestones, remove intermediate full states and optimiser files | 365 GiB (m1), 520 GiB (m2), the audit's estimate | released and incumbent models, milestones, evidence | no |
| 3 | The 291 GiB mirror on machine 1 of machine 2's old run tree (same relative paths and sizes for 226 files; 4 sampled files equal by full hash; no record names it) | 291 GiB | the original on machine 2 | yes while machine 2's copy exists; a full hash of every pair first |
| 4 | Smoke payloads of 9 December inside the evacuation tree (steps <= 6) | 215 GiB (m1), 63 + 176 GiB (m2) | their verdicts and logs | by rerun |
| 5 | The filesystem's 5 % root reserve → 1 % | about 150 GiB per machine, nothing deleted | — | yes |
| 6 | Model caches of other projects | not estimated: some are in use by the lab environment | — | by download |

Order proposed: 5 (no deletion), then 1 for machine 1 only (it is the tight one), then 3 after full hashing.
Before any of them: a per-run manifest (path, allocated size, sha256, parent, readouts that name it), the dependency
check of the tool, and an archive of the evidence that is verified member by member.

## Not done, and why
- **Exact duplicates across the whole disk**: the hash scan was stopped after it filled the page cache and a queue
  entry failed (ledger HW-09). The hasher now reads without keeping pages; the scan is to be rerun at a boundary
  where no GPU entry is about to load a model. The duplicates of 2026-12-10 (parents held twice, the mirror) stand.
- **Compression**: checkpoints are float tensors (the 2026-12-10 audit found apparent and allocated sizes equal);
  zstd on them is not expected to pay, and was not benchmarked tonight. Text evidence is small. FLAC for historical
  WAV trees is worth a benchmark on `disk/mix` (124 / 100 GiB) and `disk/ft-audio` (31 / 92 GiB): not done.
- **Checkpoint growth at the source**: the proposal of 2026-12-10 (a light snapshot type beside the resumable
  state) is unchanged and unimplemented; it needs a new trainer revision and its review.

## Forecast for the rest of the night (machine 1, the tight one)
Second hybrid parent 25 GiB, four acquisition arms 20 GiB, two relational parents fetched for their panels 10 GiB,
panel audio and dumps about 5 GiB: about 60 GiB on 195 free → about 135 GiB at the end, UNDER the 150 GiB critical
line of the new policy although above the campaign's 100 GiB reserve. The parent wrapper refuses to start below
need + 100 GiB. Item 5 or item 1 is needed before the next night's training on machine 1.

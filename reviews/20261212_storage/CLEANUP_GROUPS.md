# Storage: cleanup groups by model family (2026-12-12, 06:50 UTC; nothing removed)

Target set by the owner: at least 1 TiB free per machine, 1.5 TiB where safely feasible. Free now: machine 1
**143 GiB** (under the policy's critical line), machine 2 **296 GiB**.

Method: `tools/storage/family_manifest.py` on every historical family and on the current campaign tree of both
machines (metadata and small text records only; idle priority), then the policy's protected globs and the live queue
entries (`groups.py`). The exact manifest of every group — one line per file: class, allocated GiB, path, last step
of its run — is in `groups/machine1/` and `groups/machine2/` (`group_<FAMILY>.tsv`, totals in `groups.json`).

What every group KEEPS, without exception: the last checkpoint of each run, best, exported models, every inode with a
second name (frozen models, milestones, candidates), every file that a record outside its run names (a child's copy
or resume step, a script, an evaluation), the documented milestones (`config/storage_milestones.json`: published
EU14 = s9@15000, published AFR7 = a6@11000, every lineage boundary of the training record), every weight file of an
unknown kind, all configurations, logs, results, manifests and genealogy. No live queue entry names any proposed
file (checked: 0 on both machines). Nothing under a protected path is in groups A-D.

## Groups proposed for approval (not protected; ranked by size)

| group | machine | recoverable GiB | removed | retained | published / archive status | scientific and recovery implications |
|---|---|---|---|---|---|---|
| **A. R9 / R10 intermediates** (`R9R10-runs`, `…relocated_from_dgx2`) | 1 | **317** (104 files, 54 runs) | checkpoints of steps before the last of finished runs of 9-11 December (steps 0 / 250 / 500 of acquisition arms, smoke steps, steps of long runs) | the final checkpoint of every run in full (raw + EMA + optimizer); every parent (protected by policy: 52 GiB of parent intermediates are NOT in this group); every checkpoint named by a child or an evaluation | not published; no archive copy | arms rerun bit-identically from their parent on CPU (ledger LO-10, NA-D07); intermediates of the long runs (W1-DROP, W3R-*) are not reproducible without a rerun of 0.5-2 GPU-hours — listed in the manifest for a line-by-line look |
| A | 2 | **222** (72 files, 35 runs) | same | same (47 GiB of parent intermediates not in the group) | same | same |
| **B. Mixed21 / Mixed23 line** (`PHON-v3_060`) | 1 | **96** | 44.7 optimizer files of intermediate steps, 2.4 optimizer of last steps, 49.5 intermediate checkpoints | 154 GiB: 40 hardlinked milestone / candidate files (B2@10000, R2@13000 incumbent, with their optimizers), last, best, referenced | incumbent R2@13000 and candidates archived read-only under `candidates_20261126/` (hardlinks: kept); nothing published from this line | intermediate steps that the training record's tables cite are the hardlinked milestones (kept); other steps are not reproducible |
| B | 2 | **85** | 37.7 optimizer intermediate, 47.1 intermediate | 121 GiB | same | same |
| **C. EU14 line** (`PHON-recipe_eu`) | 1 | **66** | 47.1 intermediate checkpoints, 18.8 optimizer files of last steps | 96 GiB: all 8 lineage boundaries on this machine (s4@7000 … s9@15000 = PUBLISHED EU14, with its optimizer), euB@1000, best, last | published on Hugging Face; frozen exports under `phon/frozen/` (kept) | the published model and its whole verified lineage stay loadable; exact resumption stays possible from s9@15000 only |
| **D. AFR7 line** (`PHON-recipe_africa`) | 2 | **54** | 33.0 intermediate, 21.2 optimizer of last steps | 93 GiB: 6 lineage boundaries (a1@5500 … a6@11000 = PUBLISHED AFR7, with its optimizer), best, last | published; frozen export kept | as C |
| **E. Language-embedding experiments** (`PHON-langemb_exp`) | 2 | **68** | 25.9 intermediate, 16.5 + 25.9 optimizer | 88 GiB (last, best, referenced, hardlinked) | not published | exact resumption of these arms is lost; weights of every arm's end stay |
| E | 1 | **19** | 7.1 intermediate, 11.8 optimizer | 25 GiB | same | same |
| **F. Pilots of 20 November** (`pilot_4l_008`, `pilot_ites_007`, `pilot_it_004`, `pilot_itv_006`, `smoke_it_003`) | 1 | **68** | 56.6 intermediate, 12 optimizer | last + best + referenced of each (38 GiB) | not published; superseded by the EU14 line | none identified: early pilots |
| **G. G2P micro-training** (`g2p_microtrain`) | 2 | **42** | 23.6 intermediate, 18.8 optimizer | 62 GiB (hardlinked, best, referenced) | not published | exact resumption lost |
| **H. Xhosa / Shona pilot, diagnostics** (`pilot_xhsn`, `diag_t123`) | 2 | **19** | optimizer files only | 90 GiB | not published | none for inference or evaluation |
| **I. First UPB-native smokes** (`regression/upb_native`) | 1 | **5** | intermediate | last, exports | — | — |
| **Total A-I** | 1 / 2 | **571 / 490** | | | | |

By kind, machine 1 / machine 2: optimizer files 90 / 139 GiB; historical intermediate checkpoints 165 / 131 GiB;
intermediates of the current campaign 317 / 222 GiB.

## Path to the target

| step | machine 1 free | machine 2 free | needs |
|---|---|---|---|
| now | 143 | 296 | — |
| groups A-I | 714 | 786 | approval per group |
| + root reserve 5 % → 1 % | 867 | 939 | approval (no deletion; sudo) |
| + snapshots instead of full final checkpoints of finished short arms (optimizer dropped, raw + EMA kept) | about 1,050 | about 1,080 | the snapshot route validated (tensor identity done; evaluator compatibility, provenance identity and inference parity NOT yet) |
| + smoke payloads of 9 December inside the evacuation tree (steps of at most 6) | about 1,265 | about 1,165 | explicit exception: protected archive |
| + machine 1's copy of machine 2's pre-R9 run tree | about 1,550 | — | explicit exception AND the 13 differing files resolved first (below) |

1 TiB per machine is reachable without touching a protected archive. 1.5 TiB on machine 1 needs the two archive items.
For 1.5 TiB on machine 2 the remaining mass is elsewhere (below).

## Provenance archives and backup copies on the machines

| what | machine | GiB | status |
|---|---|---|---|
| `upb-remote-evacuation-20261129/worker-runtime/dgx2` — pre-R9 campaign of machine 2 (30 Nov-6 Dec): 221 GiB of delta / inference weights of unknown retention value, checkpoints, generated audio | 2 | 330 | UNIQUE protected evidence (original) |
| `…/worker-runtime/shared/peer-runtime` — copy of the above on machine 1 | 1 | 338 | **NOT a verified copy**: full sha256 of both trees today — 188,682 of 188,695 files equal (330 GiB); 13 generated WAV files of equal size differ in content; machine 1 has 9 extra temporary files (8 GiB). Which side is intact is not known (`groups/machine1/compare_*.json`) |
| `…/worker-runtime/dgx1`, `dgx1b` — pre-R9 campaign of machine 1 | 1 | 240 | UNIQUE protected evidence; no second copy on the machines |
| `…/worker-runtime/dgx1r9t`, `dgx2r9t` — smoke payloads of the R9 validation, 9 Dec | 1 / 2 | 215 / 63 | historical experiment data; verdicts and logs are the evidence, the weights are rebuildable by rerun |
| `smokes_20261209_returned` | 2 | 23 | returned copies of smoke parents (unknown kind: kept) |
| failed and superseded stagings of 11 December, `preserved_tmp_evidence_20261210`, `moved_aside` trees, `mynah-s2s-ml-archive` | 1 / 2 | about 25 / 85 | protected evidence, small |
| on the external disk | — | — | NOT KNOWN to this audit: no manifest of the external disk was available. Until `lifecycle.py compare` passes against it, it authorises nothing (procedure: `docs/storage.md`, "Verifying a copy") |

## Not yet audited (where the rest of the space is)
Generated and dataset audio (427 / 456 GiB, 1.8 M files per machine: `disk/mix`, `disk/ft-audio`, the data
directories of the phoneme recipes, evaluation audio of old runs), model caches of other projects (about 170 / 150
GiB), the delta weights of the pre-R9 trees. These need a content-level inventory (duplicate datasets across
families, evaluation audio that a rerun regenerates) and are the route to 1.5 TiB on machine 2.

## A defect of the first manifest, recorded
The first draft offered `recipe_africa/a6/run/checkpoint_00011000.pt` — the training checkpoint of the PUBLISHED
AFR7 model — as an intermediate: that run continued to step 11500. Found by reading the manifest against the lineage
of the training record before showing it; documented milestones are now an explicit keep list with a test. Each
family's manifest must be read against its training record before approval; A, C and D were; B relies on the
hardlinked milestones; E-H have no training record beyond their logs.

## How an approved group is removed
The lifecycle tool's prune step on the group's manifest: it refuses a file that changed since the manifest, a file a
live queue entry or a new record names, a protected path; it writes what it removed, with sizes, and the sha256 of
every file that has an index. Destructive-operation tests run in isolated directories; the prune step and this
manifest tool still need their independent review before the first real removal.

## Operation 6 (held): the 13 differing audio files, explained (2026-12-12 07:50 UTC)
Both variants of each file were put side by side (machine 2's 13 files copied to
`~/storage_audit_20261212/variants_m2/` on machine 1; nothing overwritten). In ALL 13 the two files have the same
size and modification time and differ in exactly 5 bytes, at the same offsets: bytes 4-6 and 40-41 of the file — the
two length fields of the WAV header (RIFF chunk size, data chunk size). On machine 1 those fields are ZERO; on
machine 2 they hold the lengths. Every audio sample is identical.
Reading: the copy to machine 1 took these 13 files while their writer had not yet gone back to fill in the header
(a streaming WAV writer finalises the lengths at close). **Machine 2 holds the complete files; machine 1's copies are
the same audio with an unfinalised header.** No evidence is lost on either side; the copy on machine 1 is a faithful
copy of everything except those 65 header bytes, plus 9 temporary files that machine 2 never had.
Still held, as decided: the copy is not removed. For it to count as a verified second copy the 13 headers would have
to be taken from machine 2 (a change inside the protected archive: not done without a decision), or the external
disk verified against machine 2's manifest (`docs/storage.md`, "Verifying a copy").

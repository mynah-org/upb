# Storage operation 7: audio, datasets and caches — content-level inventory (2026-12-12, 08:30 UTC; nothing removed, nothing converted)

Source: `~/storage_audit_20261212/audio_cache_inventory.json` on each machine (metadata walk of every directory that
holds audio, classes by tree and file pattern; duplicate candidates = directories with the same file names and sizes,
NOT yet confirmed by content hash). GiB are allocated space, machine 1 / machine 2. The classes are candidates: a
class is an inventory label, not a permission.

## Audio by class

| class | machine 1 | machine 2 | largest trees | status |
|---|---|---|---|---|
| original source recordings (candidate) | 170.6 | 214.4 | `disk/mix/*` (42 + 29 + 22 on machine 1; 49 + 28 on machine 2), `disk/ft-audio/*` (13 / 75) | PROTECTED: unique sources until a second verified copy is known |
| generated evaluation audio | 121.7 | 80.6 | the pre-R9 trees inside the evacuation archive (42 + 37 + 8 / 42), the current campaign tree (24.5 / 27.0) | inside the archive: protected. In the campaign tree: regenerable from the kept checkpoints, but it is the audio the findings were read from — operation 3 decides, after the campaign |
| unique processed training datasets (candidate) | 64.3 | 75.1 | `phon/recipe_africa` (22), `phon/recipe_eu` (21) | PROTECTED |
| unclassified | 66.7 | 77.4 | `itsnap/dev/shm` (26.8 on each: a snapshot of a memory file system of 30 October), `phon/v3_060` (17 / 15) | PROTECTED until classified; `itsnap` needs the owner's word on what it is |
| model download cache (audio inside) | 15.6 | 22.8 | `phon/fleurs_cache` | re-downloadable |
| historical listening packs | 2.2 | 0.3 | | keep |

WAV files are **422.5 / 448.3 GiB** of the audio.

## Caches

| class | machine 1 | machine 2 | largest |
|---|---|---|---|
| model download caches | 270.3 | 239.4 | `mynah-s2s/hf-v3/hub` (61 / 54), `mynah-s2s/hf-cache` (22 + single models of 11-17 each / 51), `.cache/huggingface` (23), `phon/fleurs_cache` (21), `phon/hf` (13 / 17), setup-test caches on machine 2 (13 + 12.5) |
| build / package caches | 54.0 | 65.6 | virtual environments |

Most of these belong to OTHER projects on the machines (voice engine, benchmarks). They are re-downloadable, but a
cache is removed only model by model, after checking that no pinned revision or environment still resolves into it
(a deleted cache directory that a virtual environment links to has broken an environment before).

## Duplicate candidates
Small: **2.7 / 23.3 GiB** in the 60 largest groups. Machine 2: `fv21dry/` (a dry-run copy of 2 November of parts of
`disk/`: 5.4 + 4.4 + more) and three copies of FLEURS test sets. Machine 1: FLEURS in two caches, repeated
evaluation WAVs. Duplication is not where the space is.

## What this means for the 1.5 TiB target
1. **Lossless FLAC for WAV trees is the only large audio lever**: 422 / 448 GiB of WAV; at a typical 45-55 % for
   speech that is about 190-240 GiB per machine. Conditions before any conversion (owner's rule): decoded PCM identity
   per file (sample-exact, same rate / channels / subtype), the loader of every consumer accepts the new file
   (manifests name `.wav` paths: either the manifests are regenerated with provenance or the loader maps), originals
   removed only after the verification manifest passes. A trial on one generated-audio tree outside the archive is the
   next step; source recordings inside manifests that training jobs read come last.
2. **Model caches of other projects**: up to about 150 GiB per machine is re-downloadable, per model, with the
   environment check above. Needs the owner's list of what the other projects still use.
3. **`itsnap/dev/shm`** (26.8 GiB each) and **`fv21dry`** (machine 2): obsolete-staging candidates; unknown until the
   owner classifies them.
4. Unique sources and processed datasets (235 / 290 GiB): not touched.

Not done here, stated: content hashes for the duplicate candidates (the scan runs at a boundary with no model load
pending: ledger HW-09), the FLAC trial, the per-model dependency check of the caches.

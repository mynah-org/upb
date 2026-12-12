# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 about 10:40 UTC. Campaign lanes EMPTY; standalone queue idle after its validation.

## Repository
- This repository is the canonical home of UPB from 2026-12-11, public at https://github.com/mynah-org/upb. Generated
  audio, small checkpoints, snapshot archives and one local log were left out of the published history, so commit
  ids from the first affected commit on DIFFER from the ids cited in older records (e.g. original `4a88d03` is
  `dae5a12` here): resolve them with `docs/provenance/COMMIT_MAP_20261211.tsv`.
- The former nested checkout (`mynah-s2s/research/upb`, frozen at original commit `4a88d03`) is an archive: never
  edit or commit there; read historical `research/upb/...` paths from this repository's root.
- The lab machines still run from their own deployed trees (pinned by hash). Both also hold a read-only clone of
  this repository at `~/upb` (made 2026-12-11; the full suite, tensor tests included, passes there on CPU: 510
  passed). Nothing runs from `~/upb` yet (`docs/coordinator.md`, migration stages).

## Running (verified 2026-12-12 09:50 UTC; re-verify before acting)
- Nothing. Both campaign lanes are empty; every released entry of the night chain passed or is recorded.
- Budget: **68.66 of 80 GPU-hours used** (budget guard on worker 1 with a fresh peer snapshot, 2026-12-12 10:13 UTC);
  11.3 remain. The standalone validation (own queue, about 0.5 h) is not counted by the guard.

## Done on 2026-12-11 night and 2026-12-12 (details: `reviews/20261211_evening/NIGHT_READOUT.md`, sections 8-23)
1. Causal table: the pharyngeal feature is necessary and sufficient for the held-out zˤ mark; strength response is a
   threshold; above the trained strength the base consonant degrades (marking / identity trade-off).
2. Held-out {zˤ, sˤ} REPLICATED on three acquisition seeds by the pre-written rule (section 22); second hybrid parent
   confirms held-out zˤ (0.78); relational parents: verdict INCONCLUSIVE (maps disagree; sections 19-21).
3. Held-out q (core lane) is NOT composed: 0.05 against 0.78 when seen (section 23) — failed prediction, recorded.
4. Stopping: no completion rule passes the controls; no head refit released.
5. Storage (measured free space, machine 1 / machine 2): 118.6 / 290.1 GiB at the start of the day → 776.7 /
   848.9 GiB before the legacy finals (now 986.5 / 1,130.9: see below). Root reserve 5 % → 1 % (+152.6 each); manual allowlist cleanups: historical intermediates and
   optimizers, smoke payloads, unreferenced campaign intermediates, rebuildable install-test caches and verified
   staging copies (`reviews/20261212_storage/operations/`). The automated pruning tool is PARKED (round-9 fixes
   applied, not verified; not used).
6. Strategy recorded: artifact classes, genealogy, release gates, legacy retention proposal
   (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`).

## Standalone execution (validated 2026-12-12; `docs/STANDALONE.md`)
New work is launched from `~/upb` on a worker: own environment (`~/upb-env`), own foundation directory, configured
paths, the standalone queue (`~/upb-runtime/queues/standalone.json`). Validation passed as queue entries on both
machines (tests, GPU smoke with stop and resume, audio parity with the previous path 12 / 12 byte-identical,
snapshot generation 4 / 4 byte-identical, cleanup). The campaign lanes are empty; their tree is the record.

## Storage (measured 2026-12-12 10:35 UTC)
Free: machine 1 **986.5 GiB**, machine 2 **1,130.9 GiB** (118.6 / 290.1 at the start of the day). Evidence of every
removal: `reviews/20261212_storage/operations/`. Legacy final checkpoints were retired with the owner's approval; the
published finals, the Mixed references and every exported model are kept.

## Not yet done (in order)
1. Regenerated report (PDF) with sections 17-23; base-consonant decoding of the flat-XJ, relational and seed arms.
   (The day listening pack is built: `docs/STANDALONE.md`, last section.)
2. Standalone gaps: a full-length acquisition and the probe scoring stage from the checkout; budget guard and ledger
   gate inside standalone experiment entries; power-cut recovery of the standalone lane; guard counting the standalone
   queue.
3. Agents: owner's Codex login on worker 1; Antigravity installer on the workers (owner); coordinator read-only run.
4. Snapshot route as the default for finished arms; native FLAC for new generated audio and conversion of existing
   generated audio outside the archive (`reviews/20261212_storage/FLAC_PILOT.md`); the automated lifecycle tool
   (parked, PATCHED not verified).
5. Consolidation design (roadmap section 9): retention diagnostic first; evidence, design and cost to the owner
   before any larger run. No large campaign before that.

## Blockers and owner decisions
- Confirm W2-HYBRID as the research anchor (candidate; `docs/MODEL_REGISTRY.md`).
- Budget: 11.3 GPU-hours remain of 80; any consolidation campaign needs a new authorisation.
- `~/itsnap` (27 GiB per machine): kept; retire only by the owner's word.
- Interactive: `codex login --device-auth` on worker 1; `bash ~/agent-cli/antigravity/install.sh` and sign-in on the
  workers.

## Ledger
379 findings (rebuilt 2026-12-12; the workers still hold an older ledger): see `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`; where each open one can be resolved:
`reviews/20261211_afternoon/LEDGER_TRIAGE.md`.

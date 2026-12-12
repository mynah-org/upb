# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 about 10:00 UTC. Both lanes EMPTY; nothing queued.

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
5. Storage (measured free space, machine 1 / machine 2): 118.6 / 290.1 GiB at the start of the day → **776.7 /
   848.9 GiB**. Root reserve 5 % → 1 % (+152.6 each); manual allowlist cleanups: historical intermediates and
   optimizers, smoke payloads, unreferenced campaign intermediates, rebuildable install-test caches and verified
   staging copies (`reviews/20261212_storage/operations/`). The automated pruning tool is PARKED (round-9 fixes
   applied, not verified; not used).
6. Strategy recorded: artifact classes, genealogy, release gates, legacy retention proposal
   (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`).

## Not yet done (in order)
1. Owner decision on the legacy retention proposal (roadmap section 7: retiring legacy FINAL checkpoints; about
   380 / 520 GiB) — the route to 1 TiB and beyond on both machines.
2. Base-consonant decoding of the flat-XJ, relational and seed arms; listening pack with the night's successes and
   failures; regenerated report; FINDINGS / PLAN / EXPERIMENTS / ledger updated with sections 21-23.
3. Snapshot route (evaluator and trainer accept a snapshot's identity without replacing the original hash; parity),
   native FLAC for new generated audio, conversion of existing generated audio outside the archive
   (`reviews/20261212_storage/FLAC_PILOT.md`).
4. Consolidation design (roadmap section 9): diagnostics first; evidence, design and cost to the owner before any
   larger run.
5. Standalone transition: pinned versioned STIT on both workers (existing copies preserved first), trainer
   migration, coordinator; agent CLIs on the workers.

## Blockers and owner decisions
- Legacy retention proposal (above).
- `~/itsnap` (27 GiB per machine): the only copy on each machine of an Italian training mix of 30 October, part of
  it not rebuildable from public sources: kept; retire only by the owner's word.
- Budget beyond 80 GPU-hours for any consolidation campaign.

## Ledger
354 findings: see `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`; where each open one can be resolved:
`reviews/20261211_afternoon/LEDGER_TRIAGE.md`.

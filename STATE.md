# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-11 about 20:40 UTC, lab network reachable, both workers running released entries.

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

## Running (verified 2026-12-11 20:36 UTC; re-verify before acting)
- Worker 1 (`dgx1r9x`): canary of the causal table (`R10t-IV-ZX-ZX-REMOVE-FEATURE`), then canary of the EOS dump
  (`R10t-EOSDUMP-R10-HYBRID-XZ`). The rest of the necessity / sufficiency chain is generated, NOT queued: it is added
  after the canary's directory has been read.
- Worker 2 (`dgx2r9z`): joint holdout XJH (`R10n-XJH-*`: hybrid arm without zˤ and ðˤ; gate PASS, training released).
- Budget: 44.8 of 60 GPU-hours at 20:12 UTC (`reviews/20261211_evening/results/budget_20261211T2012Z.json`).
- Both workers hold the 354-finding ledger of commit `fb42ea4` (previous ledgers kept beside it).

## Done on 2026-12-11 evening
1. Day queue read: `reviews/20261211_evening/READOUT.md` (held-out zˤ replicated on 3 acquisition seeds; the hybrid
   advantage is NOT shown on sˤ; details and limits there).
2. Code of 2026-12-11 executed on worker 1 for the first time: CPU validation COMPLETE at revision `7e7b822` after
   two failed runs (kept), GPU smokes PASS with their content checked (parity bit-identical, 7 interventions local,
   dump replays the served stops), CPU preparation COMPLETE. Evidence: `reviews/20261211_evening/validation_*`,
   `prep/`; findings HW-01 … HW-08 in the ledger.

## Not yet done (in order)
1. Read the canary directories, then queue the necessity (5 more cells) and sufficiency (4 cells) chain, the second
   EOS dump, and the fetch + panel readout of the XJH arm on worker 1.
2. XQH (q held out) is NOT released: 13 pretraining rows of the parents hold q (HW-08). Owner decision.
3. EOS head refit on the dumps (CPU), relational shuffled parent (needs budget beyond 60 h).
4. Agent CLIs on the workers: Codex CLI 0.177.1 runs on ARM64 (worker 2, `~/agent-cli/codex`), NOT logged in;
   Antigravity not tested (`docs/coordinator.md`).

## Blockers and owner decisions
- Budget beyond 60 GPU-hours: needed for the relational shuffled parent (3.5 h + 2.2 h per map).
- Abstention limit for readouts with unaligned files (ledger OWN-32); signed authorisation file (L3-18).
- Agent CLIs on the workers: the owner must log Codex in on a worker (device login); unattended runs, quota and
  recovery are NOT TESTED (`docs/coordinator.md`).

## Ledger
354 findings: see `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`; where each open one can be resolved:
`reviews/20261211_afternoon/LEDGER_TRIAGE.md`.

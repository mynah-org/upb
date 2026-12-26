# Budget guard reconciliation — why used_h decreased (2026-12-26, Mac-only)

## Observation

Formal guard COMPLETE snapshots from the 2026-12-26 night window:
- pre-KA (2026-12-25T23:46Z): used 218.02 (queues: local_merged
  129.4h/1813 entries, peer campaign snapshot 31.41h, peer standalone
  56.709h; +0.5 margin = 218.02 ✓ arithmetic checks).
- pre-AR-mitigation: used 224.736.
- final: used 222.552.

Net −2.184h between pre-arm and final despite ~1.2h of new
trainings/generations charged in between. A cumulative counter
must not decrease without explanation; this note reconciles the
mechanisms from the guard source (`experiments/r9/v3/budget_guard.py`,
read in full) and states what cannot be verified from the Mac.

## Mechanism (code-verified)

The guard is STATELESS: each run recomputes used_h from the queue
files as they exist at run time. Three code paths can decrease it:

1. **Stale-snapshot charge expiry.** For peer queues older than
   20 min, `used += age_hours` (line 149-150). When the keeper
   re-synchronizes the peer snapshot, the charge vanishes and is
   replaced by the peer entries' actual hours in the fresh file —
   which can be much less than the stale age if the peer was idle.
2. **Cross-file double counting / overlap shifts.** `hours()` sums
   every file independently with NO deduplication across files.
   `local_merged.json` is a keeper-merged ledger; any entry present
   both there and in `peer/standalone.json` is charged twice.
   A re-merge that changes the overlap changes used_h in either
   direction with no real consumption change.
3. **RUNNING truncation.** Peer RUNNING entries count only to
   snapshot time (`open_end`); between snapshots their counted
   hours freeze, then jump at refresh — another non-monotonic
   component across runs (increases only, but interacts with 1).

Tonight: +~1.2h local work, net −2.18h → peer-side components fell
~3.4h, consistent with (1) stale-charge expiry on re-sync and/or
(2) overlap reduction in re-merged local ledger. Exact per-queue
attribution requires the two guard JSONs (per-queue breakdowns on
dgx1 `~/upb-runtime/m0/budget_pre_armit.json` /
`budget_final_armit.json`, not copied to this Mac — receipt
discipline fix applied prospectively below). No evidence of
unauthorized consumption or ceiling change: ceiling stayed 380,
authorisation file unchanged, status COMPLETE throughout.

## Verified defect + tested proposal (not deployed)

Live guard double-counts attempts present in two queue files
(demonstrated: synthetic E1 in two files → live used 5.5h for 3.5h
of real attempts). Proposal in this directory
(`budget_guard_dedup_proposal.py`, `test_budget_guard_dedup.py`):
cross-file dedup by (entry id, started_at) at max hours, history
and interruption attempts keyed likewise. Tests (Mac, pure):
live 5.5 vs proposal 3.5 ✓; fail-closed on unreadable peer
preserved ✓; partial-vs-finished max-wins ✓; existing guard suites
(test_budget_fail_closed + test_budget_guard_refusals, 39 tests)
pass on the live guard (unchanged). The live guard was NOT
modified; deployment needs LAN-window review + worker sync rules
(never edit a deployed tree under a running job).

## Receipt discipline going forward

1. Save every guard output JSON into the repo (per-queue breakdowns
   already emitted in `queues` field) — totals in chat are not receipts.
2. Treat any decrease >0.5h between COMPLETE snapshots as a
   reconciliation-required event: diff per-queue hours before
   queueing new GPU work.
3. Adopt cross-file dedup (proposal above) at next LAN window with
   independent review; until then, coordinator reads used_h as
   "guard estimate from current ledgers", never as a monotonic
   cumulative counter, and reports snapshot time + per-queue split.

## NOT verified (needs LAN artifacts)

Exact split of tonight's −2.18h among mechanisms 1/2 (needs the two
guard JSONs + snapshot_at history from dgx1); whether local_merged
overlap existed tonight; peer worker's actual consumption in the
window (dgx2 is Pocket Duplex — its UPB-queue hours are historical
peer snapshots only, no new UPB work was queued there).

# Budget-guard dedup — implementation report (2026-12-27 evening, Mac-only)

Status: **implemented in the repo, NOT deployed.** Zero SSH/GPU/deploy this
window; no worker or config file touched; the 380 ceiling is unchanged
(it appears in tests only as a command-line argument, as before).

Files: `experiments/r9/v3/budget_guard.py` (modified),
`tests/test_budget_guard_dedup.py` (new, 30 tests). Everything else read-only.

## Spec implemented

Source: independent review `reviews/20261227_macwindow/BUDGET_REVIEW.md`
(APPROVE WITH CHANGES, C1–C8) + Neon Q4 checklist in `NEON_RECONCILIATION.md`
§Q4, against the defect in `reviews/20261226_macwindow/BUDGET_RECONCILIATION.md`
(stateless recomputation; −2.184 h between COMPLETE snapshots on 2026-12-26;
parent context: 222.552 snapshot vs 221.355 live recomputation).

| Change | Implementation |
|---|---|
| C1 unified attempt key | `(entry_id, started_epoch_us)` for main/history/cut spellings; within-file sums, across-file max of gate and confirmed separately; `stamp()` UTC-normalised (C7) |
| C2 output split | `used_h = used_confirmed_h + used_reserved_h + stale_charge_h + margin_h`, computed that way internally; gate formula/exit codes unchanged; `deduped_h`, `margin_h` added; `corrections{path,count,last_at,sha256}` echoed; `queues[].hours` documented pre-dedup |
| C3 future snapshot | `taken > now + 300 s` → unreadable/FAILED; non-finite snapshot epoch refused explicitly |
| C4 stale once per sidecar | charged-sidecar set keyed by `(st_dev, st_ino)` (Neon strengthens the review's path set); per-file `stale_peer_snapshots_charged_h` shape unchanged |
| C5 negative/future durations | raw delta < −60 s, RUNNING `started_at > open_end + 60 s`: reported in `started_without_finish`, gate refuses; within-tolerance values clamp as before |
| C6 read order | queue file loaded before `snapshot_at.txt`, so a keeper pairing race can only overcount |
| C8/F11 bad argv (Neon: required) | non-numeric ceiling/estimate emits a FAILED verdict (`invalid_command_arguments`) and returns 4 — never a traceback over a stale PASS file |

Confirmed monotonicity (review §5.4 claim, now measurable): `used_confirmed_h`
depends only on recorded `(started_at, finished_at/at)` pairs under the
unified key, so it cannot decrease between COMPLETE snapshots with the same
file set except via a receipted correction — which the guard echoes but never
applies (no overlay, no ledger writes, no guard-side correction path that
could lower a charge silently).

## DESIGN-DECISIONS (gaps decided here, coordinator may override)

- **DD1 — conflicting duplicates are max-wins / summed, not refused.** The
  task checklist said "same id different charge → refuse", but reviewed C1
  specifies across-file max-wins (never undercounts any copy; P10 contract)
  and within-file sum (P9/P13 stay visible). Refusal exists where the review
  puts it: C5 negative/future durations and malformed corrections. Tests:
  `test_conflicting_finished_durations_cross_file_max_wins`,
  `test_within_file_duplicate_rows_sum_visibly`,
  `test_same_second_distinct_attempts_within_file_sum`,
  `test_negative_or_future_durations_refuse`.
- **DD2 — future `finished_at`:** records ending >60 s after `open_end` fail
  closed (Neon Q4 "future started_at/finished_at fail-closed"); the 60 s
  tolerance is borrowed from C5 and also covers the keeper stamp→copy delta.
- **DD3 — corrections validation scope (partial Neon Q4).** Implemented:
  receipt tag, all §5.4 fields present, non-empty `authorised`/`reason`,
  parseable `at`/`attempt_started_at`, finite non-bool numeric old/new with
  finite delta, timestamp-parseable values for timestamp fields. **Not**
  implemented: Neon's "target exists, result ≥0 and ≤ prior" — §5.4's record
  is a timestamp-field edit (`field`/`old_value`/`new_value`), the guard never
  applies an overlay, and "≤ prior" is undefined for timestamp strings; the
  §5.4 coordinator diff rule (count grew + new lines name the attempt) is the
  legitimacy check. Needs a coordinator decision before deployment if the
  guard itself must bound correction targets.
- **DD4 — corrections replication / rotation high-water-mark: not implemented.**
  No format or location for a high-water-mark is specified anywhere, and the
  guard is stateless; cross-worker replication is keeper/deployment work.
  The guard echoes `count`+`sha256`, which makes rotation detectable in a
  coordinator diff. No code in the repo writes receipts yet (the human-run
  correction tool of §5.4 does not exist); until it does, `corrections` stays
  null on workers that have no file.
- **DD5 — entry-id uniqueness:** key is `(entry_id, started_epoch)` with no
  worker component, exactly per C1. This assumes entry ids are globally
  unique across workers; worker-side id allocation is not in this repo and
  was NOT verified from the Mac.
- **DD6 — minimum-valid-epoch bound: no numeric floor implemented.** Finite
  and future bounds are enforced; an absurdly old snapshot already fails
  safe (its age is charged in full). A floor needs a chosen bound (none is
  specified) — deferred, not invented.
- **DD7 — torn corrections line refuses** (crash mid-append): §5.4 requires
  every line to parse, else the gate fails. It is not silently ignored.
- **DD8 — `hours()` return shape changed** to `(attempts, odd, n_entries)`
  (as in the proposal). No in-repo caller uses `hours()` (`standalone/budget.py`
  and all tests call `main()` only) — verified by search.

## Tests (quoted output, Mac, Python 3.10.0)

New suite — `python3 -m pytest tests/test_budget_guard_dedup.py -q`:

```
..............................                                           [100%]
30 passed in 0.22s
```

Coverage: cross-file duplicate counted once (3-way, P1); retry with new
attempt counted separately; retry migration main→history dedups (P3);
cut+resume partitions confirmed/reserved with no double count; history
reorder dedups (P2); Z/+02:00/naive spellings dedup (P14/P15); within-file
duplicates sum visibly (P9) and same-second distinct attempts sum (P13);
cross-file duration conflict max-wins (DD1); negative/future durations refuse
beyond 60 s and clamp within it (C5); future snapshot refuses, +120 s within
tolerance admitted (C3); stale charged once per sidecar, separately per
distinct sidecars, expires on refresh (C4); P10 partition
confirmed 3 / reserved 2 / stale 1 / used 6 with no overlap or gap;
valid correction echoed (`count`, `last_at`, `sha256`) but never applied;
malformed corrections refuse (missing reason, wrong receipt tag, blank
authorisation, bool value, `1e999`, bad `at`); torn last corrections line
refuses (DD7); torn queue JSON refuses (P12); bad argv overwrites a stale
PASS verdict with FAILED (C8); legacy output fields preserved and
never-started PENDING counts 0; seeded property test (48 writer-shaped
operations: add/start/finish/cut+resume/retry-migrate/replicate/
reorder/refresh) asserting `used_confirmed_h` equals an independent model
after every step and never decreases.

Existing suites (baseline on the pre-change guard was 39+3+1 green):

```
$ python3 -m pytest -q tests/test_budget_guard_refusals.py tests/test_ops_tools.py -k "budget_guard or refusals"
34 passed, 13 deselected in 0.17s
$ python3 -m pytest -q tests/test_queue_safeguards_v3.py::test_budget_counts_interrupted_attempts_and_rejects_a_senseless_authorisation
1 passed in 0.07s
$ python3 -m pytest -q tests/test_standalone_guards.py
29 passed in 3.17s
$ python3 -m pytest -q tests/test_keeper.py
34 passed, 3 skipped in 9.95s
$ python3 -m pytest -q tests/test_budget_fail_closed.py
F.......  1 failed, 7 passed in 0.10s
```

The single failure is the C3 fixture, predicted by the review (§4):
`tests/test_budget_fail_closed.py:16` writes snapshot epoch `4102444800`
(year 2100), which C3 now correctly refuses. Attribution probe (scratch,
`/tmp/budget_c3_probe.py`, outside the repo) reruns that exact world with a
fresh epoch: `fresh: rc=0 status=COMPLETE` / `year2100-fixture: rc=4
status=FAILED`. No other regression.

## Companion edits REQUIRED before deployment (outside my ownership)

1. `tests/test_budget_fail_closed.py:16` — replace `4102444800` with a fresh
   epoch (e.g. `str(time.time())`); review §4/§7 require this in the same commit.
2. `.github/workflows/ci.yml` — add `tests/test_budget_guard_dedup.py` to the
   pure-list pytest invocation.
3. Deployment per review §7: identical revised file to both workers'
   `experiments/r9/v3/budget_guard.py` with recorded SHA-256, never under a
   running job from that tree; `standalone/budget.py` imports it by path, so
   both lanes pick the fix up together. DD3/DD4 decisions above should be
   settled by the coordinator before that deployment.
4. No `docs/RESEARCH_TOOLS.md` update needed: it carries no budget-guard
   output schema (searched); the guard's module docstring documents the new
   fields and semantics.

## NOT verified

- Anything on the DGXs: deployed `started_at`/`finished_at` writer
  granularity and atomicity, keeper/`peer_sync.sh` transport of
  `snapshot_at.txt`, clock discipline, entry-id allocation uniqueness (DD5) —
  all assumed from in-repo writers, as in the 2026-12-27 review.
- Whether the `local_merged`/peer-standalone overlap actually occurred on
  2026-12-26, and the exact split of the −2.184 h / 222.552→221.355 decrease
  (needs the DGX guard JSONs; the reconciliation note's list stands).
- The correction-writer tool (§5.4 human-run tool): does not exist in the
  repo; the guard only validates/echoes receipts written by it later.
- Full CI pure list and the Python 3.11/3.12 CI matrix: not run (budget-relevant
  subset above run on Mac Python 3.10.0; the working tree also holds other
  agents' uncommitted work, so a full-list run would not be attributable).
- GPU/worker execution of the revised guard: Mac-only by task constraint.

Deploy status: **NOT deployed** (no SSH, no worker file touched).

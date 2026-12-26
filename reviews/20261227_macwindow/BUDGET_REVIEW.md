# Independent review — budget-guard cross-file dedup proposal (2026-12-27, Mac-only)

Reviewer role: independent (not the proposal author). Scope: zero SSH/network/DGX/GPU.
Files read in full: `experiments/r9/v3/budget_guard.py` (live),
`reviews/20261226_macwindow/budget_guard_dedup_proposal.py`,
`reviews/20261226_macwindow/test_budget_guard_dedup.py`,
`reviews/20261226_macwindow/BUDGET_RECONCILIATION.md`; skimmed for contract:
`tests/test_budget_fail_closed.py`, `tests/test_budget_guard_refusals.py`,
plus the writer side every identity claim depends on: `experiments/r9/qretry.py`,
`experiments/r9/qrecover.py`, `experiments/r9/night/night_keeper.sh`,
`standalone/budget.py`, `tests/test_ops_tools.py` (budget tests),
`tests/test_queue_safeguards_v3.py` (budget test).

## Verdict: APPROVE WITH CHANGES

The core idea is sound: attempt identity `(entry id, started_at)`, charged once
across replicated queue files at the maximum recorded duration, never charges
less than the live guard on the same finished attempts, and preserves every
fail-closed behaviour tested. It must not be deployed as-is, for one
purpose-defeating reason and several smaller ones:

- **F1 (HIGH, safe direction):** dedup is defeated exactly for retried or
  interrupted attempts replicated across files, because the proposal keys the
  same attempt differently depending on where it currently sits (`id` as main
  attempt vs `id/history/<idx>` vs `id/cut`). Measured: 7.0h charged for 4.0h
  of work (probe P3), 4.917h for one 2h cut attempt (P4b) — identical to live.
- **F3 (MED):** the proposal also dedups *within* one file (duplicate rows),
  silently masking a corrupt merged ledger; that is outside the stated
  cross-file scope and is the one path where it undercounts vs live on a
  single file (P9).

Required changes C1–C5 (section 8) fix these at the keying level. Nothing found
makes the proposal *worse than live* on true work except F3's within-file
dedup, and C1 restores live behaviour there. All other findings are
pre-existing in the live guard and inherited unchanged; severities say so.

## What I ran (Mac, stdlib/pytest only)

```
$ python3 reviews/20261226_macwindow/test_budget_guard_dedup.py
live  used_h = 5.5 rc 0
prop  used_h = 3.5 rc 0
fail-closed OK
partial-vs-finished max-wins OK
ALL TESTS PASSED

$ python3 -m pytest -q tests/test_budget_fail_closed.py tests/test_budget_guard_refusals.py
39 passed in 0.23s

$ python3 -m pytest -q tests/test_ops_tools.py -k budget_guard        (live baseline)
3 passed, 13 deselected
```

The existing refusal suite also passes against the *proposal* (run from a
$TMPDIR tree holding a copy of the proposal at the live path — proposal file
itself untouched): `31 passed` for `test_budget_guard_refusals.py`, and the
3 `test_ops_tools.py` budget tests pass against the proposal too. So the
proposal preserves the tested contract: non-list queues, non-dict elements,
unfinished non-RUNNING entries, bad estimates/ceilings/authorisations,
atomic output, stdout sidecar behaviour.

Adversarial probes P1–P15 (scripts in `$TMPDIR/budget-review.hN7CRT/probe.py`
and `probe2.py`, outside the repo) are quoted in section 9. Each probe ran the
same synthetic queues through live and proposal.

## 1. Attempt identity: `(id, started_at)` is the right key; the proposal's per-kind keys are not

### 1.1 What the writers actually do (traced, not assumed)

- **Retry** (`qretry.py:37-52`): the finished/failed attempt's
  `(started_at, finished_at, status, …)` is *appended* to `entry["history"]`,
  then popped from the top level; status returns to `PENDING`/`HELD`. The
  (started, finished) pair is preserved verbatim. At most 2 retries.
- **Recovery** (`qrecover.py:156-160`, same shape in `qstale.py`): the
  interrupted attempt's `started_at` (plus `run_id`, `worker_host`) is copied
  into a new `interruptions` record with `at` = recovery stamp
  (`%Y%m%dT%H%M%SZ`, seconds), then popped; status → `PENDING`.
- **Resume is not a new row.** `qrecover` resume paths (trainer `--resume`,
  acq3 launcher continues from checkpoint) keep the *same entry row*: old
  attempt becomes a `cut`, the worker writes a fresh `started_at` when the
  resumed run starts. So one entry's whole life is: cut/history records with
  old `started_at`s + at most one current `(started_at, finished_at?)`.
- **Merge/snapshot** (`standalone/budget.py:61-67`): `local_merged.json` is a
  plain concatenation of campaign + standalone lists; per-entry `history` /
  `interruptions` order is preserved. Keeper copies files verbatim
  (`night_keeper.sh:23`, `cp -p` + tmp/mv).

Consequence: `(id, started_at)` is invariant under every writer transition —
retry moves the pair main→history, recovery moves `started_at` main→cut,
merge/snapshot copy it unchanged. Kind (`main`/`history`/`cut`), list index,
and current status are presentation, not identity. The proposal keys on all
three presentations separately (`budget_guard_dedup_proposal.py:53,63,68`),
which is the root of F1/F2.

### 1.2 Retry reusing `started_at`?

Only if the retry is restarted within the same timestamp tick as the original
start. `qretry` is operator/script-triggered and the worker polls; original
attempts that run any real time cannot collide. Same-second reuse needs an
instant-fail attempt plus a same-second retry+restart — implausible today,
and the worker's `started_at` writer is deployed-only (not in this repo;
granularity unverified from the Mac — see NOT verified). Probe P13 shows the
*today* proposal handles even that case correctly inside one file (main and
history keys differ → both counted, 3.0h). Any unified-key fix must preserve
P13 (see C1: sum within file, max across files), otherwise it would merge
two distinct same-second attempts into one max and undercount true work.

### 1.3 `history` index instability (F2, MED, safe direction)

`qretry` only appends, so indexes are stable across keeper copies and the
`budget.py` concatenation. No in-repo tool reorders or dedups `history`.
But re-merge tooling outside this repo (the coordinator-side merge that
produced `local_merged` historically) could reorder, sort, or drop-and-rebuild
history lists. Probe P2 (same entry, history `[h1,h2]` in file A, `[h2,h1]`
in file B): live 5.0h, proposal 4.0h, true work 2.5h — the main attempt
dedupes, both history attempts double-count. Direction verified: **overcount,
never undercount in this construction** (a miss creates two keys, each
charged; a collision needs same `(idx, started_at)` with different durations,
indistinguishable from a corrected `finished_at`, bounded by max-wins).
Overcount is the safe direction for a budget gate, but it silently defeats
dedup and breaks any monotonicity story (section 5). The unified
`(id, started_at)` key removes the index entirely — reorder-proof by
construction.

### 1.4 `interruptions` keys

Proposal keys cuts by `(id+"/cut", started_at)` — no index, so reorder-proof
already. Append-only in `qrecover`/`qstale`; `started_at` is unique per cut
(the attempt's own start; after a cut the field is popped). The flaw is only
the namespace split vs main (F1, P4b below). One pre-existing overcount both
guards inherit: a cut's duration is `started_at .. at` where `at` is the
*recovery* time, not the death time — operator delay after a power cut is
charged as GPU time. Safe direction; noted, not a proposal defect.

## 2. Replicated ledgers, three-way overlap, max-wins

**Motivating case** (`local_merged` vs peer standalone, reconciliation note):
verbatim replication of a finished attempt in two files. Proposal fixes it
(P1; author's test: live 5.5h vs proposal 3.5h). Whether that overlap actually
occurred on 2026-12-26 remains unverified (the reconciliation note's
NOT-verified section stands; needs the DGX guard JSONs).

**Three-way overlap: PASS.** P1 puts the same finished 2h attempt in three
files: live 6.0h, proposal 2.0h. The incremental delta logic
(proposal `main:161-165`) is order-independent: total = sum over keys of
max duration, plus margin and stale charges.

**Status/finished_at disagreement across files: PASS with a safe-overcount
caveat.** Max-wins (`hours:60`) handles RUNNING-in-snapshot vs
finished-in-ledger in either argument order (author's test; P10:
RUNNING-to-snapshot 5h beats finished 3h → proposal charges 5h + 1h stale =
6.0, live 9.0). Correctness condition, stated plainly: max-wins never charges
less than the finished record, and the finished record (both stamps from the
one writer clock that ran the job) is the best duration evidence available.
It can overcharge vs truth when a stale RUNNING copy's `open_end` (local
`now`, or a later snapshot) extends past the real `finished_at` — bounded by
merge/sync lag, safe direction. It undercharges only if *every* copy's
duration is understated (e.g. replicated corrupt `finished_at`), which is a
ledger-integrity problem the live guard shares.

**Migration overlaps: FAIL (F1, HIGH).** The two realistic replicated-ledger
shapes after a retry/recovery between snapshots are precisely the proposal's
blind spot:

- P3: file A has entry as main finished `T..T+3h`; file B (post-retry) has
  the same attempt in `history[0]` plus a new 1h main attempt.
  True work 4.0h; live 7.0h; **proposal 7.0h — dedup does nothing.**
- P4b: file B has the attempt as a 2h `cut`; older peer snapshot A still
  shows it `RUNNING` from the same `started_at` (2.917h to snapshot).
  True work 2h; live 4.917h; **proposal 4.917h — dedup does nothing.**

Both are overcounts (safe for the ceiling, defeats the proposal's purpose).
Retries and interruptions are normal operations in this queue system, not
rarities, so the deployed dedup would silently not apply to a meaningful
share of replicated attempts. Fix = C1.

**Within-file duplicates (F3, MED):** proposal dedups duplicate rows inside a
single file too (`hours()` dict overwrites with max). P9: same finished row
twice in one file → live 4.0h, proposal 2.0h. If the rows are one attempt
duplicated by a merge bug, the proposal is right and live is wrong; but a
duplicated row in `local_merged` is exactly the kind of ledger corruption the
coordinator should *see* as an inflated `used_h` reconciliation alarm, not
have silently absorbed. C1 (sum within file) restores live visibility while
keeping cross-file dedup. Note the asymmetry to preserve: **within-file sum,
across-file max** — that pair also keeps P13 (distinct same-second attempts
in one file) correct.

**Offset-form timestamps (F8, LOW):** `stamp()` (proposal `:31`) does not
normalise to UTC, so `2026-12-26T00:00:00Z` and `2026-12-26T02:00:00+02:00`
(the same instant) key differently → dedup miss, double count (P14: 4.0h).
Naive-vs-`Z` dedups correctly (P15: 2.0h) because naive is stamped UTC.
Workers write `Z`/naive per the `stamp` docstring, so likelihood is low;
epoch keying in C1 removes the class.

**Reporting side-effects:** `queues[].entries` under the proposal counts
distinct key heads including `/history/<idx>` and `/cut` pseudo-ids (P11:
1 entry reported as 4; live reports 1). `queues[].hours` stays a
pre-dedup per-file diagnostic in both — after deployment, summing
`queues[].hours` across files will exceed `used_h` by the deduped amount;
the new `deduped_h` field (C2) makes that explicit. `entries` count is
fixed automatically by C1's unified key.

## 3. Crash / atomicity: PASS, with two recorded races

The guard writes nothing except its output JSON (`write_result`,
proposal `:102-118` = live `:97-113`: tmp + flush + fsync + `os.replace`, or
stdout). It takes no queue lock and never writes ledgers, so it cannot
corrupt them. Writers verified in-repo use tmp+replace (`qretry.py:56-59`,
`qrecover.py:163-172` incl. directory fsync, `night_keeper.sh:22-23`,
`standalone/budget.py:67,74`); a reader therefore sees old xor new complete
file — *conditional* on the deployed worker using the same convention
(unverified from the Mac, section 9).

- **Torn/partial JSON: fail-closed PASS.** P12 truncated peer file →
  both guards `FAILED`, file in `unreadable`. Same for non-list top level
  and non-dict elements (existing suites, 39/39 on live, refusal subset
  31/31 on proposal). Any exception inside `hours()` discards the whole file
  as unreadable rather than zeroing the entry — correct.
- **`snapshot_at.txt` torn read: PASS.** Keeper writes it via tmp+mv
  (`night_keeper.sh:22`); empty/garbage → exception → peer unreadable →
  `FAILED` (proposal `:148-152`). Exception: `standalone/budget.py:75`
  writes its own `snapshot_at.txt` with a direct `open(...,"w")` — a
  concurrent external guard could read it empty mid-write; in practice the
  same process writes then immediately calls the guard, so exposure is a
  second concurrent guard run. LOW, pre-existing, one-line fix outside this
  proposal's file (tmp+replace like line 74).
- **Snapshot/queue pairing race (F9, LOW):** the guard reads
  `snapshot_at.txt` *before* the queue file (proposal `:149` then `:157`),
  with no lock across the pair. The keeper writes `snapshot_at` *before*
  refreshing queue copies (`night_keeper.sh:22-23`), so the dangerous
  pairing is old snapshot time + new queue content: a peer RUNNING attempt
  is undercounted by up to one keeper interval (~10 min) for that single
  gate run. Transient, self-correcting next run, but a gate decision could
  pass on it. Reading the queue first makes the race overcount-or-equal
  (C6). Related inherent bias, either order: queue content is copied
  seconds after `snapshot_at` is stamped, so peer RUNNING is always
  undercounted by that copy delta. Negligible.
- **No-verdict crash paths (F11, LOW):** non-numeric ceiling/estimate
  strings raise in `float(argv[...])` (proposal `:122`) before any verdict
  is written — traceback, exit 1, no output file. Every in-repo caller
  chains with `&&` or treats nonzero as refuse (`standalone/guards.sh:12-13`)
  and the in-process caller (`standalone/budget.py:76`) propagates, so this
  fails closed operationally; but it is inconsistent with the
  `invalid_command_ceiling` path that carefully emits a FAILED verdict.
  Optional C8.
- Output-write failure (disk full on `out.tmp`) likewise propagates with no
  verdict — fail-closed under the same caller convention.

## 4. Peer offline and clock skew (both guards, inherited unless noted)

- **Missing `snapshot_at.txt`: PASS, fail-closed verified.** Proposal
  `:148-152` appends the peer to `unreadable` and `ok` requires
  `not unreadable` (`:174`). P6: both guards `FAILED` rc 4. The author's
  test (c) covers this too. ✓ (This was the 2026-12-10 finding-4 hole; the
  fix is present in live and proposal.)
- **`snapshot_at` in the future: no inflation, but staleness masking (F4,
  MED).** The hypothesis "open_end > now inflates RUNNING hours" is **false**
  for current code: `open_end = min(taken, now)` (proposal `:153`) and
  `age = max(now - taken, 0)` (`:154`). P5 (snapshot = now+2h, RUNNING
  started 1h ago): both guards charge exactly 1.0h, no stale charge — the
  `min()` clamp works. The real defect is the other side: a future
  `snapshot_at` silently disables stale charging. A peer clock +1h ahead (or
  a corrupt epoch) suppresses the stale charge for that whole hour of real
  time and masks a dead keeper; peer RUNNING keeps accruing to local `now`
  (over-reserve, safe) but entries finished on the peer after the snapshot
  stay invisible (the known sync-interval hole, here extended by the skew).
  P5b: `snapshot_at = 4102444800` (year 2100) → `COMPLETE`, silently accepted.
  Note `tests/test_budget_fail_closed.py:16` *deliberately* uses that 2100
  fixture value, so adopting C3 (fail closed when `taken > now + 300s`)
  requires updating that fixture in the same deployment commit — flag it,
  don't discover it on a worker.
- **`snapshot_at` absurdly old / wrong unit: fail-safe.** Age huge →
  `used_h` huge → gate refuses until the keeper refreshes (annoying, safe).
  Millisecond epoch (~1.7e12) → `fromtimestamp` overflow → caught by the
  same `except` → unreadable → FAILED. ✓
- **`started_at` in the future / `finished_at < started_at`: silent zero
  (F6, LOW-MED, pre-existing both).** RUNNING with future start clamps to 0
  (`max(...,0)`, proposal `:57`); finished-before-started clamps the attempt
  to 0 (`:55`) with no `odd` flag. P7: both conditions together → `used=0,
  COMPLETE, started_without_finish={}`. A clock step larger than the
  attempt's duration between its start/finish writes, or a corrupt
  `finished_at` (wrong day), silently zeroes a real multi-hour attempt.
  Requires big skew to trigger on honest ledgers; C5 fails closed only
  beyond a 60s tolerance so honest NTP jitter stays admitted.
- **Cross-machine skew generally:** durations are differences of stamps from
  *one* writer clock, so steady skew cancels inside an attempt — a sound
  property of the existing design. Skew only bites at the snapshot boundary:
  `snapshot_at` is the *peer's* clock epoch compared against *local* `now`
  (age, stale charge, `min()` clamp) — F4/F9 territory, bounded by NTP
  discipline on both workers (unverified from the Mac).
- **Stale charge counted per file, not per snapshot (F5, LOW-MED,
  pre-existing both).** Proposal `:155-156` adds `age` for every peer file
  with age >20 min — including two peer files sharing one `snapshot_at.txt`
  sidecar. P8: two empty peer files, one snapshot 2h old → charged 4.0h,
  not 2.0h (both guards). Safe direction (overcount → refuses more), and
  today's launchers make it unlikely (`standalone/budget.py:76` passes one
  keeper snapshot plus a peer standalone whose `snapshot_at` it writes
  fresh itself at `:75`; campaign entries pass a single peer file). Still
  wrong in principle and it amplifies the reconciliation-note mechanism-1
  swings; C4 charges once per distinct sidecar. Note the existing field
  `stale_peer_snapshots_charged_h` mixes types (float age, or a string when
  unreadable, `:145/:156`) — C2's numeric `stale_charge_h` must be computed
  separately, leaving the old field untouched for compatibility.

## 5. Confirmed vs reserved vs estimated: output extension design (F10, MED)

### 5.1 The problem

Today `used_h` is one number = margin + Σ attempts (live: with cross-file
duplicates; proposal: deduped) + Σ stale charges. The gate
(`used + estimate <= ceiling`) is correct to use that total. But as a
*reported cumulative counter* it is non-monotonic by construction — the
2026-12-26 −2.184h episode (reconciliation note mechanisms 1–3: stale-charge
expiry, overlap shift, RUNNING truncation). Nobody can tell from `used_h`
whether a decrease is sync weather or lost accounting. The extension below
makes the decrease diagnosable without touching the gate.

### 5.2 Backward-compatible fields (additive; schema stays `upb-budget-guard/1`)

Consumers read `used_h`, `remaining_after_stage_h`, `queues`, `unreadable`,
`started_without_finish`. All stay bit-identical in meaning. Add:

| new field | meaning |
|---|---|
| `used_confirmed_h` | deduped Σ over attempts with a finished record (main `finished_at`, history finished, or cut `at`), at max duration |
| `used_reserved_h` | deduped Σ of the RUNNING-to-`open_end` component not already in confirmed (per attempt: gate hours − confirmed hours, §5.3) |
| `stale_charge_h` | numeric Σ of stale ages actually charged (0 when none; unreadable-snapshot case still in `stale_peer_snapshots_charged_h` and fails the gate) |
| `margin_h` | alias of `peer_margin_h` (already reported; made explicit in the identity) |
| `deduped_h` | pre-dedup attempt Σ − deduped attempt Σ (diagnostic; explains `queues[].hours` vs `used_h`) |
| `corrections` | null, or `{path, count, last_at, sha256}` of the corrections receipt file (§5.4) |

Identity (to rounding): `used_h = used_confirmed_h + used_reserved_h +
stale_charge_h + margin_h`. The guard should compute it that way internally
rather than assert after; `used_reserved_h ≥ 0` per attempt follows from
gate_h ≥ confirmed_h per file (§5.3). **Gate semantics unchanged**: `ok`
still tests total `used_h + estimate <= ceiling`. Confirmed-only gating
would be wrong — reserved and stale hours are real possible consumption.

Worked check (probe P10): one attempt finished 3h in local, RUNNING-to-
snapshot 5h in peer, snapshot 1h stale → confirmed 3.0, reserved 2.0
(5−3 excess), stale 1.0, margin 0 → `used_h = 6.0` ✓ matches probe.

### 5.3 Per-attempt classification under C1 keying

Per file `f`, per unified key `k=(id, started_at)`: `fin_f(k)` = Σ durations
of finished records (main/history/cut) in `f`; `run_f(k)` = Σ durations of
RUNNING records in `f` (usually 0 or 1 record); `gate_f(k) = fin_f + run_f`.
Across files: `confirmed(k) = max_f fin_f(k)`, `gate(k) = max_f gate_f(k)`,
`reserved(k) = gate(k) − confirmed(k)`. Cuts count as finished (terminated
with a recorded end; the recovery-lag overcount of §1.4 rides along — safe).
An attempt RUNNING in all files: confirmed 0, reserved = gate. An `odd`
attempt (started, no end, not RUNNING) contributes 0 and fails the gate in
both components, as today.

### 5.4 Monotonicity of the confirmed component, and the receipted-correction path

**Claim.** Between two `COMPLETE` snapshots with the same prefixes and the
same queue-file set, `used_confirmed_h` never decreases — except via a
receipted correction (§5.4). Reserved and stale components carry no such
claim (RUNNING→finished reclassification moves hours between them; stale
charges expire on re-sync — reconciliation mechanisms 1 and 3), which is
precisely why they are reported separately.

**Argument.** Confirmed hours per attempt are `max_f fin_f(k)`: a pure
function of recorded `(started_at, finished_at/at)` pairs. No `now`,
`open_end`, snapshot age, or margin enters. Every writer transition either
adds a record (worker writes `finished_at` once; `qretry` appends the pair
to `history`; `qrecover`/`qstale` append the cut) or *moves* it between
main/history/cut spellings while preserving the pair. Under the unified key
(C1) moves are identity-preserving; under the proposal's namespaced keys
they are not — one more reason C1 is required before any monotonicity claim
is printed on this output. Max over a growing record set is non-decreasing.
∎ (modulo the two caveats: a snapshot whose file set changes can drop the
only copy of an attempt — visible in the `queues` diff, and a ledger-set
change, not consumption; and a correction, next paragraph.)

**Receipted corrections (the legitimate decrease).** Mirror the existing
authorisation precedent (`budget_ceiling.json`, `authorised_ceiling`,
proposal `:82-99`) and `qretry --override-verdict` (reason recorded in the
ledger itself):

- New optional append-only file beside the ceiling file:
  `budget_corrections.jsonl` (located via
  `dirname(ceiling_file)`, so tests isolate it like the ceiling). One JSON
  object per line: `{"receipt":"budget-correction/1","at":ISO,
  "authorised":"who, when","entry_id":…,"attempt_started_at":ISO,
  "field":"finished_at","old_value":…,"new_value":…,"reason":…}`.
- A small human-run correction tool (new code, *not* the guard) applies the
  ledger edit under the normal queue lock (`qretry` convention: lock +
  tmp/replace) and appends the receipt. The guard never edits ledgers and
  never applies an overlay — one source of truth, the ledger; the receipt
  is the audit trail. (Read-time overlay was considered and rejected:
  `qretry` rewrites whole queues from loaded state, so an unpersisted
  overlay would be resurrected away on the next retry rewrite.)
- The guard *validates and echoes*: if the file exists, every line must
  parse and carry `authorised` + `reason` + `at`, else the gate fails
  (`bad_corrections`, mirroring `bad_authorisation` at proposal `:171`).
  Output carries `corrections:{path,count,last_at,sha256}` (§5.2).
- Coordinator diff rule: a confirmed decrease between successive COMPLETE
  receipts is legitimate iff the corrections count grew in between and the
  new lines name the decreased attempt(s). Any other decrease is a
  reconciliation-required event (extends the reconciliation note's rule 2,
  now measurable on the confirmed component alone). Crash windows in the
  correction tool (edit without receipt, or receipt without edit) both
  surface as exactly that alarm — fail-visible in both orders.

## 6. Findings summary (severity; P# = probe in §8)

| # | finding | sev | dir | probes |
|---|---|---|---|---|
| F1 | main↔history/cut migration defeats dedup | HIGH | overcount (safe) | P3, P4b |
| F2 | history idx keying fragile to reorder/re-merge | MED | overcount (safe) | P2 |
| F3 | within-file duplicate rows silently deduped | MED | undercount vs live | P9, P13 |
| F4 | future `snapshot_at` accepted; masks staleness/keeper death | MED | mixed | P5, P5b |
| F5 | stale charge per file, not per snapshot sidecar | LOW-MED | overcount (safe) | P8 |
| F6 | negative/future durations silently clamped to 0 | LOW-MED | undercount | P7 |
| F7 | `queues[].entries` inflated by pseudo-keys | LOW | cosmetic | P11 |
| F8 | offset-form `started_at` misses dedup | LOW | overcount (safe) | P14, P15 |
| F9 | snapshot/queue read-pairing race (≤1 keeper interval) | LOW | transient under | §3 |
| F10 | `used_h` conflates confirmed+reserved+stale+margin | MED | diagnosability | §5 |
| F11 | argv parse traceback, no verdict file | LOW | operational | §3 |

Passes (both guards unless noted): torn/partial JSON, non-list queue,
non-dict element, missing snapshot (P6, P12, suites); three-way overlap
(P1, proposal); max-wins finished-vs-RUNNING either order (P10, proposal);
naive/`Z`/offset stamp *durations* (stamp normalisation — only proposal
*keying* misses offsets, F8); refusal contract 31/31 and ops budget tests
3/3 against the proposal; author's own dedup tests.

## 7. Required changes (exact, code-level; author applies — reviewer edited nothing)

Line numbers refer to `budget_guard_dedup_proposal.py` as reviewed.

- **C1 (required; fixes F1, F2, F3, F7, F8).** One attempt namespace.
  In `hours()` (`:51-70`): key every record — main, history, cut — by
  `(entry_id, started_epoch)` where `started_epoch =
  int(round(stamp(started_at).astimezone(utc).timestamp()*1_000_000))`;
  drop `"/history/<idx>"` and `"/cut"` suffixes and the index. Accumulate
  *within-file sums*: per key track `fin` (Σ finished-record durations in
  this file) and `run` (Σ RUNNING-record durations in this file); return
  `key -> (gate=fin+run, confirmed=fin)`. In `main()` (`:160-168`):
  `seen[key] = (max gate, max confirmed)` across files; `used += Δgate`
  only. Properties: ≤ live total; ≥ every single file's total; P3/P4b/P2
  fixed; P13 (distinct same-second attempts in one file) preserved by the
  within-file sum; P9 reverts to live (visible). Add P2/P3/P4b/P9/P13/P14
  as regression tests in `test_budget_guard_dedup.py`.
- **C2 (required; F10).** Output extension per §5.2–5.3. Compute
  `used_confirmed_h = Σ seen confirmed`, `used_reserved_h = Σ (gate −
  confirmed)`, `stale_charge_h` = numeric Σ charged in the `:155-156`
  branch (new accumulator; old mixed-type field unchanged), `margin_h =
  margin`, `deduped_h = Σ_f gate_f − Σ_k gate(k)`. Add `corrections`
  echo/validation per §5.4 (exists-but-malformed → FAILED via a
  `bad_corrections` term in `ok` at `:174`, mirroring `:171`). Gate
  formula and exit codes unchanged. Document in the module docstring that
  `queues[].hours` is pre-dedup diagnostic.
- **C3 (required; F4).** After parsing `taken` (`:149`), if
  `taken > now + 300s`: treat exactly like unreadable snapshot
  (`stale[qp] = "snapshot time in the future …"`, append `unreadable`,
  `continue`). Update the `4102444800` fixture in
  `tests/test_budget_fail_closed.py:16` to a fresh epoch in the same
  deployment commit, and add a future-snapshot refusal test (P5b shape).
- **C4 (required; F5).** Charge stale age once per distinct sidecar: track
  `charged_sidecars: set[str]` of `dirname(qp)/snapshot_at.txt` paths in
  `main()`; only `used += age` (and numeric `stale_charge_h += age`) on
  first sight. Per-file `stale_peer_snapshots_charged_h` entries may stay.
- **C5 (required; F6).** At the three `max(...,0.0)` sites (`:55`, `:65`,
  `:69-70`) and the RUNNING site (`:57`): if the raw delta is negative by
  more than 60s, append the entry id to `odd` (fails the gate via existing
  `started_without_finish`) instead of silently clamping; keep the clamp
  within tolerance. For RUNNING, flag `started_at > open_end + 60s`.
- **C6 (should; F9).** Read the queue file before `snapshot_at.txt`:
  split `hours()` into load vs parse, or `json.load` in `main()` first
  (validation errors → unreadable as today), then read the sidecar, then
  parse with `open_end`. Keeper order (snapshot stamped before copies,
  `night_keeper.sh:22-23`) then makes any race overcount-or-equal.
- **C7 (folded into C1).** `stamp()` UTC normalisation (`:31`):
  `return t.astimezone(dt.timezone.utc)` — belt-and-braces under epoch keys.
- **C8 (optional; F11).** Wrap the `float()` parses at `:122` so a
  non-numeric ceiling/estimate emits the same FAILED-verdict shape as
  `invalid_command_ceiling` instead of a traceback.

Deployment (for the coordinator, not this review): land C1–C5 in the
proposal revision, re-run author tests + P1–P15 shapes as committed tests +
both existing suites against the revised file; deploy the identical file to
both workers' `experiments/r9/v3/budget_guard.py` with recorded SHA-256
(symmetric-deployment and milestone-integrity rules), never under a running
job from that tree; `standalone/budget.py` imports it by path, so campaign
and standalone lanes pick the fix up together.

## 8. Probe results (verbatim; $TMPDIR scripts, synthetic queues, ceiling 380, estimate 0)

```
P1-3way live used=6.0 | prop used=2.0                     (same finished 2h attempt x3 files; true 2.0)
P2-hist-reorder live used=5.0 | prop used=4.0             (history [h1,h2] vs [h2,h1] cross-file; true 2.5)
P3-main->hist-migration live used=7.0 | prop used=7.0     (retry between snapshots; true 4.0)  F1
P4b-cut-migration live used=4.917 | prop used=4.917       (cut 2h vs RUNNING-to-snap 2.917h; true 2.0)  F1
P5-future-snap+2h live used=1.0 | prop used=1.0           (RUNNING started 1h ago; no inflation, no stale)  F4
P5b-snap-year2100 prop used=1.0 rc=0 status=COMPLETE      (4102444800 silently accepted)  F4
P6-missing-snap live rc=4 FAILED | prop rc=4 FAILED
P7-future-start+neg-dur live used=0.0 rc=0 COMPLETE | prop used=0.0 rc=0 COMPLETE  (both silent)  F6
P8-stale-x2files live used=4.0 | prop used=4.0            (two peer files, one 2h-old sidecar; single charge would be 2.0)  F5
P9-within-file-dup-row live used=4.0 | prop used=2.0      (same finished row twice in ONE file)  F3
P10-run-snap5h-vs-fin3h live used=9.0 | prop used=6.0     (= max 5h + stale 1h; max-wins overcharges vs finished 3h, safe)
P11-entries-count prop entries=4 | live entries=1        (one entry: main+2 history+1 cut)  F7
P12-torn-json live rc=4 FAILED | prop rc=4 FAILED
P13-same-start-distinct-in-file live used=3.0 | prop used=3.0   (main T..T+1h + history T..T+2h; correct today, preserve under C1)
P14-offset-same-instant live used=4.0 | prop used=4.0     (Z vs +02:00 same instant; dedup miss)  F8
P15-naive-vs-Z prop used=2.0                              (naive/Z same instant dedups correctly)
```

(P4's first, absolute-time version was swamped by a 12.606h stale charge —
`used=15.606` in both, cut 2h + running 1h + stale — hence the relative-time
P4b rerun above.)

## 9. NOT verified

- The deployed worker's `started_at`/`finished_at` writer (scripts live on
  the DGXs, not in this repo): timestamp granularity, tmp+replace discipline,
  and clock discipline there are assumed from in-repo writers and fixtures.
- `peer_sync.sh` transport semantics for `snapshot_at.txt` (assumed verbatim
  carriage, per keeper + `standalone/budget.py` usage).
- Whether `local_merged` actually overlapped peer standalone on 2026-12-26,
  and the exact −2.184h split (needs DGX guard JSONs; the reconciliation
  note's NOT-verified list stands unchanged).
- `tests/test_queue_safeguards_v3.py`'s budget test against the proposal
  (its stale-charge-once contract is covered equivalently by the
  `test_ops_tools.py` budget tests, 3/3 on both guards; the safeguards file
  as a whole was not run against the proposal).
- Anything GPU/worker-side, by task constraint (Mac-only).

## 10. Summary

Verdict APPROVE WITH CHANGES: core `(id, started_at)` + cross-file max is
sound and contract-preserving (39/39 live suites; 31/31 refusals + 3/3 ops
budget tests against the proposal), but namespaced keys defeat dedup for
retried/interrupted overlaps (P3 7.0h, P4b 4.917h = live). Required before
deployment: C1 unified key with within-file sum / across-file max, C2
confirmed/reserved/stale/margin output split with append-only corrections
receipts, C3 future-snapshot fail-closed, C4 stale-once-per-sidecar, C5
negative-duration fail-closed. Torn reads, missing snapshots, three-way
overlap, and max-wins all pass on both guards.

Path: `reviews/20261227_macwindow/BUDGET_REVIEW.md`





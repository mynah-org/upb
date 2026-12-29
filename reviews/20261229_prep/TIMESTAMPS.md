# Track D — Diagnostic timestamps for the G-50Hz known-text DP

Status: **PROVISIONAL** — implemented and unit-tested on synthetic
emissions only (`tests/test_arch_prototypes.py`, Track D section).
No trained verifier exists yet, so no claim below is measured on real
speech or real emissions. Implementation:
`reviews/20261229_arch/g50_dp.py` (`KnownTextDP.timestamps()`).

## What timestamps() returns

`timestamps()` derives segments from the **current best Viterbi
backtrace** occupancy runs of each phone state `2k+1`:

- `timestamps() -> list[Timestamp]` — one segment per **occupied**
  phone, in phone order. A phone the best path skips (zero-duration
  deletion) has **no segment**; callers find omissions by diffing
  `phone_idx` against the target.
- `word_timestamps() -> list[RangeTimestamp] | None` — aggregates over
  `word_ranges`; `None` when no `word_boundaries` were supplied.
- `syllable_timestamps() -> list[RangeTimestamp] | None` — aggregates
  over syllable ranges; **`None` when no syllable segmentation was
  supplied** (documented absence, never a fabricated segmentation).

`syllable_boundaries` (new optional constructor arg, diagnostic only —
it never enters the DP graph, scores or latch) accepts the same two
shapes as word ranges: start indices (`[0, 2]`, word_boundaries
convention) or explicit `(start, end)` phone-index ranges
(`[(0, 2), (2, 3)]`, validated fail-closed). `None`/empty means absent.

`Timestamp` fields: `phone_idx`, `start_sub`, `end_sub` (exclusive),
`start_s`, `end_s`, `committed`, `word_idx`, `syllable_idx`,
`boundary_entropy`, `gap_after_s`, `gap_kind`, plus `duration_sub` /
`duration_s` properties. `RangeTimestamp` fields: `range_idx`,
`start_phone`, `end_phone` (exclusive), `start_sub`, `end_sub`,
`start_s`, `end_s`, `committed`, `boundary_entropy`, `gap_after_s`,
`gap_kind`. A range aggregate spans `[first occupied phone start,
last occupied phone end)` — so it **includes blank subframes between
phones inside the range** (its duration can exceed the sum of member
phone durations). Ranges with no occupied phone are omitted. A range
is committed only if every phone in it has a segment and all are
committed.

Empty before the first frame: `timestamps()` returns `[]`.

## Time base and latency honesty

Times are **emission-subframe indices at 50 Hz**
(`start_s = start_sub / 50`, module constant `SUBFRAME_HZ`), i.e.
position in the emission stream fed to `step()`. They are **not
wall-clock times**. Frontend/decoder/verifier latency offsets (frame
hop accumulation, lookahead, transport) are **caller-side**: this DP
does not model, estimate or subtract any latency, and no field should
be read as an acoustic onset time in the original recording without
that caller-side correction.

## Provisional vs committed contract

- **PROVISIONAL** (`committed=False`): the best path is still inside
  the phone, or has only reached the following blank state `2k+2`.
  Provisional segments **may revise** between `timestamps()` calls as
  more frames arrive (tested: a weak blank-ish stretch first ends a
  phone at subframe 3; later strong frames move the boundary to 9).
- **COMMITTED** (`committed=True`): the best path at some later frame
  has state **`> 2k+2`** — it has exited both the phone and its
  following blank state. Terminal adaptation: the last phone has no
  state beyond the final blank `2L`, so it commits once the path
  reaches the final blank. Committed segments are the stable
  contract: feeding more frames does not change their
  `(phone_idx, start_sub, end_sub)` (asserted in tests).

Caveat kept explicit: committed is a best-path-exit criterion computed
from the current backtrace, not a frozen snapshot — the DP does not
cache it. The stability above is verified on the synthetic regimes in
the tests; a caller needing a hard guarantee should retain the first
committed observation.

Implementation note: `_backtrace_counts()` returns a path whose first
element is the initial state before frame 0 (length `n_frames+1`);
`timestamps()` drops it so index `t` means "state after frame `t`".
(`_word_llrs()` indexes that path directly; that pre-existing
alignment was left untouched by Track D.)

## Pause vs terminal silence

Each segment carries the silence after it up to the next occupied
phone (`gap_after_s`, `gap_kind`):

- `internal_pause` — a next phone segment exists and gap > 0
  subframes (includes ordinary inter-phone blank runs; see limits).
- `none` — the next phone follows immediately (gap 0), or has not
  been occupied yet (gap not yet determined; reported 0.0).
- `terminal` — last target phone: `gap_after_s` is the trailing
  silence observed after its segment up to the current frame
  (0 while it is still running, grows as trailing frames arrive).

## Boundary uncertainty — chosen definition and limits

One definition only, documented as a **PROXY (uncalibrated)**:
`boundary_entropy` is the entropy (nats) of the forward posterior pi
**renormalized over the states straddling the phone's end boundary**
`{2k+1, 2k+2, 2k+3}` (phone, following blank, next phone) evaluated
at the **boundary frame** — the first frame after the segment, or the
last frame seen if the segment runs to the current end. It is `None`
when no posterior mass falls on the straddling states at that frame.
For a range aggregate it is the last occupied phone's value. The DP
retains per-frame pi (`_pi_frames`, like `_bp` for the utterance) to
support this diagnostic.

Limits, explicitly:

- **NOT calibrated.** It is not a probability, not a confidence, and
  not in subframes (despite describing boundary uncertainty). No
  mapping to ±error bars exists until it is measured against real
  emissions with known alignments.
- Sanity-checked only monotonically: on identical structure it is far
  higher for near-flat ambiguous emissions (~0.99 nats on the tested
  boundaries) than for peaked ones (~0.03 nats). That ordering is the
  whole claim.
- It measures posterior spread at one frame, not Viterbi boundary
  stability; a low value does not prove the boundary is correct, and
  a high value does not prove it is wrong.

## Intended uses (future, once real emissions exist)

- **Arabic diagnostics:** per-phone durations from occupied segments
  for geminate/length checks (e.g. is a target geminate realised as
  two occupied bursts separated by its blank, and for how long?) and
  for spotting zero-duration deletions (missing segments).
- **Italian expressive diagnostics:** pause placement/duration stats
  from `internal_pause` gaps and word spans, and terminal-silence
  behaviour after the last phone.
- **Duplex-style consumers:** committed boundaries as boundary events
  (a phone boundary is only announced once committed, never revised
  afterwards in the tested regimes), with provisional segments
  available as early, retractable estimates.

## Explicit non-claims

- Not phonetic segmentation ground truth: segments are best-path
  occupancy in a known-text lattice, not independent acoustic
  segmentation, and identity of OOV slots is still not certified
  (existing `success_label` downgrade applies unchanged).
- `internal_pause` does **not** by itself prove a prosodic/phrase
  pause: ordinary blank runs between any two phones are flagged the
  same way; consumers must threshold duration/context themselves.
- Durations are emission-stream durations, not wall-clock durations
  (latency offsets are caller-side, above).
- `boundary_entropy` is uncalibrated until evaluated on real
  emissions; do not threshold it as a reject rule yet.
- Syllable output is absent (`None`) unless a segmentation is
  supplied; the DP invents none.
- Nothing here is measured on real speech: all evidence is synthetic
  unit tests (8 new tests: planted spans, committed flip + stability,
  provisional revision, pause/terminal/direct gaps, uncertainty
  ordering, word and syllable aggregation incl. absent-syllable
  `None`). Full file: 24 passed.

## Verification

```
python3 -m pytest -q tests/test_arch_prototypes.py
# 24 passed (16 pre-existing + 8 Track D)
```

Not verified: real-emission accuracy, calibration of
`boundary_entropy`, behaviour on long utterances (per-frame pi/_bp
retention is unbounded, like the existing `_bp`), and any
wall-clock alignment through a real frontend.

Adversarial read-only review of the five fixes — tracing each changed path for remaining fail-open routes and checking whether its tests would actually catch a regression.

Budget guards and the French specs look substantially tightened; now checking the moved French seed, the second spec set, EOS replay, and the paired statistics for gaps the new tests don't cover.

Found a likely fail-open in the guard itself — started-but-unfinished entries are reported yet counted as zero and don't block admission. Now probing snapshot handling and whether a stale peer timestamp can be refreshed.

The EOS code clamps traces shorter than the end-of-speech frame and handles empty traces as negative trailing frames. Now examining the N2 plan test and the readout chain's DONE logic.

# Read-only implementation review — fixes of 13 December

Static review only; nothing modified and no tests were executed in this snapshot. “Would fail without the fix” below is therefore a branch-by-branch counterfactual, not a reported test run.

## Findings, most severe first

### 1. CONFIRMED DEFECT — Q1: the wrapper is fail-closed, but `budget_guard` itself still counts several histories as zero

**Closes:** for the standalone wrapper path, negative/NaN/infinite estimates are refused (`standalone/budget.py:51-53`), both local queues must parse as lists (`standalone/budget.py:61-65`), the peer standalone queue has no shell fallback and must parse as a list (`standalone/budget.py:69-73`), and `standalone/guards.sh:12-13` propagates any refusal. Missing local standalone, peer `rc!=0`/empty/HTML/`{}`, and bad estimates are covered by `tests/test_budget_fail_closed.py:34-59`.

**Leaves open:**

- A non-list peer *campaign* snapshot is counted as zero. `standalone/budget.py:76` passes that file unparsed to the guard; `experiments/r9/v3/budget_guard.py:40-43` iterates a dict’s keys or a string’s characters and skips every non-dict, returning `(0, {}, [])`. A fresh `snapshot_at.txt` beside `{}` therefore admits. The test’s non-list case (`tests/test_budget_fail_closed.py:55-59`) writes `{}` only to the *local campaign* file, which the wrapper parses.
- Started-but-unfinished attempts are counted as zero and do not block admission. Non-`RUNNING` entries with `started_at` and no `finished_at` go to `odd` (`budget_guard.py:45-52`), are copied to the report (`budget_guard.py:109-110`), but `ok` at `budget_guard.py:113` ignores `odd_all`. Counted entries with no `started_at`, incomplete `history` attempts (`budget_guard.py:59-60`), and negative durations clamped to zero (`budget_guard.py:48,50,57,60`) are likewise silent zeros, whereas malformed timestamps that raise are fail-closed via `budget_guard.py:61-62,106-107`.
- Direct guard use remains open: `budget_guard.py:83` converts the estimate with `float()` and never rejects negative/`-inf` (NaN/`+inf` happen to fail the comparison at line 113). The wrapper blocks this, but the guard’s own CLI at line 20 does not.

**Test sensitivity:** the wrapper tests would fail on the pre-fix wrapper (the no-`echo`/`||` assertion, missing-queue and estimate-`SystemExit` cases). They would not fail for any of the three residual paths: there is no direct-guard, peer-campaign-non-list, or started-without-finish test.

### 2. CONFIRMED DEFECT — Q4: the default paired path and `regress.py`’s effect path can still PASS over hidden missingness

**Closes:** with `missing="attempted"` and a bound, balanced missingness is blocked (`stit/src/stit/paired.py:134-135,141-143`), and the unit-based rule of three closes the duplicated-unchanged counterexample for binary values (`paired.py:109-116`).

**Leaves open:**

- The default is still `missing="excess"` (`paired.py:91`), under which balanced missingness passes; the new test explicitly enshrines that (`stit/tests/test_paired.py:96-98`, “the default guard is unchanged”). The fix is therefore opt-in for every caller.
- `unknown_bound=None` with `missing="attempted"` falls through both guards at `paired.py:141,144` to PASS at line 147.
- In `stit/src/stit/regress.py`, `_effect` ignores the compare verdict, `attempted_population_upper`, and minimum evidence entirely: an interval wholly below `-margin` returns `OUT_PASS` (`regress.py:416-433`, routed at `regress.py:446-447`). `_paired` itself (`regress.py:403-413`) correctly delegates to the compare verdict, but the suite construction that would have to forward `missing="attempted"` is not in this snapshot; the compare dicts visible in `regress.py:99-100,297-300` carry no `missing` field.

**Test sensitivity:** the balanced-missingness and duplicate-unit tests (`test_paired.py:75-101`) would fail without the rule-of-three/`attempted` branches. No test in the snapshot covers `_effect` with missingness or below-minimum evidence, and the default-PASS behaviour is asserted, so changing the default would break the test as written.

### 3. CONFIRMED DEFECT — Q4: `attempted_population_upper` is not a valid general upper bound

**Closes:** the equal-unit-size binary counterexample in `test_paired.py:92-101` (200 singleton units + 10 + 10 unknowns): there, `0.015·200/220 + 20/220 ≈ 0.105`, correctly above a 0.02 margin.

**Leaves open:** `paired.py:135` computes `hi·used/N + unknown/N·unknown_bound`, but `hi` bounds the mean over *units* (each unit weighted equally in `unit_differences`/`t_interval`), while `used/N` weights by *items*. With unequal items per unit these differ arbitrarily: one unit of 1000 items at +1 and 99 singleton units at −1 give a unit-mean interval upper bound of about −0.94 and an “attempted upper” of −0.94, while the true item-population mean is +0.82. Separately, the default `unknown_bound=1.0` (`paired.py:90`) is only valid if the largest possible per-item worsening really is 1; for uncapped numeric values (PER-type scores, 0–100 scores) a missing pair can worsen by more. With `higher_is_worse=False` the orientation is right only because `hi` is already flipped (`paired.py:45-46`) and only if the caller supplies the flipped range width as `unknown_bound` — no test covers flipped direction with missingness.

**Test sensitivity:** all new tests use singleton binary units; the unequal-size and unbounded-numeric failures would not be caught.

### 4. CONFIRMED DEFECT — Q3: EOS replay clamps short/empty traces into plausible-looking numbers, and `complete` does not notice

**Closes:** duplicate traces are refused (`experiments/nc1/eos_trace_summary.py:102-104`), rounding ambiguity at the threshold is counted (`eos_trace_summary.py:42-44`), the default replay is accounted per item (`eos_trace_summary.py:61-66`), and join incompleteness is flagged (`eos_trace_summary.py:111-113`). The three new tests would fail without those pieces (`tests/test_nc1_eos_trace_summary.py:44-81`).

**Leaves open:**

- If the trace is shorter than the end-of-speech frame, `e = max(0, min(end_frame, n-1))` (`eos_trace_summary.py:33`) silently clamps to the last frame: a generation measured as truncated becomes `frames_to_stop = 0`, perfectly “at the end”, and sweep classifications are made against the clamped frame. An empty trace gives `frames_to_stop = -1` (`eos_trace_summary.py:37`), which is averaged into trailing seconds at line 53. Neither case produces a flag, and `complete` (lines 111-113) only reflects missing joins — not clamping, empty traces, replay mismatches, or ambiguous items, whose face-value sweep counts are still reported unbounded (line 57-58 vs. the ambiguity count).
- Duplicate refusal is only for traces: duplicate manifest rows and duplicate observations silently overwrite (`eos_trace_summary.py:81-87,92`), unlike the trace check.
- Threshold-exactly-equal handling itself (`v > th` strict, `abs(v-th) <= 0.00051` over pre-stop frames, lines 40-44) is correct for three-decimal saved values; the residual issue is that ambiguous items remain in the counts rather than being bounded or excluded.

**Test sensitivity:** no test has `end_frame >= n`, an empty trace, or duplicate manifest/observation rows; those defects pass the suite as written.

### 5. CONFIRMED DEFECT (conditional) — Q5: readout can end DONE on stale local files, and expected-file generation can fail silently

**Closes:** the wait is correct. `readout_arms.sh:28-33` requires both specs final, and `experiments/nc1/queue_final.py:32-33` returns 2 (wait, then fail at the limit) for an empty listing or any spec entry missing from it; failed entries are noted at `readout_arms.sh:34-35`. For Kabyle panels, the expected arm/panel list from both specs (`queue_final.py:45-52`) is checked at `readout_arms.sh:44-51`.

**Leaves open:** passing SPEC_A as an already-final block and SPEC_B as the peer’s new block therefore waits correctly for B — it cannot DONE while B’s entries are absent or non-final. It *can* DONE without B’s current generations when:

- the local file checked at `readout_arms.sh:47-48` (`-s` only, no freshness/provenance, no pre-clean) already exists for that arm/panel from an earlier readout or from SPEC_A, while the current peer file was not fetched or superseded; or
- the generation is omitted from `--expected`: `queue_final.py:19,49-51` only recognises `gen/read/gen-lang/preserve`, and `readout_arms.sh:51` runs `--expected` in a process substitution whose failure status is never checked, so an unmapped step or a malformed `args` list silently yields no check for that entry.

For a French peer block the failure direction is safe but wrong: `fr*` panels hit `readout_arms.sh:49` (“not read by this chain”) and the chain FAILEDs even if complete — the owed French readout is still absent.

**Test sensitivity:** there are no `queue_final`/readout tests in this snapshot, so none of this would fail a test.

### 6. GAP — Q1: simultaneous admission and shared-snapshot freshness remain open (acknowledged in code, not closed)

`budget_guard.py:17-18` states the race itself: two workers passing inside one synchronisation interval do not see each other’s new stage, and the 0.5 h peer margin (`budget_guard.py:9-10`) does not cover two fresh admissions near the ceiling. The stale charge (`budget_guard.py:103-104`) only bites after 20 minutes, and a future `snapshot_at.txt` is clamped to age 0 (lines 101-103). Additionally, `standalone/budget.py:75` writes its fresh peer-standalone timestamp to `guard/peer/snapshot_at.txt`; if the synchronised peer-campaign snapshot shares that directory in the real layout, this overwrites the campaign snapshot time and makes a stale campaign queue look fresh (the test’s separate directories and far-future timestamp at `test_budget_fail_closed.py:16` mask this). No concurrency, stale-snapshot, or shared-directory test exists.

### 7. GAP — Q2: the three named specs are correct on inspection, but `entries.py` and its tests do not enforce the properties that make them correct

**Closes:** `$HOME/` is expanded in env values as well as args, and any remaining `$` is refused (`experiments/nc1/entries.py:20-28`); the env and real-F2-spec tests (`tests/test_nc1_entries_env.py:18-35`) would fail on the pre-fix code.

**On the named specs (manual check of all entries):** every `$` is a leading `$HOME/` in an arg or env value; all 11 EMA arms across the three files carry `UPB_GEN_WEIGHTS=ema`; dependencies resolve inside each spec (including `PXZS4-TRAIN → PXZS3-TRAIN` in `spec_w2_c1b.json:394-396`); and no two entries share the same `(arm, panel)` — shared arm names occur only across distinct panels/steps (train vs. generations vs. preserve), which is the intended layout.

**Leaves open:** `entries.py` validates none of: dependency existence (only `qadd.py:22-25` catches unknown deps at queue-add time, and its duplicate check at `qadd.py:19-22` misses duplicates *within* the incoming batch), duplicate entry ids or `(arm, panel)` pairs, EMA-arm/env pairing, self-dependencies, or a finite non-negative `gpu_h` (a bad estimate is only caught downstream by the budget wrapper). The test renders only `spec_w1_f2.json` (line 32), not `f2b`/`c1b`, and asserts none of the EMA/dependency/shared-arm properties, so a spec edit breaking them would still pass.

**`spec_w2_f2b.json` vs. the first seed:** no recipe difference was found beyond seed (`20261210` vs `20261209`), arm/id/tag prefixes, the anchor path (`…/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt`, `spec_w2_f2b.json:10`, vs. `…/runs/W2-HYBRID/train/checkpoint_008000.pt` in `spec_w1_f2.json:10`), and the absence of a dependency on the first seed’s training (its head entry has no `depends`, mirroring the first seed; in `spec_w1_f2.json:220-222` the same seed depended on `FX3-TRAIN`). Train args, env, panels (raw 500/1000/2000/4000, EMA 2000/4000, preserve 2k/4k + EMA 4k), `gpu_h`, and timeouts are otherwise identical. The claimed hash-equality of the relocated anchor cannot be assessed from this snapshot.

### 8. GAP — Q1/Q5 tests: mock fidelity and plan-coverage limits

- **Budget mock:** `test_budget_fail_closed.py:22-25` replaces `subprocess.run` wholesale, ignoring `timeout`/`capture_output` kwargs and never executing the remote command. The peer-refusal sub-cases therefore test the local parser, not ssh/`cat` behaviour; only the textual assertion at line 31 ties the mock to the real fallback. As a suite it would fail pre-fix, but the peer sub-cases alone would not have proven the remote-fallback regression.
- **Budget coverage gaps:** no missing local *campaign* queue case (only standalone, lines 41-45), no peer-campaign non-list/missing-snapshot case, no direct-guard estimate case, and `estimate="abc"` would raise `ValueError` rather than the asserted `SystemExit` (`budget.py:51`) — still refused by `guards.sh`, but a different contract than the tests imply.
- **Plan coverage:** `plan_n2.json:72` does add `A0b-EMA`. The test (`tests/test_nc1_plan_n2_coverage.py:10-21`) only checks generated-minus-plan emptiness for `step=="gen"`, panel at `args[2]`, arms ending `-EMA`; it does not verify the arm’s `has: ["A"]`, plan/spec equality, or arms arriving via `read`/`gen-lang`/raw steps. It would fail if `A0b-EMA` were removed from the plan (in a tree containing the N2 specs; see “could NOT assess”).

### 9. NOTE — smaller residual items

- Q4: within-unit cancellation is reported (`paired.py:116`) but does not affect the verdict; at a margin above `3/units` a fully churned panel still passes. Zero-variance numeric samples collapse the t-interval to a point (`paired.py:75-85`) and can PASS on `min_units` alone.
- Q1: a zero estimate with all histories empty admits even with no authorisation file (`budget_guard.py:76-77,113`); CPU-only entries use `gpu_h: 0` by design in the specs, so zero-cost work is not separated from a mislabelled GPU stage.
- Q3: sweep items stopping 1–2 frames early are counted in “trailing of the others” with negative frames (`eos_trace_summary.py:41,57`), slightly lowering mean trailing time; `end_frame` rounding (`eos_trace_summary.py:87`) carries no uncertainty band.

## MUST FIX

1. **Q1:** make `budget_guard.hours` refuse non-list queues and any counted entry with a start and no finish (including incomplete history attempts and negative durations), and validate the estimate in the guard itself; add direct-guard tests for the peer-campaign-non-list and started-without-finish cases.
2. **Q4:** make `missing="attempted"` the default for margin verdicts, refuse (INCONCLUSIVE) when `unknown_bound is None`, and make `regress._effect` honour the compare verdict, attempted-population bound, and minimum evidence.
3. **Q4:** redefine `attempted_population_upper` on a consistent population (item-weighted bound computed from item-level data, or unit-population upper without the `used/N` rescaling), and require an explicit finite `unknown_bound` for numeric kinds instead of defaulting to 1.0.
4. **Q3:** refuse or flag traces with `end_frame >= n` and empty traces, include clamp/ambiguity/replay mismatch in `complete`, refuse duplicate manifest/observation keys, and bound or exclude ambiguous items in the sweep.
5. **Q5:** check expected files with provenance (delete or hash/mtime-bind the local token files per chain, verify against the peer PASS entries), propagate `--expected` failures out of the process substitution, and treat unmapped generation steps as FAILED rather than omitted; add the French `fr*` panel handling.
6. **Q1:** close the simultaneous-admission race in code (serialised admission or reservation of both workers’ in-flight estimates near the ceiling), refuse future snapshot timestamps, and give the peer standalone and peer campaign snapshots separate `snapshot_at.txt` files.

## SHOULD FIX

- Enforce in `entries.py` (with tests rendering all three night specs): duplicate ids and `(arm, panel)` pairs, dependency existence, EMA-arm ⇔ `UPB_GEN_WEIGHTS=ema`, and finite non-negative `gpu_h`; fix the intra-batch duplicate check in `qadd.py`.
- Strengthen `test_nc1_plan_n2_coverage.py` to plan/spec equality including each arm’s `has` capabilities and all generation step kinds.
- Make the budget test exercise the real ssh command path (or assert the full command contract), and add cases for missing campaign queue, peer-campaign non-list, missing/stale/future snapshot, invalid ceiling file, and concurrent admission.
- Separate zero-cost inquiries from GPU estimates in the budget path; use per-call temporary names in `budget.py:67,74` to avoid concurrent same-worker races.
- In EOS summary, exclude or separately report ambiguous items and the 1–2-frames-early negative trailing contributions.
- In `paired.py`, let the within-unit churn count and zero-variance degeneracy demote a would-be PASS to INCONCLUSIVE, or document them as non-deciding diagnostics.

## Could NOT assess

- **Execution:** no test was run and pre-fix code is not in this snapshot, so all fail-before/pass-after statements are static traces of the asserted branches.
- **Absent files the verdicts depend on:** `collect.sh`, `preserve_score.sh`, `run.sh` and the pinned EOS evaluator (absolute frame convention, countdown semantics), `stit/suite.py` (whether regress compare dicts forward `missing="attempted"`), `verdicts.py` (whether `A0b-EMA` in the plan binds to the actual table naming), and `qstat.py` (whether final entries remain listed).
- **`reviews/20261213_n2/specs/` is absent from this snapshot**, so `test_nc1_plan_n2_coverage.py:12-13` (`assert specs`) cannot pass here; its behaviour in the full tree, and the A0b spec details, are unverified.
- **Worker-side facts:** real layout of `UPB_PEER_CAMPAIGN_SNAPSHOT` relative to `guard/peer/` (finding 6), existence/hash-equality of the `FROM-PEER` anchor in `spec_w2_f2b.json`, and whether any fix is actually deployed on the workers.
# D2 receipt — Part A completeness battery (2026-12-23 night, dgx1)

Battery: `d2_calib_battery.py` sha `c50a21a0…` (extended with
DROP_LAST1/2 defects per Neon night Q2), pool `replay_pvdeespt_trim`
PT rows (196), lv60 `ae45363b…`, STIT pin current. Output
`d2_calib_out.json` on dgx1.

## Verdict: LOCK_FAILED (no_feasible_tau), as preregistered

Lock rule (unchanged): tau on battery classes only; predict complete
iff p_complete >= tau (abstain = not complete); feasible iff
complete-recall >= 0.90 over attempted positives AND false-complete
<= 0.10 over pooled defects (TRUNC_ONLY_30, DROP_LAST1/2, WRONG_FINAL),
min n=20 each. No tau satisfies both.

Root causes, in order of impact:

1. **Row-level mapping abstention: 138/196 rows (70%)** abstain_mapping
   (map_phones unmapped/dropped/collapsed anywhere in the row kills
   the whole row). With abstain = not-complete, recall over attempted
   positives is capped at 58/196 = 0.30 before any threshold. This is
   the same 138-row set as the §69c sweep's align_abstain count.
2. **DROP_LAST1 is intrinsically weak**: on the 58 measured rows,
   separation AUC (complete vs DROP_LAST1) is 0.715 by p_complete
   (0.700 expected_missing, 0.717 margin_raw). Medians: complete
   p_complete 0.93 (Q1 0.187 — real-speech posterior is bimodal),
   DROP_LAST1 0.37. One-phone omission is only weakly identified by
   tail posteriors at 20 ms frames.
3. Measured-row separations for the other defects are strong:
   TRUNC_ONLY_30 AUC 0.999 (median p_complete 0.0), DROP_LAST2 0.890
   (0.0006), WRONG_FINAL 0.907 (0.0007). LAST1/LAST2 controls behave
   as designed (complete-rates high: shortened reference is complete
   for itself; AUC < 0.5 confirms they are not defects under
   p_complete).

Descriptive best-Youden tau (battery, attempted denominators):
tau=0.122, recall 0.235, pooled false-complete 0.056
(DROP_LAST false-complete 0.102). NOT a lock; recorded for diagnosis.

## Consequences

- No tau is locked; D3 oracle must not run (its script refuses without
  LOCKED — correct behaviour). Part A autopsy has no calibrated
  completeness measurer yet.
- The failure is a *battery/denominator* failure, not evidence that
  EOSDUMP rows are complete or incomplete. Previous Part A 0/23
  remains invalid (different measurer, superseded reasons).

## Amendment path (requires Neon re-consultation before any relock)

Proposed, NOT applied: (a) lock over measured rows with coverage
reported separately (58/196 = 30% row coverage; Part A rates then
carry missing-item bounds per project rule); (b) scope the defect
pool to omissions >= 2 phones + trunc + wrong-final, with DROP_LAST1
sensitivity (AUC 0.715) reported as a known blind class rather than
pooled into the lock gate; (c) recall/false-complete gates unchanged.
Gate-shopping risk is mitigated by: gates unchanged, denominator
definition and defect scoping decided with Neon blind to EOSDUMP
rows (still unread by any selection), and both denominators reported
in every downstream rate.

## Diagnostic + v2 (2026-12-23 night, after Neon amendment review)

Neon REJECTED the measured-denominator/DROP_LAST1-exclusion amendment
(30% coverage bounds + non-MCAR abstention; predicted re-lock failure).
Its 1-hour diagnostic recommendation found the actual root cause:

- **Census (worker, pin map_phones over all 196 PT rows)**: the ONLY
  unmapped phone is U+028A U+0303 (nasalised small capital U):
  273 occurrences, present in exactly the 138 abstained rows.
  No dropped/collapsed phones. Measured vs abstained duration medians
  13.78s vs 14.27s, phone-count medians 118.5 vs 134.5 (mild length
  bias, not the dominant effect).
- lv60 vocab contains the oral counterpart U+028A (id 29).

Battery v2 (`c50a21a0…` -> v2 sha recorded in git): identical gates,
defects (DROP_LAST1 stays pooled), denominators (attempted, abstain =
not-complete); single change = declared equiv rule
{U+028A U+0303 -> U+028A} in map_phones, recorded in meta
(`battery_version: 2`, `map_equiv`). Pin equiv semantics smoke-verified
on the worker (ids [29,9,29], owner preserved). v1 remains the
permanent LOCK_FAILED record; v2 reruns the unchanged lock rule.
If v2 also fails, the next instrument step per Neon Q4 is a PT-native
pure-CTC model inside the same verify machinery (transcript targets;
pool transcript coverage is itself limited — see WORDS_COVERAGE).

## v2/v3 (2026-12-23 night): equiv rewrite was self-abstaining

v2 output reproduced v1 exactly (58 measured): pin `map_phones`
records equiv rewrites in its `collapsed` audit list, and v2 abstained
on any collapsed entry — the declared fix abstained on itself.
Census with equiv active: collapsed rows = the same 138; entries are
273x [U+028A U+0303 -> U+028A, 'equiv'] plus 12x 'unlength' rewrites.
v3 abstains only on collapsed entries that are not the declared
equiv rewrite (dedupe/unlength still abstain). Mapping-only census
on the worker under v3 rules: **185/196 rows measurable (94.4%)**,
11 abstained. v3 battery launched with gates/defects/denominators
unchanged; verdict seals the D2 outcome (see v3 result appended
when the run completes).

## v3 result (2026-12-23 night): LOCK_FAILED — instrument ceiling

Battery v3 complete (185/196 measured, 11 abstain_mapping; equiv rule
works as designed). Lock: **LOCK_FAILED, reason `no_feasible_tau`**
(0 of 912 candidate tau feasible). At the descriptive best-Youden
tau = 0.0911: recall (COMPLETE_REAL) 0.735 (< 0.90 gate), pooled
false-complete 0.190 (> 0.10 gate). Per defect at that tau:
TRUNC_ONLY_30 0.000, WRONG_FINAL 0.056, DROP_LAST2 0.143,
**DROP_LAST1 0.561** (median p_complete 0.333) — a single missing
final phone is mostly invisible to the lv60 posterior. Controls
LAST1/LAST2 complete rates 0.776/0.806 show the same ~0.73-0.81
ceiling on real PT speech: the instrument, not the protocol, binds.
This is the failure mode Neon Q4 predicted. v1/v2/v3 all stand as
the LOCK_FAILED record; gates and denominators were never moved.

Consequence: D3 oracle does NOT fire (its precondition is a LOCKED
battery). Next instrument step per the design note: a PT-native
pure-CTC recognizer inside the same verify machinery, or a
wildcard-tail scoring variant — to be chosen with Neon. Pool
transcript coverage for PT-native calibration is itself limited
(words[] re-join covers 3/196 of the gold panel rows; see
WORDS_COVERAGE_RECEIPT).

## Phase-0 autopsy + pool audit (2026-12-23 night, Neon F-pre)

Neon High review (`neon_d2next/`: PROMPT.md, ANSWER_RAW.txt,
RECONCILIATION.md): PROCEED-WITH-CHANGES. Before any GPU: (0) autopsy
v3 errors, (0b) audit the PT pool for the Option-A training corpus.
Executed tonight on dgx1 CPU (`d2_autopsy2.py`, STIT pin tokenization
via `stit.ctc_tail.expected_phones`):

- **REAL false-negatives 41/185 (22.2%)** at the descriptive tau, by
  last-phone class: nasal_vowel 6/7 (86%), nasal_glide 4/5, liquid_
  rhotic 6/19, oral_vowel 20/113 (17.7%), obstruent 5/41 (12.2%).
  Last-phone inventory is dominated by reduced vowels: ɐ 51, ʊ 39,
  ɨ 17 (107/185), ʃ 41, ɹ 16, ʊ̃ 7.
- **DROP_LAST1 false-completes 110/185 (59.5%)**: oral_vowel 75/113
  (66%), obstruent 24/41 (58.5%), liquid_rhotic 9/19, nasal_vowel
  1/7, nasal_glide 1/5. The reduced-vowel final class is both the
  majority of lasts and the least identifiable — consistent with
  Neon's sub-frame/elision analysis (PT final reduced vowels
  0-60 ms vs 80 ms Mimi frames; canonical G2P emits phones speakers
  routinely reduce/delete). Excised durations are not stored in the
  v3 output, so duration stratification remains an open measurement.
- **Prefix drift**: 28/185 items have REAL < tau <= LAST2 (median
  133 phones): full-sequence fit fails where tail-only fit succeeds
  on long items. The verify formulation itself loses recall on long
  utterances independent of the recognizer.
- **Pool audit (decisive)**: the replay pool's PT slice IS the battery
  — 196 rows, 0.79 h, 28 speakers, no text field. Zero disjoint
  training data exists in-pool. Neon preconditions for Option A
  (>=1.5 h clean, speaker+text disjoint from the 196 battery items)
  are NOT met in-pool; an external licence-clean PT corpus processed
  through the UPB IPA frontend is required. Cached backbones on dgx1:
  XLSR-53 per-language snapshots only (no PT, no MMS/XLS-R-300M) —
  a multilingual backbone download is part of the work package.

Agreed next instrument step (see D2B_DESIGN_NOTE.md): PT-native CTC
head on a frozen multilingual SSL backbone, UPB-exact PT IPA
inventory, strict speaker+text disjoint partitions, unchanged v3
lock rule as the test. Abandonment criteria and the possible v4
contract (per-tier gates, stratified DROP_LAST1, babble/repeat leg)
are pre-registered in the design note, not retrofitted.

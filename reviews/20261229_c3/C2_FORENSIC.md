# C2 forensic audit — kill-(i) free-running progress measurement (2026-12-29)

Role: C2 forensic auditor. Mac-only, read-only. No SSH/network/GPU used.
Artifacts read (all local): `reviews/20261229_night/stage0/c2_auc.py`,
`build_c2_pool.py`, `C2_READOUT_RECEIPT.md`, `c2_auc.json`,
`C2POOL_RECEIPT.md`, `SHOOTOUT_PREREG.md`, `TRACKA_RECEIPT.md`,
`C2_ARMS_RECEIPT.md`, `LABEL_SMOKE_RECEIPT.md`, `build_c2cap_entry.py`,
`s0gate3_gen.py`, `build_progress_labels.py`, `c2_battery.json`,
`TORTURE_SPEC.md`, `upbn/progress_labels.py`, `upbn/objective3.py`
(C2 block), `upbn/train.py` (collate/assemble). STIT `ctc_tail`
semantics were read from an exported copy under
`reviews/20261221_trackc_review/export/.../stit_06ba2d8/src/stit/ctc_tail.py`
— the worker-pinned STIT tree is not on this machine, so statements
about `viterbi_states` internals are inferred from that export and
marked as such; everything else is measured from the files above.

Scope question: the readout claims kill-(i) is *measured* — head MAE
0.039 vs clock 0.144 on 83/94 items, "the representation IS present
free-running" (`C2_READOUT_RECEIPT.md:20-28`). This audit asks what
that number is actually made of. Kill-(ii) (trail>2s CI includes 0)
does not depend on any finding below and stands regardless
(`C2_READOUT_RECEIPT.md:17-18`).

## Verdict table

| # | Question | Verdict |
|---|----------|---------|
| 1 | Independence from elapsed time / final duration | RISK |
| 2 | Realized vs expected (forced CTC completion) | DEFECT |
| 3 | Detection coverage (skips, omissions, repeats, babble, premature stop, pauses, quiet finals) | DEFECT |
| 4 | MAE drivers (weighting, dilution, exclusions) | RISK |
| 5 | AUC saturation at 1.0 | DEFECT (endpoint design; receipt acknowledges) |
| 6 | Speaker/text disjointness train vs battery | UNVERIFIABLE from local artifacts |
| 7 | CTC label reliability by language | RISK |
| 8 | Selection bias (excluded items/phones) | RISK |
| 9 | Circularity (same pipeline train targets and eval gt) | RISK |
| 10 | Temporal leakage / causality / CFG distribution | OK (with minor risks noted) |
| 11 | Torture-11 content cuts adjudicable locally | UNVERIFIABLE — BLOCKED-by-artifacts |

Headlines that survive this audit: the frame-start label semantics are
correct (Q10), the labels fail closed (Q2/Q7 mechanics), the heads
really do linearly expose CTC-defined realized progress from
free-running `z_cond` far better than a reference-duration clock
(Q1/Q9 narrow reading), and the receipt does not overclaim stop
authority (`SHOOTOUT_PREREG.md:69-71`, `C2_READOUT_RECEIPT.md:26-31`).
What does not survive: any reading of MAE 0.039 / AUC 1.0 as evidence
about *content* completeness (skipped/repeated/wrong words), about
premature-stop safety, or about the torture-cut items.

---

## Q1. Independence: remaining-content vs elapsed time / final duration — RISK

What is clean (measured):

- Ground truth is normalized by the *target* phone count, never by
  generated duration: `remaining_fraction` divides by `n_targets`
  (`upbn/progress_labels.py:58`), and `c2_auc.py:74` passes
  `len(phones)` from the item's target IPA (`c2_auc.py:64-65`). No
  code path normalizes by generated wav length; `T` truncation
  (`c2_auc.py:77`) only trims the comparison window. So the specific
  future-information channel "gt normalized by realized duration"
  does not exist.
- The clock baseline does not use generated duration either:
  `t_ref` comes from the panel reference duration
  (`c2_auc.py:78`, comment `c2_auc.py:6-7`), and `clock_rem` is a
  pure function of frame index (`c2_auc.py:79`). The identity of
  `item["duration"]` as the reference-recording duration is asserted
  by the code comment and consistent with `ref_duration_s` in
  `c2_battery.json`; the manifest itself (`man_batt94.jsonl`) lives
  only on the worker (`build_c2cap_entry.py:23`), so that identity is
  UNVERIFIABLE locally beyond the comment.

The risks:

1. **The clock is not deployable and is handicapped.** A reference
   duration exists only because each panel item has a reference
   recording. A deployable duration prior must be predicted from
   text (e.g. phones × median sec/phone). Worse, generated durations
   run systematically short (A1 median `dur_ratio` 0.86 in
   `c2_battery.json` summary), so a clock scaled to reference
   duration lags realized progress by roughly that pace mismatch on
   every item — a large part of `mae_clock` median 0.144 is pace
   mismatch, not "elapsed time carries no information". An oracle
   clock scaled to *generated* duration would be leaked future
   information and would score far better. The reported comparison
   therefore sits between two honest baselines and matches neither.
   Beating this clock proves the head tracks realized pace from
   `z_cond`; it does not quantify head-vs-elapsed-time information
   in any deployable sense.
2. **Shared trajectory, shared seed.** Head input `z_cond[t]` and the
   CTC ground truth are two readings of the *same* generated
   trajectory: `z_cond` is recorded in the generation loop
   (`c2_auc.py:57-58` consumes the capture npz; `s0gate3_gen.py:227`
   records row-0 `z` per step; `build_c2cap_entry.py:23-25` fixes
   seed 11, cfg 2), and the wav is the decode of the latents that
   loop produced (`s0gate3_gen.py:241-247`). If the generation runs
   slow, repeats, or drifts, both the head (reading the drifted
   history) and the forced alignment (reading the drifted audio)
   move together. MAE is agreement between two downstream views of
   one trajectory, not independent confirmation against the script.
   This is the intended "realized progress" estimand, but the
   readout sentence "far better than elapsed-time"
   (`C2_READOUT_RECEIPT.md:22-24`) invites the stronger reading.
3. **Ground truth is offline/non-causal by construction.** Viterbi
   alignment is a global optimum over the whole wav
   (`c2_auc.py:68-70`); `gt[t]` therefore depends on audio after t
   (e.g. a phone first realized late is retrospectively placed).
   The head must predict this offline-smoothed quantity causally.
   That is a legitimate task definition — labels are built the same
   way in training (`build_c2_pool.py:100-107`) — but "remaining
   content" in the gt is not a causal realized-evidence stream; it
   is an offline annotation. Independence from *final duration*
   holds for the denominator (target phones), not for the alignment
   boundaries.

LAN fix: report three baselines side by side — (a) reference-duration
clock (current, labelled non-deployable panel prior), (b) text-length
duration prior fitted on the training pools (deployable), (c) oracle
generated-duration clock (labelled leaked upper bound). Reword the
claim to "head tracks CTC-defined realized progress better than a
reference-duration clock".

## Q2. Realized vs expected: forced alignment always completes — DEFECT

Evidence:

- `viterbi_states` returns the best path that *ends at the last
  target* (exported STIT copy, `ctc_tail.py:115-146`: terminal state
  `S-1` or `S-2` chosen at the last frame) or `None` if infeasible.
  There is no "stop early" outcome.
- `consumed_counts` then *requires* `out[-1] == n_targets`
  (`upbn/progress_labels.py:46-47`); incomplete alignments raise
  `ValueError`. In the AUC script that raise (and every other
  failure) is a silent `continue` (`c2_auc.py:71-76`); in the pool
  builder it is a counted reject (`build_c2_pool.py:103-109`).
- The path score / fit is never computed in either script: logits
  `lp` are produced (`c2_auc.py:69`, `build_c2_pool.py:101`) and
  consumed only by argmax-path extraction. No margin against the
  free decode, no per-frame fit, no "this audio does not say these
  words" quantity exists anywhere in the evaluation.

Consequences, case by case:

- **Omitted word / wrong words of similar length:** the target
  phones are laid over whatever audio exists, in order. Consumed
  fraction still saturates to 1.0 and gt remaining still reaches 0.
  The evaluation cannot distinguish "said the target" from "said
  something phone-shaped for about as long".
- **Terminal omission (final word never spoken):** the final phones
  are forced into the last speech-like frames or the tail. gt
  reaches ≤0.05 regardless. This is exactly the `it12428` torture
  failure mode (`TRACKA_RECEIPT.md:116-119`) and this measurement is
  blind to it by construction.
- **Repetition:** consumed counts are monotone (`upbn/progress_labels.py:44-45`
  rejects non-monotone); a repeated phrase stretches the telephone
  assignment over both passes and remaining still decays smoothly.
- **Catastrophically short/broken generation:** if the wav is too
  short for the minimal CTC path, `viterbi_states` returns `None`
  and the item is silently dropped from the AUC population
  (`c2_auc.py:71`). The evaluated population is thus conditioned on
  "the full target could be force-aligned onto the generated wav" —
  a completeness precondition that biases MAE downward and removes
  precisely the worst generations without a trace (no counter is
  written; `c2_auc.json` contains only survivors).

Verdict DEFECT for the realized-evidence interpretation: gt
remaining reaching 0 is a tautology of the estimator, not a
measurement of content completion. The MAE number remains valid as
"head agrees with the forced-alignment annotation where alignment
was feasible".

LAN fix: (1) log every exclusion with a reason code in `c2_auc.py`
(missing npz / missing wav / unmapped / viterbi-None / label-error)
and ship the counts in the json; (2) record a path-fit quantity per
item (e.g. STIT `verify` fit / P(complete) exists in the same
`ctc_tail` module) and report MAE stratified by fit, flagging
forced completions on poor-fit audio; (3) add a free-decode leg
(transcript vs target word recall) as the content-completion
evidence, with the CTC leg demoted to timing annotation.

## Q3. Detection: which failure modes are measured vs assumed — DEFECT

Measured by the current evaluation (`c2_auc.py:82-87`): per-item mean
absolute deviation between head output and CTC annotation over the
compared frames, and a per-item frame-AUC for the suffix event
`gt ≤ 0.05` (`c2_auc.py:81`). Nothing else. Against the required
list:

- **Skipped words:** assumed away. Denominator is target phones and
  the path must consume all of them (Q2); a skipped word is
  invisible. No word-span recall is computed (the builder computes
  `phone_word` at `build_c2_pool.py:94` but the shipped label is the
  phone fraction; `word_remaining` exists in
  `upbn/progress_labels.py:61-77` and is unused by both pool and AUC).
- **Terminal omissions:** assumed away, same mechanism (Q2).
- **Repetitions:** assumed away (monotone consumption, Q2). The
  worst-MAE items are consistent with tail pathology —
  `en__1819...` MAE 0.203 with A1 seed-11 trail 7.44 s and speech
  span 2.48 s of a 9.92 s wav (`c2_battery.json` A1 rows) — but
  `c2_auc.json` stores only aggregates, so even diagnosing *why*
  the head disagrees there (head stays high through silence? gt
  stretched over babble?) is UNVERIFIABLE from local artifacts.
- **Babble tails:** not adjudicated. `yo__2150...` (MAE 0.168,
  trail 8.46 s) shows the head disagrees with CTC somewhere, but
  babble-vs-content truth needs a transcript/bounds leg that does
  not exist here. Note the ending head is scored against CTC-done,
  not against its own training target (acoustic completion,
  Q10), so babble cannot be separated from content-done either.
- **Premature stop (head remaining at stop):** not measured. The
  capture runs native EOS only (threshold -1.0, countdown 1,
  `build_c2cap_entry.py:25`) and the heads had no stop authority
  (`SHOOTOUT_PREREG.md:69-71`). No stop-frame head value, no
  threshold-crossing false-alarm/miss analysis exists in
  `c2_auc.json`. This is the operationally decisive quantity for
  any future head-as-controller use, and it is currently an
  assumption ("representation present-but-unused",
  `C2_READOUT_RECEIPT.md:26-28`), not a measurement.
- **Genuine internal pauses:** not measured as such. Training
  labels hold remaining constant over blank frames
  (`upbn/progress_labels.py:8-9`), so the head is *taught* to hold
  during reference pauses; whether it holds on generated pauses is
  folded invisibly into aggregate MAE. No pause slice, no per-frame
  series stored.
- **Quiet finals:** not measured. No level/RMS conditioning appears
  in `c2_auc.py`; quiet final phones are whatever the XLSR forced
  path does with them (Q7), and the head's behavior there is
  unstratified.

LAN fix: preregister detection endpoints before any controller
variant: head value at native/controller stop frames vs gt
remaining at the same frame (premature-stop rate at stated
thresholds), word-recall from free decode (skips/terminal
omissions), repetition rate from free decode self-repetition,
and slice reporting for pause/quiet items from the torture panel
tags (`TORTURE_SPEC.md` slices). Store per-frame head/gt series
for analyzed items so failures are diagnosable after the fact.

## Q4. MAE drivers: weighting, dilution, exclusions — RISK

Evidence (`c2_auc.py:77-87`, `c2_auc.json` recomputed locally):

- Per-item MAE is a plain mean over `T = min(len(gt), len(head_rem))`
  frames (`c2_auc.py:77,83`); the headline is the *median over items*
  of those means (`c2_auc.py:89-91,104-105`): 0.0389 head, 0.1444
  clock. The T-weighted (pooled) means recomputed from the stored
  per-item `T` and MAE are 0.0496 head / 0.1329 clock over 5,463
  frames — the pooled head number is ~27% worse than the headline
  median, because long items (T up to 137) are disproportionately
  the pathological tails (worst head MAEs: `en__1819...` 0.203,
  `yo__2150...` 0.168, `yo__6252...` 0.104; head loses to clock on
  5/83 items, wins on 78/83). Median-of-means is a defensible
  estimand, but reporting only it flatters the tail behavior that
  is the whole subject of the experiment.
- **Post-completion dilution is unstratified.** After the last phone
  is consumed, gt = 0 frame after frame (frame-start shift,
  `upbn/progress_labels.py:56-58`), and a head trained on D1-clean
  rows trimmed to `speech_end + 0.1 s` (`build_c2_pool.py:82-87`)
  will mostly emit ~0 there. Every post-completion frame is a near-
  free correct zero that dilutes the mean. How much: median trail
  0.34 s ≈ 4 frames on median T=57 (~7%), but p90 trail 2.48 s
  (A1 battery, `C2_READOUT_RECEIPT.md:13`) means the worst items
  carry tens of post-completion frames. No MAE split by gt segment
  (active `0.05 < gt`, late, completed `gt = 0`) is reported, and
  per-frame series are not stored, so the dilution fraction is
  UNVERIFIABLE from local artifacts. Frame 0 is also free
  (`gt[0] = 1` by definition, `upbn/progress_labels.py:57`).
- **Training-side mirror:** pool labels are fitted to exactly
  `n_lat` frames with last-value padding
  (`build_c2_pool.py:64-68,118`), but length mismatch >1 rejects the
  row (`build_c2_pool.py:110-111`) and collate re-checks ±1
  (`upbn/train.py:209-213`), so padding contributes at most ~1
  frame — minor, correctly handled.
- **The excluded 11 (identities verified, reasons inferred).**
  `c2_battery.json` lists 94 manifest items per arm; set difference
  against the 83 `c2_auc.json` rows is exactly 11 items, *all xh*:
  `xh__13585463363392602568`, `xh__1408102477260549636`,
  `xh__14275044547946751111`, `xh__17187310523024845453`,
  `xh__17770115481932376558`, `xh__2489511653504316654`,
  `xh__59976144483832243`, `xh__6533899665574051620`,
  `xh__7001409728238344130`, `xh__7555813308169067964`,
  `xh__9336103486809011078`. Only 1 of 12 xh items survives
  (`xh__2700889777974486773`). The mechanism is almost certainly the
  unmapped-phone `continue` (`c2_auc.py:66-67`) on click phones —
  consistent with the smoke receipt (xh 6/30 aligned,
  `LABEL_SMOKE_RECEIPT.md:15-19`) — but `c2_auc.py` logs no reason
  codes, so per-item attribution is inference from the pattern, not
  a recorded fact. The readout reports "83/94 items"
  (`C2_READOUT_RECEIPT.md:20-21`) without stating the excluded set
  is 11/12 of one language.

LAN fix: report pooled and median MAE; stratify MAE by gt segment
(active / last-5% / post-completion) and by language; emit an
exclusion log with reason codes and item ids in the AUC json;
state the analyzed-population composition next to every headline.

## Q5. AUC saturation at 1.0 — DEFECT (endpoint design)

Recomputed from `c2_auc.json`: `auc_clock == 1.0` on **83/83** items,
`auc_head == 1.0` on 50/83, `auc_ending == 1.0` on 43/83; medians
all 1.0, and the head-minus-clock diff CI is *negative*
([-0.0122, -0.0022], `c2_auc.json:13-16` — the receipt quotes
[-0.012, -0.002] at `C2_READOUT_RECEIPT.md:23-26`).

Why this is forced by construction, not a finding:

1. The positive class is a **suffix**: `done[t] = 1[gt[t] ≤ 0.05]`
   (`c2_auc.py:81`) and gt is a non-increasing step function
   (monotone consumption enforced at `upbn/progress_labels.py:44-45`).
   Every positive frame is later than every negative frame.
2. The clock score `1 - clock_rem = min(t/t_ref, 1)` is
   non-decreasing in t (`c2_auc.py:79,86`). Any score that is
   monotone in frame index therefore separates a suffix perfectly,
   up to ties at the clip. Clock AUC = 1.0 on all 83 items simply
   records that the 95%-consumed point always precedes `t_ref`
   (consistent with median duration ratio 0.86) with no tie mass
   crossing the boundary.
3. The head is near-monotone, so it inherits near-perfect suffix
   separation; its sub-1.0 items are exactly where it is non-
   monotone. Per-item frame AUC thus measures "is the score
   roughly increasing in time on this item" — it removes all
   cross-item calibration, all operating-point content (no
   threshold, no false-alarm rate at a stop decision), and is
   invariant to base rate by construction. A head that emitted
   `remaining = 1 - t/T_generated` (pure elapsed time on the
   realized length) would also score ~1.0 while carrying zero
   content information.

Credit where due: the readout itself declares the AUC
"uninformative as operationalized" (`C2_READOUT_RECEIPT.md:24-26`),
and the preregistered kill-(i) is MAE-based (`SHOOTOUT_PREREG.md:79-80`),
with AUC only secondary (`SHOOTOUT_PREREG.md:77-78`). The defect is
in the endpoint design, not in the receipt's handling of it; the
risk is downstream citation of "AUC 1.0" without the demotion.

LAN fix: drop per-item frame AUC. Replace with streaming
operating-point metrics at preregistered thresholds: stop-decision
false-alarm rate (crossing while gt > 0.05), detection delay after
gt ≤ 0.05, and value calibration across items (pooled, item-
clustered CI). If a ranking metric is wanted, pool frames across
items so calibration counts.

## Q6. Disjointness: AUC items vs C2 training pools — UNVERIFIABLE (speaker/text)

What is verifiable locally:

- Donor pool is Arabic only (`C2POOL_RECEIPT.md:10-12`: seeded
  4000/10074 subset of `ar_donor/R1.jsonl`); the battery has no ar
  items (languages cs/en/hi/it/rw/sw/xh/yo, `c2_battery.json`).
  Donor *language* is disjoint from the AUC population. VERIFIED.
- The replay pool is **not** language-disjoint: the arm command
  filters replay to `--replay-languages en,it,hi,xh,yo,sw,cs,de,es,pt`
  (`build_c2arm_entries.py`, entry cmd), i.e. seven of the eight
  battery languages (all but rw) supervised the heads on reference
  rows. Kill-(i)'s prereg wording is "held-out speakers"
  (`SHOOTOUT_PREREG.md:79-80`), not held-out languages, so this is
  not by itself a violation — but any "unseen language" reading of
  the 0.039 would be wrong for en/it/hi/xh/yo/sw/cs.
- The battery panel is asserted held-out at panel level
  (`TORTURE_SPEC.md:13-14`: preserve panel_test8 is the "held-out
  base", battery94 inside it; sources are test splits). The parent
  checkpoint D3A3000-EMA likewise predates and is independent of
  the head training.

What is not verifiable locally:

- No speaker- or text-level overlap audit between the labeled
  pools (`donor_labeled.jsonl` / `replay_labeled.jsonl`, worker-side
  in `N28C2POOL`, `C2POOL_RECEIPT.md:5-6`) and `man_batt94.jsonl`
  exists in any local receipt. The pool receipt records counts
  and hashes of `speech_bounds`/`progress_labels` only
  (`C2POOL_RECEIPT.md:7-8`; receipt fields in
  `build_c2_pool.py:139-143`);
  the pool manifests, their speaker lists, and the battery
  manifest are all DGX-side. The it battery filenames look like
  MLS speaker_book_utterance ids (`it__10446_10415_000657` style in
  `c2_auc.json`) and the replay pool is MLS-derived
  (`replay_pvdeespt_trim.jsonl`, `C2POOL_RECEIPT.md:12`), so
  same-speaker-different-utterance overlap is plausible and
  cannot be excluded from local artifacts. The same applies to
  text overlap (MLS sentences repeat across speakers less often,
  but no check is recorded).

LAN fix: publish a disjointness census with the pool receipt:
filename/speaker/text-hash intersections between labeled pools and
`man_batt94`/`panel_test8`, plus `replay_rows_by_language` and
kept-by-language counts. Until then, kill-(i) evidence should be
phrased "held-out panel items" (panel-level assertion), not
"held-out speakers" (speaker-level claim).

## Q7. CTC label reliability by language — RISK

Coverage is measured; accuracy is not.

- Smoke panel (torture references, `LABEL_SMOKE_RECEIPT.md:13-21`):
  cs 23/23, en 30/30, hi 30/30, it 28/28, rw 10/10, sw 21/21,
  yo 30/30, es 30/30, de 28/28 aligned; ar 19/32 (59%), pt 7/16
  (44%), xh 6/30 (20%). Rejection is inventory-bound (xh clicks,
  pt nasals absent from the XLSR-espeak vocab).
- Pool build aggregates over languages: kept 5323 (donor ar
  2541/4000 = 63.5%, replay 2782/3021 = 92.1%), reject_unmapped
  1666 "Arabic inventory gaps dominate donor", 31 no-speech,
  1 viterbi, 0 length-mismatch (`C2POOL_RECEIPT.md:19-21`). The
  builder counts per-pool but the receipt does not break keeps down
  by language or by rejected phone, so the *composition* of the
  surviving ar supervision is not characterized locally.
- Nothing measures boundary accuracy: no second aligner, no
  human/ASR cross-check, no path-fit distribution, no jitter
  estimate. Forced-alignment boundaries from a 50 fps CTC model
  carry frame-level uncertainty that maps directly into label
  noise in the remaining-fraction steps; the head's MAE floor
  (0.039) partly *is* that noise, and the split between model
  error and label noise is unmeasured. Tone-bearing languages in
  the battery (yo, hi, sw, rw) and collapsed mappings (non-exact
  rules in `map_phones`: unlength/split/equiv — a collapsed phone's
  *position* is tested, never its contrast, per the exported
  `ctc_tail.py` docstring) compound this: labels can be feasible
  and still phonetically wrong.
- Per-language AUC MAEs recomputed from `c2_auc.json`: yo worst
  median head MAE 0.053, en 0.046, rw 0.041, cs/sw/hi/it ≈ 0.036,
  xh n=1 (0.039). These confound generation quality by language
  (yo babble tails) with aligner reliability and cannot be read
  as label-quality rankings.

LAN fix: per-language kept/rejected-by-phone table in the pool
receipt; alignment-quality sample (second recognizer or STIT
`verify` fit distribution per language) on a fixed subset; report
the label-noise floor by re-aligning a subset with perturbed audio
or a second model checkpoint and measuring MAE between alignments.

## Q8. Selection bias: excluded items and unmapped phones — RISK

The bias is systematic, not random, and it is phonetically targeted:

- **Evaluation side:** 11/12 xh battery items excluded (Q4) —
  precisely the click-bearing items that define the language.
  The surviving xh item carries no unmapped phone. Kill-(i)
  evidence is therefore conditional on CTC-mappable phonetics;
  stated without that condition, "MAE 0.039 on the battery" is an
  estimand shift. Smoke coverage says the same at panel scale:
  xh 6/30, pt 7/16, ar 19/32 vs 100% for nine languages
  (`LABEL_SMOKE_RECEIPT.md:15-19`).
- **Training side:** donor ar kept 2541/4000 with 1666 unmapped
  rejects (`C2POOL_RECEIPT.md:19-21`). The phones removed are
  whatever the XLSR-espeak inventory lacks (Arabic emphatics/
  pharyngeals/long vowels are the expected casualties; the exact
  rejected-phone inventory is not in the local receipt — the
  builder counts but the receipt does not enumerate). Progress
  supervision for ar thus covers a phonetically skewed subset of
  the donor language, and by construction never trains on the
  phones where a progress signal would be most novel. Replay kept
  92.1% (2782/3021) so the bias there is smaller but present,
  concentrated in whichever replay phones are unmapped (pt nasals
  per the smoke receipt, where pt is in the replay language filter).
- **Trimming selection:** 1281 rows had tails retrimmed to
  `speech_end + 0.1 s` before encoding and labeling
  (`build_c2_pool.py:82-87`, `C2POOL_RECEIPT.md:14-16`). Labels are
  computed on the exact trimmed wav (correct), but the pool's
  ending distribution is thereby shifted relative to natural
  recordings — intended by D1 design, yet it means the ending
  head's positive class is ~2 frames/row median
  (`C2POOL_RECEIPT.md:23-25`) and the progress head rarely sees
  long post-completion audio in training. That connects directly
  to Q3/Q4: behavior on long generated tails is extrapolation.

LAN fix: publish rejected-phone inventories per pool/language;
state the mappable-subset condition in the readout headline;
for xh/pt/ar, either declare an equiv/collapse rule (and the
changed estimand that comes with it) or keep the exclusion
visible with per-language evidence tables instead of a single
pooled median.

## Q9. Circularity: same pipeline for targets and ground truth — RISK

Both sides are the identical measurement stack:

- Training targets: XLSR snapshot glob
  (`build_c2_pool.py:53`), `map_phones` + `viterbi_states`
  (`build_c2_pool.py:97-102`), `pl.remaining_fraction`
  (`build_c2_pool.py:107`), ratio 4, frame-start.
- AUC ground truth: same snapshot glob (`c2_auc.py:34`), same
  `map_phones`/`viterbi_states` (`c2_auc.py:66-70`), same
  `pl.remaining_fraction` (`c2_auc.py:74`), same segmentation
  (`segment(w)` per word, both scripts). Differences: training
  aligns reference audio (24 kHz → 16 kHz resample,
  `build_c2_pool.py:91`); eval aligns generated audio
  (`c2_auc.py:62-63`); training labels are fitted to the Mimi
  latent count of the reference (`build_c2_pool.py:110-118`); eval
  truncates to head length (`c2_auc.py:77`).

What MAE 0.039 (median) then proves, precisely: a linear head on
free-running `z_cond` reproduces *this pipeline's* forced-alignment
annotation of realized progress on generated trajectories, across a
real distribution shift (teacher-forced reference → free-running
generated, `C2_ARMS_RECEIPT.md:20-22` TF MSE 0.0026 vs FR MAE 0.039).
That is a genuine, non-trivial generalization result *in pipeline
coordinates* — the head was never trained on generated audio, and
the clock comparison shows the information is in `z_cond`, not in
the frame counter.

What it does not prove: that the head tracks true linguistic
content consumed. Every systematic convention of the pipeline —
where the aligner places boundaries around silence, how collapsed
phones are timed, how a skipped word's phones get smeared over
neighboring audio (Q2), IPA segmentation choices in the panel
manifest — appears identically in target and gt. The head is
rewarded for learning the aligner's conventions, including its
errors; shared systematic error cancels in MAE. If the aligner
consistently assigns the final phones to tail babble, both target
and gt agree the content completes in the babble, and MAE is small
while the linguistic claim is false.

This is a RISK, not a DEFECT, for the claim as preregistered:
kill-(i) was operationalized as MAE-vs-clock under this pipeline
(`SHOOTOUT_PREREG.md:77-80`), and the readout's own scoping —
"representation present-but-unused", kill-(ii) stands, no stop
authority (`C2_READOUT_RECEIPT.md:26-43`) — is mostly honest. The
overstatement is localized: "the representation IS present
free-running and far better than elapsed-time"
(`C2_READOUT_RECEIPT.md:22-24`) should read "CTC-defined realized
progress is linearly decodable from free-running `z_cond`".

LAN fix: one independent leg before any stronger claim — free-decode
transcript (second recognizer or human subset) word-completion
times as gt for a subset, or STIT `speech_bounds` acoustic-end as
gt for the ending head (note the ending head was instead scored
against CTC-done, Q10). Report agreement between the two gt
definitions; MAE against the independent leg is the number that
may be called content tracking.

## Q10. Temporal leakage, frame-start, CFG distribution — OK (minor risks)

Core causality chain verified end to end:

- **Training:** `assemble` shifts audio history by one frame
  (`input_linear(cat([bos, normalized[:, :-1]]))`,
  `upbn/train.py:228`) and `_backbone_z` gathers the hidden at
  `prefix + t` (`upbn/objective3.py:92-93` via :198-199), so
  `z[t]` is a function of text/voice prefix and latents `< t`
  only. The full text prefix is visible from frame 0 — intended
  conditioning (the script is known upfront), not future-audio
  leakage.
- **Labels:** `remaining_fraction` counts only phones consumed in
  CTC frames `< t` (`upbn/progress_labels.py:52-58`, shift at :57),
  matching `z[t]`'s causal position. Blanks inherit the count
  (`upbn/progress_labels.py:8-9,39-43`), so silence consumes
  nothing. Collate masks the terminal EOS slot and padding out of
  supervision (`upbn/train.py:199-213`), and the C2 loss further
  requires `progress_mask & mask & keep_text`
  (`upbn/objective3.py:234`; ending same at :242). Dropped-text
  rows never supervise (`upbn/objective3.py:155-156,186`) — the
  preregistered contract (`SHOOTOUT_PREREG.md:35-36,48-49`) is
  implemented as written. One asymmetry: voice-dropped/text-kept
  rows *do* supervise (only `keep_text` is required), while
  serving always has voice — a minor distribution mismatch in the
  head's training inputs, bounded by the voice-dropout rate.
- **Serving/capture:** per step, input is the previous latent
  (bos first), hidden is read at the newest position, `z_cond` is
  row 0 pre-blend (`s0gate3_gen.py:205-216,227-230`); the latent
  decoded from blended `z` (`s0gate3_gen.py:216,222`) becomes
  history for both branches (:239-240). So `z_cond[t]` causally
  precedes wav frame t and sees only generated history `< t`.
  The head in `c2_auc.py:57-59` is applied to exactly this
  pre-blend row-0 tensor — the same distribution class it was
  trained on (conditioned pass), *not* the CFG-blended
  `z_null + cfg·(z_cond − z_null)` that `out_eos` reads at serving
  (`upbn/objective3.py:225`, `s0gate3_gen.py:216`). Applying the
  head to blended z in any future controller would be an
  untrained distribution (extrapolation at cfg=2); the current
  evaluation correctly does not do that.

Minor risks (do not overturn the OK):

1. **±1 frame alignment offset untested.** CTC grouping assumes
   both streams start at frame 0 with ratio exactly 4
   (`upbn/progress_labels.py:7,34,39`). Mimi decode latency or
   XLSR receptive-field offset would shift gt by a latent frame
   systematically; no shift-sensitivity (MAE at ±1 frame) is
   reported. At median T=57 a one-frame shift costs roughly the
   per-frame gt step (~1/(phones per frame-block)) — small but
   comparable to 0.039 on short items.
2. **Capture length off-by-one at the tail.** `z_cond` includes
   the final EOS-triggering step whose latent is not kept
   (`s0gate3_gen.py:225-239`), while gt comes from the kept wav
   decode (:241-247); `T = min(...)` (`c2_auc.py:77`) aligns the
   first T frames, so at most the last compared frame pairs a
   head value with a gt frame from a different generated step.
   Negligible for MAE, worth knowing for stop-time analysis.
3. **Ending-head target mismatch in AUC.** The ending head is
   trained on bounds-derived `acoustic_done[t] = 1[t ≥ ceil(end/0.08)]`
   (`build_c2_pool.py:112-113`) but scored in `c2_auc.py:87`
   against CTC content-done (`c2_auc.py:81`). On D1-clean training
   rows the two coincide within ~0.1–0.25 s; on generated tails
   (babble after content, silence before completion) they diverge
   by design — that divergence is the head's raison d'être
   (`SHOOTOUT_PREREG.md:51-54`) — so `auc_ending` measures the
   wrong agreement. Minor because AUC is demoted anyway (Q5).

LAN fix: publish ±1-frame shift sensitivity; if a controller ever
consumes the head, preregister whether it reads `z_cond` or
blended `z` and train/evaluate on that tensor; score the ending
head against bounds-derived completion on generated audio.

## Q11. Torture-11 content cuts: adjudicable from local artifacts? — UNVERIFIABLE (BLOCKED-by-artifacts)

The 11 adjudicated content cuts are `it10446, it12428,
it5077_000018, it5077_000032, it6807, pt10250, de2506_000033,
de3731, de2506_000029, cs16534201460580009056, es13697`
(`TRACKA_RECEIPT.md:114-119`), from controller cuts on
D3A3000-EMA OFF generations over the 308-item torture panel,
seeds 11/29 (`TRACKA_RECEIPT.md:100-103`).

The C2 capture is a different population on every axis that
matters: A1 checkpoint (not D3A3000-EMA), battery94 manifest (not
the torture panel), seed 11 only, native EOS only, no controller
(`build_c2cap_entry.py:14,23-25`).

- **Absent entirely:** 6 of the 11 cut items are pt/de/es/cs —
  pt/de/es are not battery94 languages at all and the specific cs
  cut item `cs16534201460580009056` is not among the 12 cs battery
  items in `c2_battery.json`. Two more (`it5077_000018`,
  `it5077_000032`) are specific utterances that are not in
  battery94 (the battery carries a different `it__5077_5411_000017`
  utterance). For these 8 items no `z_cond`, no wav, and no head
  values exist locally (or, per the capture entry, on the worker).
  BLOCKED.
- **Present but non-adjudicable:** it-token items appear in the
  AUC rows (`it__10446_10415_000657` MAE 0.030;
  `it__12428_11418_000034` MAE 0.037; `it__6807_5862_000034` MAE
  0.034 — `c2_auc.json`). But these are A1 native-EOS seed-11
  generations (e.g. A1 seed-11 `it__10446...`: trail 0.20 s,
  speech span 8.8 s, `c2_battery.json` A1 rows), not the
  D3A3000-EMA trajectories the controller cut, and not generated
  with the long internal pause / quiet final that caused the
  cuts. Aggregate MAE over the whole item also cannot answer the
  controller question ("what does the head read *at the stop
  frame*, during the pause, before the final word?") — that needs
  per-frame series at specific frames, which `c2_auc.json` does
  not store (Q3/Q4) and the npz captures are DGX-side.
- Note the CTRL94 cuts `it10446` (genuine long internal pause) and
  `it12428` (final word) (`TRACKA_RECEIPT.md:60-62`) are the same
  failure shapes the head was *designed* to address (hold during
  pause; detect unfinished final content). Whether A1's head
  would have held/forbidden those stops is precisely the
  premature-stop measurement missing in Q3.

Verdict: UNVERIFIABLE from local artifacts — BLOCKED-by-artifacts
for 8/11 items outright, and for the it items blocked by
population mismatch plus aggregate-only storage. The readout does
not claim otherwise (it claims present-but-unused in general,
`torture gates stand: v1 not adopted`, `C2_READOUT_RECEIPT.md:45-47`);
any future claim about these 11 items needs new capture.

LAN fix: capture `z_cond` for A1 (and A0 control) on the torture
panel OFF generations, seeds 11/29; evaluate head-remaining at
the exact controller stop frames for the 11 cut items plus
matched non-cut controls (same items' other seed, pause-slice
items); store per-frame series. That is the falsifier the prereg
already names for stop use (`SHOOTOUT_PREREG.md:69-71`).

---

## What this audit does not change

- Kill-(ii) fired on the battery endpoint (trail>2s CI includes 0,
  `C2_READOUT_RECEIPT.md:17-18`); nothing here rescues or further
  damages the tested form. The NEGATIVE verdict for the tested
  form (500-step joint TF heads, `C2_READOUT_RECEIPT.md:33-38`)
  stands.
- Kill-(i) as operationalized (MAE vs reference-duration clock,
  same pipeline) is measured and passes by a wide margin
  (78/83 items, CI excludes 0). The findings above scope *what
  that pass means*; they do not reverse it.
- The AUC demotion in the receipt is correct and should be
  propagated wherever "AUC 1.0" is cited.

## NOT verified (local-artifact limits)

- Worker-pinned STIT `ctc_tail` identity/copy behind
  `viterbi_states` (export copy read; pin unverifiable locally).
- `man_batt94.jsonl` field semantics (`duration` = reference
  duration assumed from code comment/`c2_battery.json`).
- Speaker/text overlap between labeled pools and battery94 (Q6).
- Per-item exclusion reasons in `c2_auc.py` (no logging; Q2/Q4).
- Per-frame head/gt series for any item (aggregates only; Q3/Q4/Q11).
- Rejected-phone inventories for donor/replay pools (Q8).
- ±1-frame CTC/latent alignment offset (Q10).
- Whether `z_cond` float16 storage (`s0gate3_gen.py:259`) affects
  head outputs at the 0.039 scale (assumed negligible, untested).



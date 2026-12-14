# EMA causal prosody suite — preregistration

Date: 2026-12-14. Status before execution: **EXPLORATORY / CPU audit completed / pending independent implementation review**.

## Question and estimand

Does the typed boundary input to A1 change free-running timing in a way that is
specific to boundary position/type, rather than a generic typed-channel or
seed effect? The primary estimand is the paired A1-EMA output difference on the
same 127-row panel, same prompt, same checkpoint, same decoder, and same seed.
This is a mechanism probe, not a claim of human-like prosody.

## Fixed inputs

- Checkpoint: A1 full checkpoint, step 8,000, EMA weights; SHA is read from the
  worker result and must match the existing A1 EMA readout.
- Panel: the exact `A1-full-readout-506c7da/eval_manifest.jsonl` panel, 127
  rows, seven languages, with audio, prompt, IPA, split, speaker and duration
  unchanged. Its SHA-256 is `0fff869052cf463b05e090838ec3ca10729ed6400abc1067964595f44d353707`.
  Existing A1 EMA seed 11 is the baseline.
- Decoder: `cfg=2.0`, temperature `0.3`, max frames `240`, voice `5.0 s`, one
  flow step, EOS threshold `-1.0`, countdown `1`.
- New baseline seeds: 29 and 47, generated with the unmodified typed panel.
  The pinned evaluator accepts repeated `--seed` arguments (`action=append`);
  the launcher supplies seed 11 and the queued command adds 29 and 47, so all
  three seeds are recorded in one `results.json` and paired by `(filename, seed)`.
- No training, checkpoint rewrite, IPA rewrite, prompt change or artificial
  silence is allowed.

## Counterfactual arms

1. **shifted-position**: rotate event positions only among internal words
   `0..N-2`, preserving the final-word event and all `boundary_known` values.
   Rows with mixed known state are held unchanged and reported in the sidecar;
   no-op and final-only strata are not silently counted as shifted effects.
2. **type-swap**: swap `minor` and `major` at the same word positions,
   preserving event count and known flags.
3. **unknown-boundary**: set all event labels to null and all known flags false.
   On this panel the 48 no-event rows already have all `boundary_known=false`,
   so they remain unchanged identity controls. The evaluator requires one
   event-bearing typed sentinel; that one row stays unchanged and is excluded
   from all paired unknown-boundary estimates.
4. **null-known-true**: set event labels to null while preserving
   `boundary_known`; this is the matched EMA control for the earlier raw
   null-event counterfactual. It retains the same unchanged typed sentinel,
   which is excluded from effect estimates but included in the sample-identity
   check. No-event rows are unchanged controls for this arm.

The transformation receipt and source-panel hash are generated before GPU
execution. Existing no-event rows are negative controls for shifted-position
and type-swap; their waveforms must be byte/sample identical to A1 EMA seed 11.
For unknown-boundary, no-event rows and the sentinel are sample-identity
controls. The `boundary_known` effect is estimated directly as
`unknown_boundary - null_known_true` on the 78 non-sentinel event-bearing
rows. A no-event known-vs-unknown difference-in-differences is retained in the
readout only for a future panel whose no-event rows have `known=true`. The
sidecar, rather than extra JSONL keys, records strata, no-op rows and exclusions.

## Measurements and interpretation levels

For every row record generator frames, cap/EOS status, duration, STIT audio
observations and a CPU energy-envelope diagnostic. The latter reports internal
pause count/length and normalized pause centers, plus the nearest expected
boundary ordinal. The normalized localization is a heuristic because generated
audio has no independently verified word alignment; it cannot establish pause
placement by itself.

Also report evaluator-empty (`frames==0`) separately from STIT energy-empty,
phonetic/content measures separately from timing, and per-language attempted
denominators. Use saved audio first; no re-generation is allowed except the
listed arms and seeds.

Evidence levels:

- **Exploration:** causal output changes, negative-control identity, seed
  stability and diagnostic timing patterns.
- **Confirmation:** requires calibrated VAD/ASR/phonetic cells, common-sample
  paired intervals, and independent implementation review.
- **Publishable:** additionally requires blinded listening, held-out
  generalization and release-grade provenance. This suite cannot reach that
  level alone.

## Decision rules written before results

- A typed channel is causally active only if event-bearing rows change while
  the applicable no-op controls remain sample-identical; this does not imply
  semantic pause control.
- Position sensitivity is judged on the internal-event (`shift_applied`) stratum and localized
  active-span timing/pause-centre displacement, not on one pooled duration magnitude. The continuous
  nearest-distance 2x2 interaction is the primary localization diagnostic; the hit-rate 2x2 is
  secondary because its fixed tolerance can saturate for long utterances. The shifted-position effect
  must be compared with the same-row seed variation and type-swap placebo on the same position subset;
  final-only, no-op and mixed-known-held rows are reported separately.
- Type sensitivity is reported by the actual panel strata. `minor_only` is n=0, so no pure
  minor-to-major claim is possible. `major_only` (n=61, all final-only in this panel) tests
  major-to-minor alone; `mixed_minor_and_major` (n=18) simultaneously flips internal minor-to-major
  and final major-to-minor and is therefore interpreted separately, with internal pause metrics
  separated from trailing/total-duration metrics. The 80 major tokens mean that the mixed rows
  contain 19 major tokens, so at least one mixed row also contains an internal major-to-minor
  flip. Signed and absolute changes are reported without pooling directions that can cancel, and
  effects are compared with multi-seed variation.
- Unknown-boundary is interpreted only after excluding its sentinel and
  reporting the off-manifold/unknown condition explicitly. A change is not a
  failure of the model unless the typed contract and implementation checks
  pass.
- The primary known-state comparison is the paired
  `unknown_boundary - null_known_true` difference on non-sentinel event-bearing
  rows. No-event rows are identity controls on this panel; the optional
  difference-in-differences is reported only when a future panel has changed
  no-event known flags. For localization,
  `position_2x2_distance_interaction = (d(arm, shifted)-d(arm, original)) -
  (d(baseline, shifted)-d(baseline, original))`; negative means the arm moves
  pauses closer to shifted targets relative to baseline, while the hit-rate
  interaction is positive in that direction.
- No arm is promoted over G1-original or A0/A1. A result with uncalibrated
  pause measures remains exploratory, even if statistically clear.

## Required independent reviews and artifacts

Before queueing: Neon High reviews this preregistration and the actual variant
builder; Muse (or the configured free OpenCode reviewer) reads the builder and
tests. The queue command records the builder hash, source panel hash, receipt
hash, evaluator/checkpoint hashes and exact seeds. Generation → STIT → CPU
readout is a dependency chain; failed entries remain visible and are never
relabelled as model evidence.

## CPU panel audit completed before queueing

The 127-row panel has 79 event-bearing rows, 48 no-event rows, 18 rows with an
internal event (all also have a final event), 61 final-only rows, 23 minor
event tokens and 80 major event tokens. There are no mixed `boundary_known`
rows and no one-word rows. By language, the panel contains 4/3/2/0/0/3/6
minor rows in `cs/en/hi/it/sw/xh/yo` and 11/19/15/0/2/12/20 major rows.
Every minor row also contains a major event: there are 0 pure minor-only rows,
61 major-only rows and 18 mixed minor+major rows. Thus the shifted-position
estimand is intentionally small (18 rows) and the type-swap result is
stratified into major-only, minor-only (n=0) and mixed rows; no pooled result
is described as a pure minor-to-major effect. These counts are descriptive
and do not promote the suite beyond exploration.

The deterministic worker build from the exact panel was completed before GPU
queueing with source SHA-256 `0fff869052cf463b05e090838ec3ca10729ed6400abc1067964595f44d353707`.
It produced `shift_applied=18`, `shift_noop=109`, `shift_mixed_known_held=0`,
and `N>=7` for 17 of the 18 applied rows. All 48 no-event rows have
`boundary_known=false` for every word already; therefore they are genuine
no-op identity controls for `unknown_boundary`, not a known-vs-unknown
no-event probe. The unknown-boundary known-state comparison is instead read
directly against `null_known_true` on the event-bearing rows, with the shared
sentinel excluded. The receipt and sidecar hashes are recorded on the worker
in `A1-causal-variants-feb7464a/receipt.json`.

The evaluator source confirms per-row seeding (`torch.manual_seed` and
`torch.cuda.manual_seed_all`) and writes a copied `eval_manifest`; the typed
contract is panel-wide through the requirement that at least one row carry a
non-null event. Extra variant keys are therefore avoided in the input JSONL.
The contract does not prove semantic pause localization or independence from
GPU nondeterminism, so those remain explicit limitations.

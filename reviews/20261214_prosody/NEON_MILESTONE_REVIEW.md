# Neon High milestone review — A0/A1 and G1 comparison

Reviewer: `gemini-4-neon-high`, effort high, headless read-only invocation.
The sanitized bundle was 17,157 bytes and contained three files: the corrected
milestone readout, the causal preregistration, and `docs/REVIEW_POLICY.md`.
Neon confirmed the end-of-input marker and file count.

## Verdict

**Exploratory research milestone only. No promotion and no public claim.**

Neon accepts a narrow mechanistic result: on raw weights, replacing typed
`boundary_events` changes A1 output on event-bearing rows, while no-event rows
are bit-identical in the counterfactual. This establishes that the typed input
channel is functionally active under the tested conditions. It does not
establish learned pause semantics, natural prosody, intelligibility, phonetic
preservation, or superiority over immutable G1-original.

## Findings reconciled with the readout

- The A0/A1 comparison is matched for the stated pool, parent, recipe, seed,
  steps, decoder and 127-row panel, but raw and EMA are different inference
  regimes. The EMA STIT internal-pause denominators are not paired (A0 120,
  A1 122), so their 5–7 abstentions are material missing-sample bounds.
- The EMA result is operationally useful but not confirmatory: A1 has 0/127
  evaluator cap hits versus A0 1/127, while the STIT energy estimates give
  internal-pause 12/122 versus 7/120 and long-trail 95/122 versus 89/120.
  These are uncalibrated energy heuristics, not VAD, ASR or human judgments.
- The counterfactual direction is correctly recorded: null events made the
  event-bearing rows **0.081 s longer on average**, not shorter; the aggregate
  change is +0.050 s. This is opposite to a simple pause-insertion story.
- The principal alternative explanations are an off-manifold
  `boundary_known=true` plus all-null event state, generic conditioning drift
  and EOS flips, a length/rate shortcut, and raw-weight single-seed
  instability. The raw-only counterfactual cannot resolve these.
- G1.1 remains strictly HELD. The 612 unsafe and 2 alignment-failure rows are
  data-contract failures, not model evidence; silent fallback, exclusion or
  label invention would invalidate the comparison.

## Neon disposition and next priorities

1. Keep A0 and A1 as immutable exploratory checkpoints; do not replace
   G1-original.
2. Ground the saved EMA audio with a paired, common-sample evaluator audit,
   calibrated intelligibility/phonetic measures where available, and blinded
   listening. Diagnose the very high long-trail rate before interpreting small
   differences.
3. Use one generation-only EMA counterfactual suite to test shifted boundary
   positions, swapped boundary types, and `boundary_known=false` null events;
   first complete the zero-GPU temporal/localisation diagnostic on saved audio.
4. Adjudicate the 612+2 frontend failures with a bounded CPU taxonomy and
   provenance/licence closure; retain the fail-closed hold if deterministic
   repair is not justified.

## Not verified by this review

Neon did not receive trainer, encoder, evaluator, STIT wrapper, frontend source
or tests in this bundle, nor per-language intervals, paired EMA intersections,
the excluded sentinel identity, EMA counterfactuals, calibrated ASR/phonetic
measures, human ratings, or MIT licence lineage. All conclusions remain
provisional under `docs/REVIEW_POLICY.md` until those components are reviewed
and the missing evidence is produced.

`NEON_MILESTONE_REVIEW_END`

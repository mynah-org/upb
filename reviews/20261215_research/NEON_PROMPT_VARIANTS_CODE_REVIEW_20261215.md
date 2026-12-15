# Neon High review — prompt diagnostic builder

Date: 2026-12-15  
Reviewer: Neon High via `agy --effort high`  
Scope: `experiments/prosody/build_prompt_variants.py`, `experiments/prosody/stage0_audio.py`,
`tests/test_build_prompt_variants.py`, and the consumer contract in `scripts/eval_upb_native.py`.

## Decision

**APPROVE for deployment as a read-only `EXPLORATORY` diagnostic.** No blocking defect remained in the final source review.

The review verified:

- source schema includes `speaker`; prompt/target aliases and unsafe derived manifests fail closed;
- trim uses sample-exact bounds, preserves supported WAV format/subtype, and copies untrimmed prompts byte-for-byte;
- output construction is staged atomically and leaves no partial output on failure;
- swap requires a clean donor, prioritises same-speaker donors, deduplicates donor paths, and excludes ineligible rows from the evaluated manifest;
- skipped rows and speaker-confounding are explicit in metadata;
- `self_prompt`, `split`, stale prompt fields and `prompt_ipa` are handled consistently with `eval_upb_native.select_prompt`;
- receipt hashes and canonical path-stripped manifest hashes are present.

## Verification evidence

- Pure tests after the final fixes: **41 passed**.
- Builder SHA-256: `110cf1e50e3631088e7c251f8ec5591a807f67fd8527ca92090f2d474b81caa4`.
- Shared stage0 instrument SHA-256: `6cbdb41268c0af3872b7e934f5002d26dc096966580a1babe7e595f39064d1e3`.
- Neon reviewed the actual files and returned `NEON_REVIEW_COMPLETE` with verdict `APPROVE`.

## Limits retained

The energy instrument remains uncalibrated (`vad_ground_truth: false`). A prompt effect is therefore evidence about
the tested diagnostic intervention only; it cannot establish a calibrated VAD, EOS cause, or target-tail mechanism.
Swap rows are language-matched and may remain speaker-confounded when no same-speaker donor exists. Empty or skipped
swap strata must be reported with paired common-sample counts rather than silently treated as null effects.

# Neon High review: EMA causal prosody suite

Read the actual preregistration, variant builder and tests in this checkout:

- `reviews/20261214_prosody/CAUSAL_EMA_SUITE_PREREGISTRATION.md`
- `experiments/prosody/build_causal_variants.py`
- `tests/test_prosody_causal_variants.py`
- `reviews/20261214_prosody/NEON_MILESTONE_REVIEW.md`

This is a generation-only/CPU block. No training or upload is being proposed.
Act as an independent co-investigator, not an approval rubber stamp. Check the
estimand, transformations, typed-panel sentinel, controls, interpretation
levels and whether shifted-position, type-swap, unknown-boundary and multi-seed
are scientifically discriminating given the previous raw counterfactual and
the EMA confounds. Propose the cheapest correction if a gate is missing.
State clearly what may be queued, what remains provisional, and what the
results could not establish. Read the actual source and tests, then end with
the marker `NEON_CAUSAL_EMA_REVIEW_END`.
